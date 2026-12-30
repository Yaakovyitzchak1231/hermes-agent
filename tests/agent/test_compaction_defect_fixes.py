"""Unit tests for lean, micro, and native compaction defect fixes."""

from __future__ import annotations

import json
import logging
from types import SimpleNamespace
from unittest.mock import patch

from agent.chat_completion_helpers import _build_codex_kwargs
from agent.codex_responses_adapter import (
    _chat_messages_to_responses_input, native_replay_route, native_responses_replay_items,
)
from agent.context_compressor import (
    COMPRESSED_SUMMARY_METADATA_KEY,
    ContextCompressor,
    StaleHeldHistory,
    _DB_PERSISTED_MARKER,
    _MICRO_COMPACT_MAX_CONSECUTIVE_FAILURES,
)
from agent.context_compressor_tail import _lean_recovery_stub, demote_stale_tail_tools, is_demoted_stub
from agent.image_token_cost import image_cost_context
from agent.native_compaction import (
    RETAINED_SUMMARY_TOKEN_BUDGET,
    RETAINED_USER_MESSAGE_TOKEN_BUDGET,
    prune_pre_checkpoint_items,
)
from agent.transports.codex import ResponsesApiTransport
from session_rules.turns import MICRO_COMPACT_MARKER_KEY, flatten_message_text


def _make_tail_messages(old_tool_msg: dict, assistant_tool_calls: list[dict] | None = None) -> list[dict]:
    """Build a message list where the first tool message is older than _LEAN_TAIL_KEEP_TOOL_ROUNDS."""
    messages: list[dict] = [{"role": "user", "content": "start"}]
    if assistant_tool_calls is not None:
        messages.append({"role": "assistant", "content": "", "tool_calls": assistant_tool_calls})
    messages.append(old_tool_msg)
    # Add 7 newer tool rounds so index of old_tool_msg is outside the 6 protected tail rounds.
    for i in range(7):
        messages.append({"role": "assistant", "content": f"step {i}"})
        messages.append({"role": "tool", "tool_name": "terminal", "tool_call_id": f"new_{i}", "content": "ok"})
    return messages


class TestLeanTailDemotion:
    def test_preserves_name_keyed_tool_arguments_and_failure_suffix(self):
        failed_payload = json.dumps({"error": "permission denied", "output": "x" * 2_000})
        tool_calls = [
            {
                "id": "call_1",
                "type": "function",
                "function": {
                    "name": "terminal",
                    "arguments": json.dumps({"command": "pytest tests/[unit]", "workdir": "/app"}),
                },
            }
        ]
        old_tool = {"role": "tool", "name": "terminal", "tool_call_id": "call_1", "content": failed_payload}
        messages = _make_tail_messages(old_tool, assistant_tool_calls=tool_calls)

        with patch("tools.results.archive_compaction_drops", side_effect=lambda _orig, res, _sid: (res, 0, 0)):
            demoted, count = demote_stale_tail_tools(messages, tail_start=1, session_id="sess-42")

        assert count == 1
        stub = demoted[2]["content"]
        assert stub.startswith("[terminal ")
        assert "command=pytest tests/[unit)" in stub
        assert "workdir=/app" in stub
        assert "FAILED: permission denied" in stub
        assert is_demoted_stub(stub) is True

    def test_resolves_tool_name_from_assistant_tool_calls_when_missing_on_tool_msg(self):
        payload = "y" * 2_000
        tool_calls = [
            {
                "id": "call_lookup",
                "type": "function",
                "function": {"name": "read_file", "arguments": json.dumps({"path": "agent/micro_compaction.py"})},
            }
        ]
        old_tool = {"role": "tool", "tool_call_id": "call_lookup", "content": payload}
        messages = _make_tail_messages(old_tool, assistant_tool_calls=tool_calls)

        with patch("tools.results.archive_compaction_drops", side_effect=lambda _orig, res, _sid: (res, 0, 0)):
            demoted, count = demote_stale_tail_tools(messages, tail_start=1, session_id="sess-42")

        assert count == 1
        stub = demoted[2]["content"]
        assert stub.startswith("[read_file path=agent/micro_compaction.py output demoted at compaction")
        assert is_demoted_stub(stub) is True

    def test_is_demoted_stub_recognizes_both_legacy_and_enriched_stubs(self):
        legacy = _lean_recovery_stub("web_extract", 2500, "sess-1")
        enriched = _lean_recovery_stub(
            "terminal", 2500, "sess-1", args_preview=" command=ls -la", failure_suffix=" FAILED: exit 1",
        )
        assert is_demoted_stub(legacy) is True
        assert is_demoted_stub(enriched) is True


def _micro_compressor() -> ContextCompressor:
    cc = ContextCompressor(
        model="test-model",
        threshold_percent=0.75,
        protect_first_n=1,
        protect_last_n=2,
        quiet_mode=True,
        config_context_length=40960,
        provider="test",
    )
    cc._micro_compact_enabled = True
    return cc


def _micro_conversation(exchanges: int = 8) -> list[dict]:
    msgs = [{"role": "system", "content": "system prompt"}]
    for i in range(exchanges):
        msgs.append({"role": "user", "content": f"question {i}"})
        msgs.append({"role": "assistant", "content": f"answer {i} " + "z" * 400})
    return msgs


class TestMicroCompactionFixes:
    def test_micro_summarize_max_tokens_exceeds_defrag_threshold(self):
        cc = _micro_compressor()
        captured: dict = {}

        def fake_call_llm(**kwargs):
            captured.update(kwargs)
            return SimpleNamespace(
                choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content="summary"))]
            )

        with patch("agent.auxiliary_client.call_llm", side_effect=fake_call_llm):
            out = cc._micro_summarize_one("exchange text")

        assert out == "summary"
        assert captured["max_tokens"] > cc._micro_compact_defrag_threshold_tokens

    def test_length_stop_triggers_defrag_instead_of_skipping_exchange(self):
        cc = _micro_compressor()
        messages = _micro_conversation(exchanges=8)
        # Seed a prior micro-compaction marker and rolling summary below the defrag threshold.
        cc._micro_compact_rolling_summary = "existing rolling summary " * 50
        messages[2] = {
            "role": "assistant",
            "content": cc._render_micro_marker_content(cc._micro_compact_rolling_summary),
            COMPRESSED_SUMMARY_METADATA_KEY: True,
            MICRO_COMPACT_MARKER_KEY: True,
        }
        cc._micro_compact_cursor = 3

        call_count = 0

        def fake_call_llm(**kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                # First call (merge attempt) hits length cap.
                return SimpleNamespace(
                    choices=[SimpleNamespace(finish_reason="length", message=SimpleNamespace(content="truncated"))]
                )
            # Second call (defrag of rolling summary) succeeds with compact text.
            return SimpleNamespace(
                choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content="compact defrag"))]
            )

        with patch("agent.auxiliary_client.call_llm", side_effect=fake_call_llm):
            for _ in range(_MICRO_COMPACT_MAX_CONSECUTIVE_FAILURES):
                messages = cc._micro_compact(messages)
                break

        # Defrag ran immediately instead of recording a length failure or skipping the exchange.
        assert call_count == 2
        assert cc._micro_compact_rolling_summary == "compact defrag"
        assert cc._micro_compact_consecutive_failures == 0
        assert cc._micro_compact_cursor == 3

    def test_length_stop_with_failed_defrag_counts_toward_retry_limit_and_skips_exchange(self):
        cc = _micro_compressor()
        messages = _micro_conversation(exchanges=8)
        cc._micro_compact_rolling_summary = "existing rolling summary " * 50
        messages[2] = {
            "role": "assistant",
            "content": cc._render_micro_marker_content(cc._micro_compact_rolling_summary),
            COMPRESSED_SUMMARY_METADATA_KEY: True,
            MICRO_COMPACT_MARKER_KEY: True,
        }
        cc._micro_compact_cursor = 3

        def always_length(**_kwargs):
            return SimpleNamespace(
                choices=[SimpleNamespace(finish_reason="length", message=SimpleNamespace(content="truncated"))]
            )

        emitted: list[dict] = []
        with (
            patch("agent.auxiliary_client.call_llm", side_effect=always_length),
            patch("agent.micro_compaction.publish_micro", side_effect=lambda payload, **_kw: emitted.append(payload)),
        ):
            for attempt in range(1, _MICRO_COMPACT_MAX_CONSECUTIVE_FAILURES):
                messages = cc._micro_compact(messages)
                assert cc._micro_compact_cursor == 3
                assert cc._micro_compact_consecutive_failures == attempt
                assert emitted[-1]["outcome"] == "defrag_failed"

            # Final attempt hits the retry limit and skips the stuck exchange.
            messages = cc._micro_compact(messages)

        assert cc._micro_compact_cursor > 3
        assert cc._micro_compact_consecutive_failures == 0
        assert emitted[-1]["outcome"] == "exchange_skipped"

    def test_length_stop_after_successful_defrag_bounds_retries_and_skips_stuck_exchange(self):
        cc = _micro_compressor()
        messages = _micro_conversation(exchanges=8)
        cc._micro_compact_rolling_summary = "existing rolling summary " * 50
        messages[2] = {
            "role": "assistant",
            "content": cc._render_micro_marker_content(cc._micro_compact_rolling_summary),
            COMPRESSED_SUMMARY_METADATA_KEY: True,
            MICRO_COMPACT_MARKER_KEY: True,
        }
        cc._micro_compact_cursor = 3

        call_count = 0

        def defrag_once_then_always_length(**_kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 2:
                # First defrag attempt succeeds.
                return SimpleNamespace(
                    choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content="compact defrag"))]
                )
            return SimpleNamespace(
                choices=[SimpleNamespace(finish_reason="length", message=SimpleNamespace(content="truncated"))]
            )

        emitted: list[dict] = []
        with (
            patch("agent.auxiliary_client.call_llm", side_effect=defrag_once_then_always_length),
            patch("agent.micro_compaction.publish_micro", side_effect=lambda payload, **_kw: emitted.append(payload)),
        ):
            # Pass 1: length stop -> defrag succeeds once.
            messages = cc._micro_compact(messages)
            assert emitted[-1]["outcome"] == "defrag"
            assert cc._micro_compact_cursor == 3
            assert cc._micro_compact_consecutive_failures == 0

            # Subsequent passes on the same stuck exchange do not re-defrag forever; they count and skip.
            for _ in range(_MICRO_COMPACT_MAX_CONSECUTIVE_FAILURES):
                messages = cc._micro_compact(messages)

        assert cc._micro_compact_cursor > 3
        assert cc._micro_compact_consecutive_failures == 0
        assert emitted[-1]["outcome"] == "exchange_skipped"

    def test_merge_rollback_on_cas_conflict_and_db_exception_leaves_original_dicts_unmodified(self, caplog):
        for exc_factory, expected_outcome in [
            (lambda: StaleHeldHistory("stale"), "stale_generation"),
            (lambda: RuntimeError("disk I/O error"), "db_sync_failed"),
        ]:
            cc = _micro_compressor()
            cc._micro_summarize_one = lambda _text: "NEW SUMMARY"
            cc._session_db = object()
            cc._session_id = "sess-rollback"
            cc._micro_compact_rolling_summary = "OLD SUMMARY"

            u1 = {
                "role": "user",
                "content": "first user turn",
                "display_metadata": {"source": "cli"},
                _DB_PERSISTED_MARKER: True,
            }
            stale_micro = {
                "role": "assistant",
                "content": cc._render_micro_marker_content("OLD SUMMARY"),
                COMPRESSED_SUMMARY_METADATA_KEY: True,
                MICRO_COMPACT_MARKER_KEY: True,
                _DB_PERSISTED_MARKER: True,
            }
            u2 = {"role": "user", "content": "second user turn", _DB_PERSISTED_MARKER: True}
            messages = [
                {"role": "system", "content": "sys"},
                u1,
                stale_micro,
                u2,
                {"role": "assistant", "content": "answer " + "a" * 400, _DB_PERSISTED_MARKER: True},
                {"role": "user", "content": "tail user 1"},
                {"role": "assistant", "content": "tail assistant 1"},
                {"role": "user", "content": "tail user 2"},
                {"role": "assistant", "content": "tail assistant 2"},
            ]
            u1_snapshot = dict(u1)
            u1_meta_snapshot = dict(u1["display_metadata"])
            cc._micro_compact_cursor = 3
            pre_cursor = cc._micro_compact_cursor
            pre_summary = cc._micro_compact_rolling_summary

            emitted: list[dict] = []
            with (
                patch("agent.conversation_compression_archive.commit_compaction", side_effect=exc_factory()),
                patch("agent.micro_compaction.publish_micro", side_effect=lambda payload, **_kw: emitted.append(payload)),
                caplog.at_level(logging.WARNING, logger="agent.context_compressor"),
            ):
                result = cc._micro_compact(messages)

            assert result is messages
            # Original user dict was NOT mutated in place by _merge_adjacent_user_turns.
            assert u1 == u1_snapshot
            assert u1["display_metadata"] == u1_meta_snapshot
            assert u1[_DB_PERSISTED_MARKER] is True
            # Cursor, rolling summary, and flush-scan flag were restored.
            assert cc._micro_compact_cursor == pre_cursor
            assert cc._micro_compact_rolling_summary == pre_summary
            assert cc._flush_scan_cursor_invalidated is False
            assert emitted and emitted[-1]["outcome"] == expected_outcome
            if expected_outcome == "db_sync_failed":
                assert any("Micro-compaction DB sync failed" in rec.message for rec in caplog.records)


class TestNativeCompactionFixes:
    def test_prune_pre_checkpoint_scales_budgets_for_small_context_length(self):
        checkpoint = {"type": "compaction", "encrypted_content": "blob"}
        # ~3,000 tokens each (~12,000 ASCII chars at 4 chars/token).
        older_user = {"role": "user", "content": "A" * 12_000}
        newer_user = {"role": "user", "content": "B" * 12_000}
        summary = {
            "role": "assistant",
            "content": "S" * 12_000,
            COMPRESSED_SUMMARY_METADATA_KEY: True,
        }
        items = [summary, older_user, newer_user, checkpoint, {"role": "user", "content": "post"}]

        # With a 16,000-token context window: user budget = 4,000 tokens, summary budget = 2,000 tokens.
        # Summary (~3,000 tokens) exceeds 2,000 and is dropped; newer_user (~3,000) fits, older_user (~3,000) is truncated.
        pruned_small = prune_pre_checkpoint_items(items, context_length=16_000)
        assert not any(m.get(COMPRESSED_SUMMARY_METADATA_KEY) for m in pruned_small)
        retained_users = [m for m in pruned_small if m.get("role") == "user" and m.get("content") != "post"]
        assert len(retained_users) == 2
        assert retained_users[-1]["content"] == newer_user["content"]
        assert len(retained_users[0]["content"]) < len(older_user["content"])

        # With a huge context window (1M), budgets cap at 64,000 / 32,000 — everything above fits whole.
        pruned_large = prune_pre_checkpoint_items(items, context_length=1_000_000)
        assert any(m.get(COMPRESSED_SUMMARY_METADATA_KEY) for m in pruned_large)
        assert RETAINED_USER_MESSAGE_TOKEN_BUDGET == 64_000
        assert RETAINED_SUMMARY_TOKEN_BUDGET == 32_000

    def test_prune_pre_checkpoint_deducts_current_image_token_cost_per_image(self):
        checkpoint = {"type": "compaction", "encrypted_content": "blob"}
        img = {"type": "input_image", "image_url": "data:image/png;base64,AAAA"}
        two_images = {"role": "user", "content": [img, img]}
        older_ask = {"role": "user", "content": "older ask"}
        items = [older_ask, two_images, checkpoint]

        with image_cost_context(1_200):
            # 2 images = 2,400 tokens. Budget 2,399 cannot keep two_images (and stops older_ask).
            assert prune_pre_checkpoint_items(items, retained_user_token_budget=2_399) == [checkpoint]
            # Budget 2,400 keeps two_images exactly, leaving 0 for older_ask.
            assert prune_pre_checkpoint_items(items, retained_user_token_budget=2_400) == [checkpoint, two_images]
            # Budget 2,500 keeps both two_images and older_ask.
            assert prune_pre_checkpoint_items(items, retained_user_token_budget=2_500) == [
                checkpoint, older_ask, two_images,
            ]

    def test_adapter_forwards_context_length_to_prune_pre_checkpoint_items(self):
        checkpoint = {"type": "compaction", "encrypted_content": "blob"}
        messages = [
            {"role": "user", "content": "A" * 16_000},
            {"role": "user", "content": "B" * 16_000},
            {"role": "assistant", "content": "done", "codex_reasoning_items": [checkpoint]},
            {"role": "user", "content": "next"},
        ]

        out = _chat_messages_to_responses_input(
            messages, native_compaction_eligible=True, context_length=16_000,
        )
        # 16,000 * 0.25 = 4,000 user tokens (~16,000 chars): newer ask fits, older ask dropped.
        retained_pre = [
            item for item in out
            if item.get("role") == "user" and item.get("content") != "next"
        ]
        assert len(retained_pre) == 1
        assert retained_pre[0]["content"] == "B" * 16_000

    def test_native_replay_route_carries_cached_context_length(self):
        agent = SimpleNamespace(
            api_mode="codex_responses",
            provider="openai-codex",
            base_url="https://chatgpt.com/backend-api/codex",
            model="gpt-5.4",
            codex_responses_native_compaction="auto",
            compression_enabled=True,
            compression_checkpoint_required=False,
            context_compressor=SimpleNamespace(_resolved_context_length=32_000, threshold_tokens=24_000),
        )
        route = native_replay_route(agent)
        assert route is not None
        assert route.context_length == 32_000

    def test_estimated_replay_and_outgoing_request_items_match_for_small_context_window(self):
        checkpoint = {"type": "compaction", "encrypted_content": "blob"}
        # 32K window -> 8K user token budget (~32K ASCII chars) and 4K summary token budget (~16K ASCII chars).
        # Summary is ~5K tokens (20K chars -> dropped under 32K window, kept under 256K default).
        # Two user turns are ~6K tokens each (24K chars -> newer fits, older truncated under 32K window).
        pre_summary = {
            "role": "assistant",
            "content": "S" * 20_000,
            COMPRESSED_SUMMARY_METADATA_KEY: True,
        }
        older_user = {"role": "user", "content": "A" * 24_000}
        newer_user = {"role": "user", "content": "B" * 24_000}
        messages = [
            pre_summary,
            older_user,
            {"role": "assistant", "content": "ack"},
            newer_user,
            {"role": "assistant", "content": "done", "codex_reasoning_items": [checkpoint]},
            {"role": "user", "content": "next"},
        ]
        transport = ResponsesApiTransport()
        agent = SimpleNamespace(
            api_mode="codex_responses",
            provider="openai-codex",
            base_url="https://chatgpt.com/backend-api/codex",
            model="gpt-5.4",
            codex_responses_native_compaction="auto",
            compression_enabled=True,
            compression_checkpoint_required=False,
            context_compressor=SimpleNamespace(_resolved_context_length=32_000, threshold_tokens=24_000),
            max_tokens=None,
            session_id="sess-32k",
            _get_transport=lambda: transport,
            _prepare_messages_for_non_vision_model=lambda msgs: msgs,
            _resolved_api_call_timeout=lambda: 60.0,
            _endpoint_reasoning_payload=lambda: None,
            _codex_reasoning_replay_enabled=True,
        )

        route = native_replay_route(agent)
        estimated_items = native_responses_replay_items(route, messages)
        outgoing_kwargs = _build_codex_kwargs(
            agent,
            [{"role": "system", "content": "sys"}, *messages],
            tools_for_api=[],
            reasoning_config=None,
            request_overrides=None,
            cache_scope_id="scope-32k",
        )
        outgoing_items = outgoing_kwargs["input"]

        assert estimated_items is not None
        assert outgoing_items == estimated_items
        # Verify the 32K scaled budgets actually bound both estimate and outgoing payload:
        # summary (>4K tokens) is dropped, and older_user is truncated (never kept whole).
        outgoing_texts = [flatten_message_text(item.get("content")) for item in outgoing_items if isinstance(item, dict)]
        assert not any(text.startswith("SSS") for text in outgoing_texts)
        retained_older = [text for text in outgoing_texts if text.startswith("AAA")]
        assert len(retained_older) == 1
        assert len(retained_older[0]) < len(older_user["content"])
        # Contrast with omitting context_length (default 64K/32K budgets): both summary and older_user fit whole.
        unbounded_items = transport.convert_messages(
            messages,
            is_codex_backend=True,
            base_url=agent.base_url,
            model=agent.model,
            context_management=outgoing_kwargs["context_management"],
        )
        unbounded_texts = [flatten_message_text(item.get("content")) for item in unbounded_items if isinstance(item, dict)]
        assert pre_summary["content"] in unbounded_texts
        assert older_user["content"] in unbounded_texts
