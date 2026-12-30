"""A recalled bullet is stated once per ``<memory-context>`` block.

Providers merge several stores, and the manager merges several providers, so one prefetch routinely
surfaces the same fact more than once. The composed block is stamped into the user row's
``api_content`` sidecar and replayed verbatim on every later request, so a byte-identical repeat is
paid once per turn for the life of the row — while telling the model nothing the block has not
already said.

Structure is not touched: headings, prose, blank lines and ``---`` rules survive as written, so a
provider's sections still read the way it wrote them.
"""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from agent.memory_context import (
    build_memory_context_block,
    collect_seen_recall_lines,
    drop_superseded_memory_context,
    filter_unseen_recall_context,
)
from agent.message_metadata import stamp_typed_ask
from agent.turn_context import (
    build_api_messages,
    compose_multimodal_context_part,
    compose_user_api_content,
)
from tests.agent.test_turn_context import _FakeAgent, _build


def _body(block: str) -> str:
    """The provider's own content, without the wrapper and the system note that precedes it."""
    return block.split("]\n\n", 1)[1].rsplit("\n</memory-context>", 1)[0]


def test_a_repeated_bullet_is_kept_once_in_first_position():
    """Within a section a repeat is dropped; a section is delimited by a heading of ANY style.
    RetainDB writes prose headings (``Profile:`` / ``Relevant memories:``); other providers write
    markdown ones. In both shapes a placeholder bullet repeated under the second heading belongs to
    that heading and must stay, or the heading is left claiming nothing."""
    raw = "- alpha\n- beta\n- alpha\n- gamma\n"

    body = _body(build_memory_context_block(raw))

    # First-occurrence order, not a re-sort, and nothing else moved.
    assert body.splitlines() == ["- alpha", "- beta", "- gamma"]

    prose = "Profile:\n- None\nRelevant memories:\n- None\n"
    markdown = "## A\n- (none recorded)\n\n## B\n- (none recorded)\n"

    assert _body(build_memory_context_block(prose)) == prose
    assert _body(build_memory_context_block(markdown)) == markdown


def test_a_bullet_with_continuation_lines_is_never_touched():
    """Two entries can share a headline and differ underneath it. Dropping one would re-parent its
    provenance under the other and invent a record neither provider reported."""
    raw = ("- prefers draft PRs\n  (logged 12 Jan, source: supermemory)\n"
           "- prefers draft PRs\n  (logged 3 Feb, source: builtin)\n")
    nested = "- Project A\n  - status: active\n- Project B\n  - status: active\n"

    assert _body(build_memory_context_block(raw)) == raw
    assert _body(build_memory_context_block(nested)) == nested


def test_cross_turn_dedupe_drops_bullets_already_in_prior_turn_or_system_prompt():
    """Bullets already injected in an earlier turn's <memory-context> or present in the active
    system prompt are dropped from the new turn's block while newly recalled bullets survive."""
    system_prompt = (
        "You are Hermes.\n\n"
        "User prefers dark mode\n"
        "- Uses vim keybindings\n"
    )
    turn1_block = build_memory_context_block("# Hindsight Memory\n\n- fact A\n- fact B")
    history = [
        {"role": "user", "content": "turn 1", "api_content": f"turn 1\n\n{turn1_block}"},
        {"role": "assistant", "content": "ok"},
    ]
    seen = collect_seen_recall_lines(system_prompt, history)
    turn2_raw = (
        "# Hindsight Memory\n\n"
        "- fact A\n"
        "- User prefers dark mode\n"
        "- Uses vim keybindings\n"
        "- fact C\n"
    )
    body = _body(build_memory_context_block(turn2_raw, seen_lines=seen))
    assert body.splitlines() == ["# Hindsight Memory", "", "- fact C"]


def test_all_seen_bullets_suppresses_block_and_stamps_no_memory_only_sidecar():
    """When every recalled bullet was already injected earlier, no <memory-context> wrapper is
    emitted and no memory-only api_content sidecar is stamped; non-memory notes still survive."""
    turn1_block = build_memory_context_block("# Hindsight Memory\n\n- fact A\n- fact B")
    history = [
        {"role": "user", "content": "turn 1", "api_content": f"turn 1\n\n{turn1_block}"},
        {"role": "assistant", "content": "ok"},
    ]
    seen = collect_seen_recall_lines("", history)
    turn2_raw = "# Hindsight Memory\nUse this as reference.\n\n- fact A\n- fact B"

    assert filter_unseen_recall_context(turn2_raw, seen) == ""
    assert build_memory_context_block(turn2_raw, seen_lines=seen) == ""
    assert compose_user_api_content("turn 2", turn2_raw, "", seen_lines=seen) is None
    assert compose_user_api_content("turn 2", turn2_raw, "[Gateway note]", seen_lines=seen) == (
        "turn 2\n\n[Gateway note]"
    )


def test_multimodal_turn_dedupe_and_suppression():
    """Multimodal turns carry <memory-context> as a text part in content; later turns collect
    seen bullets from those parts and suppress empty blocks while keeping plugin notes."""
    turn1_block = build_memory_context_block("# Hindsight Memory\n\n- Alice drives a Subaru")
    history = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "look at this"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                {"type": "text", "text": turn1_block},
            ],
        },
        {"role": "assistant", "content": "nice photo"},
    ]
    seen = collect_seen_recall_lines("", history)

    assert compose_multimodal_context_part("# Hindsight Memory\n\n- Alice drives a Subaru", "", seen_lines=seen) is None
    assert compose_multimodal_context_part(
        "# Hindsight Memory\n\n- Alice drives a Subaru", "[Plugin note]", seen_lines=seen
    ) == "[Plugin note]"

    partial = compose_multimodal_context_part(
        "# Hindsight Memory\n\n- Alice drives a Subaru\n- Bob likes tea", "", seen_lines=seen
    )
    assert partial is not None
    assert "- Alice drives a Subaru" not in partial
    assert "- Bob likes tea" in partial


def test_cross_turn_continuation_bullets_are_never_dropped():
    """Bullets with indented continuation lines are never added to or dropped by prior_seen."""
    turn1_raw = "- prefers draft PRs\n  (logged 12 Jan, source: supermemory)\n"
    turn1_block = build_memory_context_block(turn1_raw)
    history = [{"role": "user", "content": "turn 1", "api_content": f"turn 1\n\n{turn1_block}"}]
    seen = collect_seen_recall_lines("", history)

    turn2_raw = "- prefers draft PRs\n  (logged 3 Feb, source: builtin)\n"
    assert _body(build_memory_context_block(turn2_raw, seen_lines=seen)) == turn2_raw


def test_historical_api_content_remains_byte_stable_across_turns():
    """build_api_messages replays historical api_content sidecars byte-for-byte across consecutive
    turns so provider prompt-cache prefixes stay valid."""
    agent = SimpleNamespace(
        _memory_note_superseded=False,
        _current_turn_timestamp=1_700_000_000.0,
        _current_turn_message_uid="u-2",
        _request_context_row=None,
        _copy_reasoning_content_for_api=lambda msg, api_msg: None,
        ephemeral_system_prompt="",
        api_mode="chat_completions",
        provider="openai",
        model="gpt-4o",
        base_url="",
    )
    turn1_sidecar = compose_user_api_content("turn 1", "# Hindsight Memory\n\n- fact A", "")
    assert turn1_sidecar is not None
    msg1 = {"role": "user", "content": "turn 1", "api_content": turn1_sidecar}
    msg2 = {"role": "assistant", "content": "reply 1"}
    msg3 = {"role": "user", "content": "turn 2"}

    api_turn1, _ = build_api_messages(
        agent, [msg1], current_turn_user_idx=0, ext_prefetch_cache="", plugin_user_context="",
        active_system_prompt="sys",
    )
    api_turn2, _ = build_api_messages(
        agent, [msg1, msg2, msg3], current_turn_user_idx=2,
        ext_prefetch_cache="# Hindsight Memory\n\n- fact A", plugin_user_context="",
        active_system_prompt="sys",
    )

    assert api_turn1[1]["content"] == turn1_sidecar
    assert api_turn2[1]["content"] == api_turn1[1]["content"]
    assert msg1["api_content"] == turn1_sidecar
    # Turn 2 saw only already-injected fact A -> no <memory-context> injected on turn 2.
    assert api_turn2[3]["content"] == "turn 2"
    assert "api_content" not in msg3


def test_compaction_strips_superseded_memory_context_preserves_notes_and_resets_dedupe():
    """Compaction drops superseded <memory-context> blocks from carried-over rows, preserves
    non-memory sidecar notes and media parts, and allows dropped facts to be recalled again."""
    block1 = build_memory_context_block("# Hindsight Memory\n\n- fact A")
    block2 = build_memory_context_block("# Hindsight Memory\n\n- fact B")
    block3 = build_memory_context_block("# Hindsight Memory\n\n- fact C")
    memory_note = (
        "[System: Saved memory changed after you last saw it in this conversation. "
        "What changed is listed below and supersedes the earlier copy.]\n"
        'Added to memory: "new pref"'
    )
    messages = [
        # Memory-only sidecar -> api_content deleted completely.
        {"role": "user", "content": "hello", "api_content": f"hello\n\n{block1}"},
        # Memory + gateway/memory note -> only <memory-context> removed; note preserved.
        {"role": "user", "content": "next", "api_content": f"next\n\n{block2}\n\n[Gateway note]\n\n{memory_note}"},
        # Sanitize-divergence sidecar + memory -> sanitized text preserved in api_content.
        {"role": "user", "content": "raw text", "api_content": f"sanitized text\n\n{block1}"},
        # Multimodal row -> image and user text kept, memory-only part dropped, shared note kept.
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "describe image"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                {"type": "text", "text": block3},
                {"type": "text", "text": f"{block1}\n\n[Surface note]"},
            ],
        },
    ]

    # Before compaction, fact A, B, C are all seen.
    seen_before = collect_seen_recall_lines("", messages)
    assert "- fact A" in seen_before
    assert "- fact B" in seen_before
    assert "- fact C" in seen_before

    drop_superseded_memory_context(messages)

    assert "api_content" not in messages[0]
    assert messages[1]["api_content"] == f"next\n\n[Gateway note]\n\n{memory_note}"
    assert messages[2]["api_content"] == "sanitized text"
    assert messages[3]["content"] == [
        {"type": "text", "text": "describe image"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
        {"type": "text", "text": "[Surface note]"},
    ]

    # After compaction, seen set is reset for dropped facts so they can be recalled again.
    seen_after = collect_seen_recall_lines("", messages)
    assert "- fact A" not in seen_after
    assert "- fact B" not in seen_after
    assert "- fact C" not in seen_after
    re_injected = build_memory_context_block("# Hindsight Memory\n\n- fact A", seen_lines=seen_after)
    assert "- fact A" in re_injected


def _make_wire_agent(*, turn_ts: float = 1_700_000_000.0, turn_uid: str = "u-2") -> SimpleNamespace:
    return SimpleNamespace(
        _memory_note_superseded=False,
        _current_turn_timestamp=turn_ts,
        _current_turn_message_uid=turn_uid,
        _request_context_row=None,
        _copy_reasoning_content_for_api=lambda msg, api_msg: None,
        ephemeral_system_prompt="",
        api_mode="chat_completions",
        provider="openai",
        model="gpt-4o",
        base_url="",
    )


def test_mid_turn_compaction_restores_suppressed_recall_from_raw_prefetch():
    """Preserving the raw prefetch on TurnContext lets post-compaction requests in the same turn
    re-inject facts whose earlier <memory-context> blocks were dropped during compaction."""
    turn1_block = build_memory_context_block("# Hindsight Memory\n\n- fact A")
    history = [
        {"role": "user", "content": "turn 1", "api_content": f"turn 1\n\n{turn1_block}"},
        {"role": "assistant", "content": "ok"},
    ]
    raw_prefetch = "# Hindsight Memory\n\n- fact A"

    fake_agent = _FakeAgent()
    mm = MagicMock()
    mm.prefetch_all.return_value = raw_prefetch
    fake_agent._memory_manager = mm
    with patch("agent.auxiliary_client.set_runtime_main", lambda *a, **k: None), patch(
        "hermes_cli.plugins.invoke_hook", return_value=[]
    ):
        ctx = _build(
            fake_agent,
            user_message="what did we decide about fact A?",
            conversation_history=history,
        )

    # Turn-start stamping suppressed the duplicate block, while TurnContext kept the raw prefetch.
    assert "api_content" not in ctx.messages[ctx.current_turn_user_idx]
    assert ctx.ext_prefetch_cache == raw_prefetch

    # Before mid-turn compaction: fact A is still visible on turn 1, so turn 2 stays clean.
    wire_agent = _make_wire_agent(turn_ts=fake_agent._current_turn_timestamp)
    api_before, _ = build_api_messages(
        wire_agent,
        ctx.messages,
        current_turn_user_idx=ctx.current_turn_user_idx,
        ext_prefetch_cache=ctx.ext_prefetch_cache,
        plugin_user_context=ctx.plugin_user_context,
        active_system_prompt=ctx.active_system_prompt,
    )
    assert "<memory-context>" in api_before[1]["content"]
    assert "<memory-context>" not in api_before[3]["content"]

    # Mid-turn compaction strips superseded <memory-context> from carried-over rows.
    compacted = [dict(m) for m in ctx.messages]
    drop_superseded_memory_context(compacted)
    assert "api_content" not in compacted[0]

    # Next request in the SAME turn (kept current user row): fact A reappears.
    api_after_kept, _ = build_api_messages(
        wire_agent,
        compacted,
        current_turn_user_idx=ctx.current_turn_user_idx,
        ext_prefetch_cache=ctx.ext_prefetch_cache,
        plugin_user_context=ctx.plugin_user_context,
        active_system_prompt=ctx.active_system_prompt,
    )
    assert "<memory-context>" in api_after_kept[3]["content"]
    assert "- fact A" in api_after_kept[3]["content"]

    # Next request in the SAME turn (overlay path when compaction replaced the current row):
    # fact A also reappears on the overlay row.
    overlay_messages = [{"role": "user", "content": "Compaction summary: continue task"}]
    wire_agent._request_context_row = None
    api_after_overlay, _ = build_api_messages(
        wire_agent,
        overlay_messages,
        current_turn_user_idx=None,
        ext_prefetch_cache=ctx.ext_prefetch_cache,
        plugin_user_context=ctx.plugin_user_context,
        active_system_prompt=ctx.active_system_prompt,
    )
    assert "<memory-context>" in api_after_overlay[1]["content"]
    assert "- fact A" in api_after_overlay[1]["content"]


def test_multimodal_user_pasted_memory_context_without_typed_ask_is_preserved():
    """On a multimodal turn with no TYPED_ASK stamp (no injected notes or recall), user-pasted
    <memory-context> text must survive compaction; stamped rows still strip injected blocks while
    preserving the user's typed text."""
    generated = build_memory_context_block("# Hindsight Memory\n\n- recalled fact")
    pasted = "<memory-context>\n- pasted by user\n</memory-context>"

    unstamped_pasted_first = {
        "role": "user",
        "content": [
            {"type": "text", "text": f"Please inspect this:\n{pasted}"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
        ],
    }
    unstamped_pasted_after_image = {
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
            {"type": "text", "text": pasted},
        ],
    }
    unstamped_quoted_generated = {
        "role": "user",
        "content": [
            {"type": "text", "text": f"Why did this appear?\n{generated}"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
        ],
    }
    unstamped_generated_at_part0 = {
        "role": "user",
        "content": [
            {"type": "text", "text": generated},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
        ],
    }
    stamped_with_injected = {
        "role": "user",
        "content": [
            {"type": "text", "text": f"Compare with:\n{pasted}"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
            {"type": "text", "text": generated},
        ],
    }
    stamp_typed_ask(stamped_with_injected, f"Compare with:\n{pasted}")

    messages = [
        unstamped_pasted_first,
        unstamped_pasted_after_image,
        unstamped_quoted_generated,
        unstamped_generated_at_part0,
        stamped_with_injected,
    ]
    drop_superseded_memory_context(messages)

    assert unstamped_pasted_first["content"][0]["text"] == f"Please inspect this:\n{pasted}"
    assert unstamped_pasted_after_image["content"][1]["text"] == pasted
    assert unstamped_quoted_generated["content"][0]["text"] == f"Why did this appear?\n{generated}"
    assert unstamped_generated_at_part0["content"][0]["text"] == generated
    assert stamped_with_injected["content"] == [
        {"type": "text", "text": f"Compare with:\n{pasted}"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
    ]


def test_expired_dangerous_confirmation_does_not_suppress_fresh_recall():
    """When canonicalize_replay_history expires a timestamped `confirm reboot` row and drops its
    api_content, its recalled facts are no longer visible to the model and must not suppress fresh
    recall in either build_turn_context or build_api_messages."""
    turn1_ts = 1_700_000_000.0
    turn1_block = build_memory_context_block("# Hindsight Memory\n\n- fact A")
    confirm_msg = {
        "role": "user",
        "content": "confirm reboot",
        "timestamp": turn1_ts,
        "api_content": f"confirm reboot\n\n{turn1_block}",
    }
    assistant_msg = {"role": "assistant", "content": "ok"}
    turn2_msg = {"role": "user", "content": "what about fact A?"}
    raw_prefetch = "# Hindsight Memory\n\n- fact A"

    # Expired (> 60s later): build_api_messages live-compose fallback must NOT suppress fact A.
    expired_agent = _make_wire_agent(turn_ts=turn1_ts + 120.0)
    api_expired, _ = build_api_messages(
        expired_agent,
        [dict(confirm_msg), dict(assistant_msg), dict(turn2_msg)],
        current_turn_user_idx=2,
        ext_prefetch_cache=raw_prefetch,
        plugin_user_context="",
        active_system_prompt="sys",
    )
    assert "<memory-context>" not in api_expired[1]["content"]
    assert "- fact A" in api_expired[3]["content"]

    # Fresh (<= 60s later): Turn 1's api_content survives, so Turn 2 DOES suppress fact A.
    fresh_agent = _make_wire_agent(turn_ts=turn1_ts + 30.0)
    api_fresh, _ = build_api_messages(
        fresh_agent,
        [dict(confirm_msg), dict(assistant_msg), dict(turn2_msg)],
        current_turn_user_idx=2,
        ext_prefetch_cache=raw_prefetch,
        plugin_user_context="",
        active_system_prompt="sys",
    )
    assert "- fact A" in api_fresh[1]["content"]
    assert api_fresh[3]["content"] == "what about fact A?"

    # build_turn_context also reads canonicalized replay history using the turn's admission clock.
    fake_agent = _FakeAgent()
    mm = MagicMock()
    mm.prefetch_all.return_value = raw_prefetch
    fake_agent._memory_manager = mm
    with patch("agent.auxiliary_client.set_runtime_main", lambda *a, **k: None), patch(
        "hermes_cli.plugins.invoke_hook", return_value=[]
    ), patch("agent.turn_context.time.time", return_value=turn1_ts + 120.0):
        ctx = _build(
            fake_agent,
            user_message="what about fact A?",
            conversation_history=[dict(confirm_msg), dict(assistant_msg)],
        )
    stamped = ctx.messages[ctx.current_turn_user_idx].get("api_content", "")
    assert "- fact A" in stamped


def test_non_bullet_prose_and_numbered_recall_survive_when_dash_bullets_are_deduped():
    """Deduplicating all dash bullets in one provider's output must not erase another provider's
    new prose or numbered recall entries, while heading/preamble-only shells are still dropped."""
    seen = frozenset({"- fact A", "fact A", "- fact B", "fact B"})

    # Provider 1 repeated bullet + Provider 2 bare prose -> prose survives, empty Provider 1 shell dropped.
    mixed_prose = "# Hindsight Memory\nUse this as reference.\n\n- fact A\n\nUser prefers concise answers."
    assert filter_unseen_recall_context(mixed_prose, seen) == "User prefers concise answers."
    assert "User prefers concise answers." in build_memory_context_block(mixed_prose, seen_lines=seen)

    # Provider 1 repeated bullet + Provider 2 numbered section -> numbered section survives.
    mixed_numbered = "# Provider 1\n- fact A\n\n## Provider 2\n1. First new item\n2. Second new item"
    assert filter_unseen_recall_context(mixed_numbered, seen) == "## Provider 2\n1. First new item\n2. Second new item"

    # Same section: repeated bullet + numbered item -> numbered item survives.
    inline_numbered = "- fact A\n1. New numbered fact"
    assert filter_unseen_recall_context(inline_numbered, seen) == "1. New numbered fact"

    # Unheaded prose + repeated bullet -> prose survives.
    unheaded_prose = "User works on Hermes Agent.\n- fact A"
    assert filter_unseen_recall_context(unheaded_prose, seen) == "User works on Hermes Agent."

    # Multi-section bullet-only block where every bullet was seen -> still suppressed to "".
    all_seen_multi = "## Facts\n- fact A\n\n## Preferences\n- fact B"
    assert filter_unseen_recall_context(all_seen_multi, seen) == ""
    assert build_memory_context_block(all_seen_multi, seen_lines=seen) == ""


