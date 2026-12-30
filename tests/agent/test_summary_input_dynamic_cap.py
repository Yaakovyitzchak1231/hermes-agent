"""Dynamic scaling of compaction summary input cap from resolved auxiliary context window."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent.context_compressor import ContextCompressor, _SUMMARY_INPUT_MAX_CHARS
from agent.context_compressor_sampling import _SUMMARY_INPUT_HARD_MAX_CHARS
from agent.conversation_compression import check_compression_model_feasibility
from agent.conversation_compression_feasibility import _drop_stale_ceiling
from agent.prepared_compaction import _worker_copy


def _llm_response(text: str = "## Historical Task Snapshot\nDone.") -> MagicMock:
    resp = MagicMock()
    resp.choices = [MagicMock()]
    resp.choices[0].message = MagicMock()
    resp.choices[0].message.content = text
    resp.choices[0].finish_reason = "stop"
    return resp


def _make_turns(n_turns: int, body_chars: int = 5_000) -> list[dict]:
    turns: list[dict] = [{"role": "user", "content": "Initial task request"}]
    for i in range(n_turns):
        turns.append({"role": "assistant", "content": f"step-{i:04d} " + ("a" * body_chars)})
        turns.append({"role": "user", "content": f"followup-{i:04d} ok"})
    return turns


class TestEffectiveSummaryInputMaxChars:
    def test_1m_context_scales_to_hard_ceiling_and_does_not_truncate_450k_transcript(self):
        c = ContextCompressor(
            model="claude-opus-5-6[1m]", quiet_mode=True, config_context_length=1_000_000, tail_mode="lean",
        )
        assert c._effective_summary_input_max_chars() == _SUMMARY_INPUT_HARD_MAX_CHARS

        # ~450K chars raw (90 assistant turns * 5K chars) — previously truncated at 160K.
        turns = _make_turns(90, body_chars=5_000)
        with patch("agent.context_compressor.call_llm", return_value=_llm_response()) as mock_call:
            c._begin_compression_telemetry(current_tokens=400_000)
            summary = c._generate_summary(turns)

        assert summary is not None
        assert mock_call.call_count == 1
        telemetry = c._active_compression_telemetry or {}
        assert telemetry["summary_input_chars"] > 400_000
        assert telemetry["summary_input_omitted_chars"] == 0
        assert telemetry["summary_input_elided_record_count"] == 0
        sent_text = "\n".join(m.get("content") or "" for m in mock_call.call_args.kwargs["messages"])
        assert "chars elided" not in sent_text
        assert "step-0045" in sent_text

    def test_1m_context_legacy_mode_does_not_truncate_400k_transcript(self):
        c = ContextCompressor(
            model="claude-opus-5-6[1m]", quiet_mode=True, config_context_length=1_000_000, tail_mode="legacy",
        )
        turns = _make_turns(80, body_chars=5_000)
        with patch("agent.context_compressor.call_llm", return_value=_llm_response()) as mock_call:
            summary = c._generate_summary(turns)

        assert summary is not None
        prompt = "\n".join(m.get("content") or "" for m in mock_call.call_args.kwargs["messages"])
        assert "summary input truncated" not in prompt
        assert "step-0040" in prompt

    def test_genuine_overflow_above_1m_dynamic_ceiling_engages_sampling(self):
        c = ContextCompressor(
            model="claude-opus-5-6[1m]", quiet_mode=True, config_context_length=1_000_000, tail_mode="lean",
        )
        # 240 turns * 5,000 chars = ~1.2M chars (> 1M ceiling).
        turns = _make_turns(240, body_chars=5_000)
        with patch("agent.context_compressor.call_llm", return_value=_llm_response()) as mock_call:
            c._begin_compression_telemetry(current_tokens=900_000)
            summary = c._generate_summary(turns)

        assert summary is not None
        assert mock_call.call_count == 1
        telemetry = c._active_compression_telemetry or {}
        assert telemetry["summary_input_chars"] > _SUMMARY_INPUT_HARD_MAX_CHARS
        assert telemetry["summary_input_sampled_chars"] <= _SUMMARY_INPUT_HARD_MAX_CHARS
        assert telemetry["summary_input_omitted_chars"] > 0
        assert telemetry["summary_input_elided_record_count"] > 0
        sent_text = "\n".join(m.get("content") or "" for m in mock_call.call_args.kwargs["messages"])
        assert "chars elided" in sent_text
        assert "step-0239" in sent_text

    @pytest.mark.parametrize("ctx_len", [64_000, 100_000])
    def test_small_window_preserves_160k_floor(self, ctx_len):
        c = ContextCompressor(model="small-model", quiet_mode=True, config_context_length=ctx_len)
        assert c._effective_summary_input_max_chars() == _SUMMARY_INPUT_MAX_CHARS

    def test_unknown_separate_summary_model_falls_back_to_160k(self):
        c = ContextCompressor(
            model="claude-opus-5-6[1m]",
            summary_model_override="mystery-small-summarizer",
            quiet_mode=True,
            config_context_length=1_000_000,
        )
        assert c._effective_aux_context is None
        assert c._effective_summary_input_max_chars() == _SUMMARY_INPUT_MAX_CHARS

        # Once feasibility resolves the separate summary model's context, the cap scales.
        c._effective_aux_context = 500_000
        assert c._effective_summary_input_max_chars() == 750_000

    def test_aux_context_ceiling_clamps_dynamic_cap(self):
        c = ContextCompressor(
            model="claude-opus-5-6[1m]", quiet_mode=True, config_context_length=1_000_000,
        )
        c._effective_aux_context = 1_000_000
        c._aux_context_ceiling = 128_000
        assert c._effective_summary_input_max_chars() == 192_000

    def test_explicit_instance_and_class_overrides_are_honored(self):
        c = ContextCompressor(
            model="claude-opus-5-6[1m]", quiet_mode=True, config_context_length=1_000_000,
        )
        c._SUMMARY_INPUT_MAX_CHARS = 42_000
        assert c._effective_summary_input_max_chars() == 42_000

        class CustomCapCompressor(ContextCompressor):
            _SUMMARY_INPUT_MAX_CHARS = 75_000

        sub = CustomCapCompressor(
            model="claude-opus-5-6[1m]", quiet_mode=True, config_context_length=1_000_000,
        )
        assert sub._effective_summary_input_max_chars() == 75_000

    def test_classmethod_sampling_and_bounding_keep_160k_default_and_accept_override(self):
        content = "x" * 250_000
        default_bounded = ContextCompressor._bound_summary_input(content)
        assert len(default_bounded) <= _SUMMARY_INPUT_MAX_CHARS
        assert "summary input truncated" in default_bounded

        assert ContextCompressor._bound_summary_input(content, max_chars=300_000) == content

        records = [f"rec-{i:03d}-" + ("y" * 4_000) for i in range(60)]
        sampled_default, cov_default = ContextCompressor._sample_summary_records(records)
        assert len(sampled_default) <= _SUMMARY_INPUT_MAX_CHARS
        assert cov_default["omitted_chars"] > 0

        sampled_wide, cov_wide = ContextCompressor._sample_summary_records(records, max_chars=300_000)
        assert cov_wide["omitted_chars"] == 0
        assert "chars elided" not in sampled_wide

    def test_update_model_runtime_change_and_drop_stale_ceiling_clear_effective_aux_context(self):
        c = ContextCompressor(
            model="claude-opus-5-6[1m]", quiet_mode=True, config_context_length=1_000_000,
        )
        c._effective_aux_context = 1_000_000
        c._effective_aux_model = "claude-opus-5-6[1m]"

        # Same-runtime window shrink on main route refreshes _effective_aux_context.
        c.update_model("claude-opus-5-6[1m]", 200_000)
        assert c._effective_aux_context == 200_000
        assert c._effective_summary_input_max_chars() == 300_000

        # Runtime switch clears _effective_aux_context and _effective_aux_model.
        c.update_model("smaller-model", 100_000)
        assert c._effective_aux_context is None
        assert c._effective_aux_model is None
        assert c._effective_summary_input_max_chars() == _SUMMARY_INPUT_MAX_CHARS

        # _drop_stale_ceiling clears _effective_aux_context and _effective_aux_model even when ceiling is None.
        c._effective_aux_context = 1_000_000
        c._effective_aux_model = "big-aux-model"
        c._aux_context_ceiling = None
        agent = SimpleNamespace(context_compressor=c, _compression_feasibility_checked=True)
        _drop_stale_ceiling(agent)
        assert c._effective_aux_context is None
        assert c._effective_aux_model is None

    def test_update_model_same_runtime_shrink_preserves_independent_aux_and_refreshes_main_route(self):
        # Independent auxiliary summary_model: shrinking main context_length preserves _effective_aux_context.
        c_indep = ContextCompressor(
            model="claude-opus-5-6[1m]",
            summary_model_override="big-aux-model",
            quiet_mode=True,
            config_context_length=1_000_000,
        )
        c_indep._effective_aux_context = 1_000_000
        c_indep._effective_aux_model = "big-aux-model"
        c_indep.update_model("claude-opus-5-6[1m]", 200_000)
        assert c_indep._effective_aux_context == 1_000_000
        assert c_indep._effective_summary_input_max_chars() == _SUMMARY_INPUT_HARD_MAX_CHARS

        # Independent probed aux model (configured via auxiliary.compression, summary_model==""): preserved.
        c_probed = ContextCompressor(
            model="claude-opus-5-6[1m]", quiet_mode=True, config_context_length=1_000_000,
        )
        c_probed._effective_aux_context = 1_000_000
        c_probed._effective_aux_model = "big-aux-model"
        c_probed.update_model("claude-opus-5-6[1m]", 200_000)
        assert c_probed._effective_aux_context == 1_000_000
        assert c_probed._effective_summary_input_max_chars() == _SUMMARY_INPUT_HARD_MAX_CHARS

        # Explicit summary_model == model (shares main route): shrinking refreshes _effective_aux_context.
        c_same = ContextCompressor(
            model="claude-opus-5-6[1m]",
            summary_model_override="claude-opus-5-6[1m]",
            quiet_mode=True,
            config_context_length=1_000_000,
            max_tokens=16_000,
        )
        c_same._effective_aux_context = 1_000_000
        c_same._effective_aux_model = "claude-opus-5-6[1m]"
        c_same.update_model("claude-opus-5-6[1m]", 200_000)
        assert c_same._effective_aux_context == 200_000
        assert c_same._effective_summary_input_max_chars() == int((200_000 - 16_000) * 0.50 * 3)

    def test_summary_model_fallen_back_uses_main_window_and_recalculates_retry_prompt(self):
        c = ContextCompressor(
            model="small-main-model",
            summary_model_override="big-aux-model",
            quiet_mode=True,
            config_context_length=128_000,
            max_tokens=8_000,
            tail_mode="lean",
        )
        c._effective_aux_context = 1_000_000
        c._effective_aux_model = "big-aux-model"
        assert c._effective_summary_input_max_chars() == _SUMMARY_INPUT_HARD_MAX_CHARS

        # Direct flag check: fallen back to main model uses main context_length minus max_tokens.
        c._summary_model_fallen_back = True
        expected_main_cap = int((128_000 - 8_000) * 0.50 * 3)  # 180_000
        assert c._effective_summary_input_max_chars() == expected_main_cap

        # End-to-end _generate_summary: first call uses 1M aux cap (~400K unsampled), fails,
        # falls back to main model, and retry rebuilds the prompt under the 180K main cap.
        c._summary_model_fallen_back = False
        turns = _make_turns(80, body_chars=5_000)
        seen_prompt_lens: list[int] = []

        def fake_call_llm(**kwargs):
            prompt_len = sum(len(m.get("content") or "") for m in kwargs["messages"])
            seen_prompt_lens.append(prompt_len)
            if len(seen_prompt_lens) == 1:
                kwargs["route_info"].update({"provider": "openrouter", "model": "big-aux-model"})
                raise RuntimeError("500 upstream error on aux model")
            kwargs["route_info"].update({"provider": "anthropic", "model": "small-main-model"})
            return _llm_response()

        with patch("agent.context_compressor.call_llm", side_effect=fake_call_llm):
            c._begin_compression_telemetry(current_tokens=100_000)
            summary = c._generate_summary(turns)

        assert summary is not None
        assert len(seen_prompt_lens) == 2
        assert seen_prompt_lens[0] > 400_000
        assert seen_prompt_lens[1] < 210_000
        telemetry = c._active_compression_telemetry or {}
        assert telemetry["summary_input_sampled_chars"] <= expected_main_cap
        assert telemetry["summary_input_omitted_chars"] > 0

    def test_summary_model_override_mismatching_probed_route_does_not_reuse_stale_aux_context(self):
        # Separate override differing from probed 1M aux route falls back to 160K floor.
        c_sep = ContextCompressor(
            model="small-main-model",
            summary_model_override="custom-small-override",
            quiet_mode=True,
            config_context_length=128_000,
        )
        c_sep._effective_aux_context = 1_000_000
        c_sep._effective_aux_model = "configured-1m-aux"
        assert c_sep._effective_summary_input_max_chars() == _SUMMARY_INPUT_MAX_CHARS

        # Override matching self.model while probed route was a 1M aux model uses main context_length.
        c_main = ContextCompressor(
            model="medium-main-model",
            summary_model_override="medium-main-model",
            quiet_mode=True,
            config_context_length=200_000,
            max_tokens=16_000,
        )
        c_main._effective_aux_context = 1_000_000
        c_main._effective_aux_model = "configured-1m-aux"
        assert c_main._effective_summary_input_max_chars() == int((200_000 - 16_000) * 0.50 * 3)

    def test_feasibility_probe_records_effective_aux_context_even_without_lowering_threshold(self):
        c = ContextCompressor(
            model="main-model",
            summary_model_override="big-aux-model",
            quiet_mode=True,
            config_context_length=1_000_000,
        )
        assert c._effective_aux_context is None
        assert c._effective_summary_input_max_chars() == _SUMMARY_INPUT_MAX_CHARS

        agent = SimpleNamespace(
            compression_enabled=True,
            context_compressor=c,
            model="main-model",
            provider="anthropic",
            base_url="https://api.anthropic.com",
            _compression_warning=None,
            _last_feasibility_notice=None,
            _current_main_runtime=dict,
        )
        fake_client = SimpleNamespace(base_url="https://api.anthropic.com", api_key="k")
        with (
            patch("agent.auxiliary_client.get_text_auxiliary_client", return_value=(fake_client, "big-aux-model")),
            patch("agent.auxiliary_task_config._get_auxiliary_task_config", return_value={"provider": "anthropic"}),
            patch("agent.model_metadata.get_model_context_length", return_value=1_000_000),
        ):
            check_compression_model_feasibility(agent)

        assert c._effective_aux_context == 1_000_000
        assert c._aux_context_ceiling is None
        assert c._effective_summary_input_max_chars() == _SUMMARY_INPUT_HARD_MAX_CHARS

    def test_prepared_compaction_worker_copy_preserves_dynamic_cap(self):
        c = ContextCompressor(
            model="claude-opus-5-6[1m]",
            summary_model_override="claude-opus-5-6[1m]",
            quiet_mode=True,
            config_context_length=1_000_000,
            tail_mode="lean",
        )
        c._effective_aux_context = 1_000_000
        worker = _worker_copy(c)
        assert worker._effective_aux_context == 1_000_000
        assert worker._effective_summary_input_max_chars() == c._effective_summary_input_max_chars()

        turns = _make_turns(80, body_chars=5_000)
        with patch("agent.context_compressor.call_llm", return_value=_llm_response()) as mock_call:
            summary = worker._generate_summary(turns)

        assert summary is not None
        assert mock_call.call_count == 1
        telemetry = worker._active_compression_telemetry or {}
        assert telemetry["summary_input_omitted_chars"] == 0
        assert telemetry["summary_input_elided_record_count"] == 0
