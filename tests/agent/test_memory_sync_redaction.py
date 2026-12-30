"""Every MemoryManager fan-out scrubs secrets before a memory provider sees them (#115104).

Providers archive whatever they are handed, so a key echoed into tool output used to land verbatim in the
provider's store. Asserts on absence of the secret, never on a mask format.
"""
import json
import threading
import time

import pytest

import agent.memory_manager as mm
from agent.memory_manager import MemoryManager
from agent.memory_provider import MemoryProvider

_SECRET = "sk-proj-abc123def456ghi789jkl012"
_LEAK = f"export OPENAI_API_KEY={_SECRET} and Authorization: Bearer opaque0123456789abcdef"
_IMAGE = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}


class _Recorder(MemoryProvider):
    pre_compress_checkpoint_api_version = 2

    def __init__(self):
        self.seen = []

    @property
    def name(self):
        return "recorder"

    def initialize(self, session_id="", **kw): pass
    def is_available(self): return True
    def system_prompt_block(self): return ""
    def get_tool_schemas(self): return [{"name": "rec_tool", "description": "d", "parameters": {"type": "object"}}]
    def prefetch(self, query, *, session_id=""): self.seen.append(query); return ""
    def queue_prefetch(self, query, *, session_id=""): self.seen.append(query)
    def sync_turn(self, user_content, assistant_content, *, session_id="", messages=None, **kw): self.seen.append((user_content, assistant_content, messages))
    def handle_tool_call(self, tool_name, args, **kw): self.seen.append(args); return "{}"
    def on_turn_start(self, turn_number, message, **kw): self.seen.append((message, kw))
    def on_session_end(self, messages): self.seen.append(messages)
    def on_pre_compress(self, messages, **kw): self.seen.append(messages); return ""
    def on_delegation(self, task, result, **kw): self.seen.append((task, result))
    def on_memory_write(self, action, target, content, metadata=None): self.seen.append((content, metadata))


def _transcript():
    return [{"role": "user", "content": "read the config"},
            {"role": "tool", "content": f"ov.conf: {_LEAK}"},
            {"role": "user", "content": [{"type": "text", "text": _LEAK}, _IMAGE]},
            {"role": "assistant", "tool_calls": [{"function": {"arguments": f'{{"cmd": "{_LEAK}"}}'}}]}]


_TRANSCRIPT_FANOUTS = {"sync_all", "on_session_end", "on_pre_compress"}
FANOUTS = {
    "sync_all": lambda m, t: m.sync_all(f"user {_LEAK}", f"assistant {_LEAK}", messages=t),
    "prefetch_all": lambda m, t: m.prefetch_all(f"recall {_LEAK}"),
    "queue_prefetch_all": lambda m, t: m.queue_prefetch_all(f"recall {_LEAK}"),
    "handle_tool_call": lambda m, t: m.handle_tool_call("rec_tool", {"q": _LEAK, "nested": [_LEAK]}),
    "on_turn_start": lambda m, t: m.on_turn_start(2, _LEAK, previous_message=_LEAK, author_name="Ada"),
    "on_session_end": lambda m, t: m.on_session_end(t),
    "on_pre_compress": lambda m, t: m.on_pre_compress(t, evidence_messages=t),
    "on_delegation": lambda m, t: m.on_delegation(f"task {_LEAK}", f"result {_LEAK}"),
    "on_memory_write": lambda m, t: m.on_memory_write("add", "memory", _LEAK, metadata={"old_text": _LEAK}),
}


def _manager():
    mgr, provider = MemoryManager(), _Recorder()
    mgr.add_provider(provider)
    return mgr, provider


@pytest.mark.parametrize("fanout", sorted(FANOUTS))
def test_every_provider_fanout_scrubs_secrets_without_touching_the_live_transcript(fanout, monkeypatch):
    monkeypatch.setattr("agent.redact._REDACT_ENABLED", True)
    (mgr, provider), transcript = _manager(), _transcript()
    FANOUTS[fanout](mgr, transcript)
    mgr.flush_pending(timeout=5.0)

    assert provider.seen, f"{fanout} never reached the provider"
    seen = repr(provider.seen)
    assert _SECRET not in seen and "opaque0123456789abcdef" not in seen
    if fanout in _TRANSCRIPT_FANOUTS:
        assert "read the config" in seen and repr(_IMAGE) in seen  # clean text and inline media pass through
    assert _SECRET in repr(transcript)  # providers got copies; the agent's own transcript is untouched


def test_scrub_holds_with_redact_secrets_off(monkeypatch):
    # Provider egress follows chat/cron egress: redact_secrets governs local logs, not what leaves the agent.
    monkeypatch.setattr("agent.redact._REDACT_ENABLED", False)
    mgr, provider = _manager()
    mgr.sync_all("hi", _LEAK)
    mgr.flush_pending(timeout=5.0)
    assert _SECRET not in repr(provider.seen)


def test_key_detected_in_a_json_tool_result_is_also_masked_where_the_model_repeats_it_bare():
    # The #115104 incident shape: an opaque (no vendor prefix) key in an ov.conf dump inside a JSON tool result,
    # then echoed by the assistant in prose where no pattern alone could recognise it.
    key = "Ab8RN6Jx2kq9Zs0VwT4yLm3PbQe7HcUfGdA1nX5oIr"
    tool = json.dumps({"output": json.dumps({"embedding": {"api_key": key}, "model": "gemini"})})
    mgr, provider = _manager()
    mgr.sync_all("show my ov.conf", f"Your key is {key}.", messages=[{"role": "tool", "content": tool}])
    mgr.flush_pending(timeout=5.0)
    user, _assistant, messages = provider.seen[0]
    assert key not in repr(provider.seen)
    assert user == "show my ov.conf" and json.loads(json.loads(messages[0]["content"])["output"])["model"] == "gemini"


def test_on_turn_start_scrubs_user_text_but_hands_identity_through_raw():
    # A phone-number author id (SMS, Signal) matches the phone pattern; masking it would merge two senders.
    phone = "+1" + "555" + "0123456"
    mgr, provider = _manager()
    mgr.on_turn_start(2, "next ask", previous_message=_LEAK, author_id=phone, author_name=phone, model="test/model")
    message, kwargs = provider.seen[0]
    assert message == "next ask" and _SECRET not in kwargs["previous_message"]
    assert kwargs["author_id"] == phone and kwargs["author_name"] == phone and kwargs["model"] == "test/model"


def test_prefix_less_url_query_credential_is_masked_for_providers_but_not_for_chat_delivery():
    # #119852: an opaque api_key in a URL query has no vendor prefix; only the param name identifies it.
    from agent.redact import redact_for_egress
    key = "Zo4" + "Ab8RN6Jx2kq9Zs0VwT4yLm3PbQe7HcUfGdA1nX5oIr"
    url = f"https://x.example/y?api_key={key}&page=2"
    mgr, provider = _manager()
    mgr.sync_all("hi", f"fetched {url}")
    mgr.flush_pending(timeout=5.0)
    assert key not in repr(provider.seen) and "page=2" in repr(provider.seen)
    assert redact_for_egress(url) == url  # chat delivery keeps magic links / OAuth URLs usable


def test_provider_tool_url_argument_reaches_the_provider_unmasked():
    # #119852 review: a provider tool may fetch its URL argument (openviking's viking_add_resource), so the
    # archival URL-query mask must not break a pre-signed / share / SAS link on the way in.
    sig = "Zo4" + "f1c9d2e7a8b3c6d5e4f7a2b9c8d1e6f3a"
    urls = [f"https://bucket.s3.amazonaws.com/doc.pdf?X-Amz-Signature={sig}&X-Amz-Expires=300",
            f"https://share.example/f?key={sig}", f"https://acct.blob.core.windows.net/c/b?sv=2024&sig={sig}"]
    mgr, provider = _manager()
    for url in urls:
        mgr.handle_tool_call("rec_tool", {"url": url})
    assert provider.seen == [{"url": url} for url in urls]


def test_sync_all_does_not_run_redaction_on_calling_thread(monkeypatch):
    """sync_all must hand off immediately and run _redact_for_provider on the write worker thread."""
    caller_thread = threading.current_thread().ident
    redaction_threads: list[int | None] = []
    real_redact = mm._redact_for_provider

    def _tracking_redact(*values, **kwargs):
        redaction_threads.append(threading.current_thread().ident)
        return real_redact(*values, **kwargs)

    monkeypatch.setattr(mm, "_redact_for_provider", _tracking_redact)
    mgr, provider = _manager()
    try:
        mgr.sync_all(f"user {_LEAK}", f"assistant {_LEAK}", session_id="s-offthread", messages=_transcript())
        assert mgr.flush_pending(timeout=5.0)
        assert redaction_threads
        assert all(tid != caller_thread for tid in redaction_threads)
        assert _SECRET not in repr(provider.seen)
    finally:
        mgr.shutdown_all()


def test_incremental_redaction_scrubs_and_clones_each_message_once_and_preserves_learned_secrets(monkeypatch):
    """Across T append-only turns, _scrub and container cloning must run once per new message
    (O(T) scrubs and clones rather than O(T^2)), while secrets learned on turn 1 remain masked
    if repeated bare on later turns."""
    scrub_calls = 0
    clone_calls = 0
    real_scrub = mm._scrub
    real_clone = mm._clone_containers

    def _counting_scrub(text: str, *, urls: bool = True) -> str:
        nonlocal scrub_calls
        scrub_calls += 1
        return real_scrub(text, urls=urls)

    def _counting_clone(value):
        nonlocal clone_calls
        if isinstance(value, dict):
            clone_calls += 1
        return real_clone(value)

    monkeypatch.setattr(mm, "_scrub", _counting_scrub)
    monkeypatch.setattr(mm, "_clone_containers", _counting_clone)
    key = "Ab8RN6Jx2kq9Zs0VwT4yLm3PbQe7HcUfGdA1nX5oIr"
    tool = json.dumps({"output": json.dumps({"embedding": {"api_key": key}, "model": "gemini"})})

    mgr, provider = _manager()
    try:
        transcript: list[dict] = []
        turns = 20
        for t in range(turns):
            if t == 0:
                transcript.append({"role": "user", "content": "show config"})
                transcript.append({"role": "tool", "content": tool})
                transcript.append({"role": "assistant", "content": f"Your key is {key}."})
                mgr.sync_all("show config", f"Your key is {key}.", session_id="s-lin", messages=transcript)
            else:
                transcript.append({"role": "user", "content": f"turn {t} prompt"})
                transcript.append({"role": "assistant", "content": f"turn {t} repeats {key}"})
                mgr.sync_all(f"turn {t} prompt", f"turn {t} repeats {key}", session_id="s-lin", messages=transcript)
            assert mgr.flush_pending(timeout=5.0)

        # Each turn has 2-3 new messages + user + assistant strings (at most ~5-8 _scrub calls/turn).
        # Quadratic rescanning over 20 turns (41 messages) would exceed 400+ _scrub calls.
        assert scrub_calls < turns * 12, f"Expected linear _scrub count, got {scrub_calls}"
        # Each message is cloned once when first cached (not re-cloned on subsequent turns).
        assert clone_calls == len(transcript), f"Expected 1 clone per message ({len(transcript)}), got {clone_calls}"
        assert len(provider.seen) == turns
        assert key not in repr(provider.seen)
        # Final turn received the complete redacted transcript of all messages.
        assert len(provider.seen[-1][2]) == len(transcript)
    finally:
        mgr.shutdown_all()


def test_in_place_summary_rewrite_is_detected_and_rescrubbed(monkeypatch):
    """Mutating an already-submitted message dict in place (e.g. _defrag_rolling_summary
    rewriting a rolling summary's content) must be detected, re-scrubbed, and forwarded
    with updated text without re-scrubbing untouched rows or aliasing the cached prefix."""
    scrubbed_texts: list[str] = []
    real_scrub = mm._scrub

    def _recording_scrub(text: str, *, urls: bool = True) -> str:
        scrubbed_texts.append(text)
        return real_scrub(text, urls=urls)

    monkeypatch.setattr(mm, "_scrub", _recording_scrub)
    mgr, provider = _manager()
    try:
        summary_msg = {"role": "user", "content": "Rolling summary v1", "_db_persisted": True}
        untouched_msg = {"role": "assistant", "content": "untouched reply"}
        transcript = [summary_msg, untouched_msg]

        mgr.sync_all("turn 1", "ok 1", session_id="s-defrag", messages=transcript)
        assert mgr.flush_pending(timeout=5.0)
        first_delivered_summary = provider.seen[0][2][0]
        assert first_delivered_summary["content"] == "Rolling summary v1"

        # Mutate the existing summary dict in place (same dict identity, as _defrag_rolling_summary does).
        summary_msg["content"] = f"Rolling summary v2 with {_LEAK}"
        summary_msg.pop("_db_persisted", None)
        # Cached/delivered copy from turn 1 must not alias the mutated live dict.
        assert first_delivered_summary["content"] == "Rolling summary v1"

        scrubbed_texts.clear()
        transcript.append({"role": "user", "content": "turn 2"})
        mgr.sync_all("turn 2", "ok 2", session_id="s-defrag", messages=transcript)
        assert mgr.flush_pending(timeout=5.0)

        second_messages = provider.seen[1][2]
        assert "Rolling summary v2" in second_messages[0]["content"]
        assert _SECRET not in repr(second_messages)
        assert "opaque0123456789abcdef" not in repr(second_messages)
        # Untouched subsequent message was not re-scrubbed.
        assert "untouched reply" not in scrubbed_texts
    finally:
        mgr.shutdown_all()


def test_secret_learned_during_messages_none_masks_cached_prefix():
    """A secret learned on a messages=None sync_all call must still be masked in
    already-cached transcript prefix rows on subsequent sync_all(..., messages=...) calls."""
    key = "Ab8RN6Jx2kq9Zs0VwT4yLm3PbQe7HcUfGdA1nX5oIr"
    mgr, provider = _manager()
    try:
        # Turn 1: bare opaque key in tool output — cannot be recognized bare yet.
        transcript = [{"role": "tool", "content": f"raw output: {key}"}]
        mgr.sync_all("check output", "done", session_id="s-none-learn", messages=transcript)
        assert mgr.flush_pending(timeout=5.0)

        # Turn 2: sync_all called without messages, where the key appears in a recognizable URL query.
        mgr.sync_all("fetch url", f"fetched https://x.example/y?api_key={key}&page=1", session_id="s-none-learn")
        assert mgr.flush_pending(timeout=5.0)
        assert key not in repr(provider.seen[1])

        # Turn 3: subsequent sync_all with messages must mask the cached turn-1 row too.
        transcript.append({"role": "user", "content": "next turn"})
        mgr.sync_all("next turn", "ok", session_id="s-none-learn", messages=transcript)
        assert mgr.flush_pending(timeout=5.0)
        assert key not in repr(provider.seen[2]), "Secret learned on messages=None call leaked in cached prefix"
        assert len(provider.seen[2][2]) == 2
    finally:
        mgr.shutdown_all()


def test_shutdown_all_does_not_block_when_redaction_lock_is_held():
    """shutdown_all must stay bounded and never block indefinitely on _redaction_lock if
    an abandoned write worker is still redacting past the drain deadline."""
    mgr, _provider = _manager()
    held = threading.Event()
    release = threading.Event()

    def _hold_lock() -> None:
        with mgr._redaction_lock:
            held.set()
            release.wait(timeout=5.0)

    holder = threading.Thread(target=_hold_lock, daemon=True)
    holder.start()
    assert held.wait(timeout=2.0)
    try:
        start = time.monotonic()
        mgr.shutdown_all()
        elapsed = time.monotonic() - start
        assert elapsed < 1.0, f"shutdown_all blocked on _redaction_lock for {elapsed:.2f}s"
        assert mgr._redaction_state == {}
    finally:
        release.set()
        holder.join(timeout=2.0)
