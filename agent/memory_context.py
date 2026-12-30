"""Memory-context fencing: how recalled memory is wrapped for the model and kept out of output.

``build_memory_context_block`` fences prefetched recall for the prompt; ``sanitize_context`` and
``StreamingContextScrubber`` strip those fences (and anything a provider pre-wrapped) from text that
leaves the agent. Pure text formatting: no provider calls, no profile state.
"""

from __future__ import annotations

from collections.abc import Sequence, Set as AbstractSet
import logging
import re
from typing import Any
from agent.message_metadata import typed_ask_text
from session_rules.turns import flatten_message_text, sanitize_context
from session_rules.voice_transcripts import VOICE_TRANSCRIPT_METADATA_KEY

logger = logging.getLogger(__name__)


def provider_visible_messages(messages: Any) -> Any:
    """Copies of transcript rows without display-only text that must stay on the host."""
    from agent.message_metadata import without_withheld_prompts

    rows = without_withheld_prompts(messages)
    if not isinstance(rows, list):
        return rows
    return [
        {
            **row,
            "display_metadata": {
                key: value
                for key, value in row["display_metadata"].items()
                if key not in {"display_text", "plugin_card", VOICE_TRANSCRIPT_METADATA_KEY}
            },
        }
        if (
            isinstance(row, dict)
            and isinstance(row.get("display_metadata"), dict)
        )
        else row
        for row in rows
    ]


def fence_recalled_context(text: str) -> str:
    """Drop recalled-context spans from a completed reply with the streaming grammar.

    Unlike ``sanitize_context`` this keeps inline prose mentioning the tag (only block-shaped
    spans are dropped), so it is safe on model output; an unterminated span drops its tail.
    Unchanged text is returned as-is, changed text is stripped of the gap the span left.
    """
    if not isinstance(text, str) or not text:
        return text
    scrubber = StreamingContextScrubber()
    fenced = scrubber.feed(text) + scrubber.flush()
    return text if fenced == text else fenced.strip()


class StreamingContextScrubber:
    """Stateful scrubber for streaming text whose memory-context spans may straddle deltas.

    ``sanitize_context`` needs both tags in one string, so a split span would leak to the UI;
    this holds back partial-tag tails between ``feed()`` calls and drops span interiors.
    One scrubber (or ``reset()``) per top-level response; call ``flush()`` at end of stream.
    """

    _OPEN_TAG = "<memory-context>"
    _CLOSE_TAG = "</memory-context>"

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._in_span: bool = False
        self._buf: str = ""
        self._at_block_boundary: bool = True

    def feed(self, text: str) -> str:
        """Return the visible portion of ``text``; a possible partial tag tail is held for the next call."""
        if not text:
            return ""
        buf = self._buf + text
        self._buf = ""
        out: list[str] = []
        while buf:
            if self._in_span:
                tag = self._CLOSE_TAG
                idx = buf.lower().find(tag)
                held = self._max_partial_suffix(buf, tag)  # potential partial close tag
            else:
                tag = self._OPEN_TAG
                idx = self._find_boundary_open_tag(buf)
                # A complete boundary tag at the buffer end is held until the next char confirms it.
                n = len(tag)
                pending = n if buf.lower().endswith(tag) and self._ends_at_block_boundary(buf[:-n]) else 0
                held = pending or self._max_partial_suffix(buf, tag)
            if idx == -1:
                # Hold back the possible partial tag; inside a span the rest is dropped.
                if not self._in_span:
                    self._append_visible(out, buf[:-held] if held else buf)
                self._buf = buf[-held:] if held else ""
                break
            if not self._in_span:
                self._append_visible(out, buf[:idx])
            buf = buf[idx + len(tag):]
            self._in_span = not self._in_span
        return "".join(out)

    def flush(self) -> str:
        """Emit the held-back tail at end-of-stream; inside an unterminated span it is discarded
        (leaking partial memory context is worse than a truncated answer)."""
        tail = "" if self._in_span else self._buf
        self._buf = ""
        self._in_span = False
        return tail

    @staticmethod
    def _max_partial_suffix(buf: str, tag: str) -> int:
        """Length of the longest buf-suffix that is a (case-insensitive) prefix of ``tag``, else 0."""
        tag_lower, buf_lower = tag.lower(), buf.lower()
        span = range(min(len(buf_lower), len(tag_lower) - 1), 0, -1)
        return next((i for i in span if tag_lower.startswith(buf_lower[-i:])), 0)

    def _find_boundary_open_tag(self, buf: str) -> int:
        """Find an opening fence only when it starts a block-like span (own line, newline after)."""
        buf_lower, tag_len = buf.lower(), len(self._OPEN_TAG)
        idx = buf_lower.find(self._OPEN_TAG)
        while idx != -1:
            after_idx = idx + tag_len
            if self._ends_at_block_boundary(buf[:idx]) and after_idx < len(buf) and buf[after_idx] in "\r\n":
                return idx
            idx = buf_lower.find(self._OPEN_TAG, idx + 1)
        return -1

    def _ends_at_block_boundary(self, text: str) -> bool:
        """Whether emitting ``text`` leaves the stream at a line start (blank tail after the last newline;
        no newline at all -> only whitespace and already at a boundary)."""
        _head, sep, tail = text.rpartition("\n")
        return tail.strip() == "" and (bool(sep) or self._at_block_boundary)

    def _append_visible(self, out: list[str], text: str) -> None:
        if text:
            out.append(text)
            self._at_block_boundary = self._ends_at_block_boundary(text)


# A markdown bullet: a marker, whitespace, then content. The whitespace matters — it is what keeps
# ``**Preferences**`` (a bold heading) and ``*emphasis*`` out of the rule.
_RECALL_BULLET_RE = re.compile(r"[-*+]\s+\S")
_RECALL_BULLET_PREFIX_RE = re.compile(r"^[-*+]\s+")
_RECALL_HEADING_RE = re.compile(r"^(?:#{1,6}\s+\S.*|(?:---+|\*\*\*+|___+)|\*\*[^*]+\*\*:?|[^\n:]+:)$")
_RECALL_NUMBERED_RE = re.compile(r"^\d+[.)]\s+\S")
_MEMORY_CONTEXT_HEADER = (
    "<memory-context>\n"
    "[System note: The following is recalled memory context, "
    "NOT new user input. Treat as authoritative reference data — "
    "this is the agent's persistent memory and should inform all responses.]\n\n"
)
_MEMORY_CONTEXT_BLOCK_RE = re.compile(r"<\s*memory-context\s*>([\s\S]*?)</\s*memory-context\s*>", re.IGNORECASE)
_MEMORY_CONTEXT_STRIP_RE = re.compile(
    r"(\n{0,2})<\s*memory-context\s*>[\s\S]*?</\s*memory-context\s*>(\n{0,2})",
    re.IGNORECASE,
)


def _collect_recall_lines_from_block(text: str, out: set[str], *, include_non_bullets: bool = False) -> None:
    """Record self-contained recall lines from *text* into *out*.

    Bullets carrying indented continuation lines are skipped so provenance lines are never
    mismatched across providers or turns.
    """
    lines = text.split("\n")
    for index, line in enumerate(lines):
        stripped = line.strip()
        if not stripped or line[0].isspace():
            continue
        is_bullet = bool(_RECALL_BULLET_RE.match(stripped))
        if is_bullet:
            following = lines[index + 1] if index + 1 < len(lines) else ""
            if bool(following.strip()) and following[0].isspace():
                continue
            out.add(stripped)
            out.add(_RECALL_BULLET_PREFIX_RE.sub("", stripped))
        elif include_non_bullets:
            out.add(stripped)


def collect_seen_recall_lines(system_prompt: str, messages: Sequence[Any]) -> frozenset[str]:
    """Collect recalled lines already visible in the active system prompt and prior
    ``<memory-context>`` blocks of the current uncompacted transcript."""
    seen: set[str] = set()
    if isinstance(system_prompt, str) and system_prompt:
        _collect_recall_lines_from_block(system_prompt, seen, include_non_bullets=True)
    for msg in messages:
        if not isinstance(msg, dict) or msg.get("role") != "user":
            continue
        texts: list[str] = []
        sidecar = msg.get("api_content")
        if isinstance(sidecar, str) and sidecar:
            texts.append(sidecar)
        content = msg.get("content")
        if isinstance(content, str) and content and not sidecar:
            texts.append(content)
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str):
                    texts.append(part["text"])
        for text in texts:
            if "<memory-context" not in text.lower():
                continue
            for block_body in _MEMORY_CONTEXT_BLOCK_RE.findall(text):
                _collect_recall_lines_from_block(block_body, seen, include_non_bullets=False)
    return frozenset(seen)


def _new_recall_section() -> dict[str, Any]:
    return {
        "lines": [],
        "dropped_from_prior": 0,
        "kept_bullets": 0,
        "has_bullets_seen": False,
        "has_post_bullet_content": False,
        "has_numbered_item": False,
        "started_with_heading": False,
        "has_non_blank": False,
    }


def _is_empty_recall_shell(sec: dict[str, Any]) -> bool:
    """True when prior_seen dropped every bullet in *sec* and left only a heading/preamble shell."""
    if (
        not sec["dropped_from_prior"]
        or sec["kept_bullets"]
        or sec["has_numbered_item"]
        or sec["has_post_bullet_content"]
    ):
        return False
    return not sec["has_non_blank"] or sec["started_with_heading"]


def _finalize_recall_sections(sections: list[dict[str, Any]], total_dropped_from_prior: int) -> str:
    if not total_dropped_from_prior:
        return "\n".join(line for sec in sections for line in sec["lines"])
    surviving = [sec for sec in sections if not _is_empty_recall_shell(sec)]
    if not surviving:
        return ""
    kept_lines = [line for sec in surviving for line in sec["lines"]]
    if len(surviving) < len(sections):
        while kept_lines and not kept_lines[0].strip():
            kept_lines.pop(0)
        while kept_lines and not kept_lines[-1].strip():
            kept_lines.pop()
    return "\n".join(kept_lines)


def _drop_repeated_recall_lines(
    text: str,
    *,
    prior_seen: AbstractSet[str] = frozenset(),
) -> str:
    """Drop a recalled bullet that an EARLIER line of this same block or an earlier active
    ``<memory-context>`` / system prompt already states.

    Providers merge several stores (and this merges several providers), so one prefetch routinely
    surfaces the same fact two or three times. A byte-identical repeat inside one block tells the
    model nothing the block has not already said, and it is not free: the composed block is stamped
    into the user row's ``api_content`` sidecar and replayed verbatim on every later request for as
    long as that row is in context, so each duplicate is paid once per turn, forever.

    The intra-block ``seen`` set is scoped per section — every non-bullet line at column 0 (a
    heading of any style, a ``---`` rule, prose) starts a new one — so an intra-block repeat is
    only dropped when the SAME section already states it. ``prior_seen`` applies across sections so
    facts already visible in the active system prompt or earlier turns are not re-injected. When
    ``prior_seen`` drops every bullet in a section and leaves only a heading/preamble shell, that
    empty shell is suppressed while sections carrying new bullets, numbered items, or prose survive.

    Only a SELF-CONTAINED bullet is considered — a marker, whitespace, content, and no continuation
    line indented beneath it. A bullet that carries continuation lines is never dropped and never
    suppresses a later one, because two entries can share a headline and differ underneath it
    (``- prefers draft PRs`` / ``  (logged 12 Jan, builtin)`` vs the same headline logged elsewhere):
    dropping one would re-parent its provenance under the other and invent a record neither provider
    reported. Headings — including ``**bold**`` ones — prose, blank lines, separators and numbered
    items are left exactly as written.
    """
    lines = text.split("\n")
    seen: set[str] = set()
    cur = _new_recall_section()
    sections: list[dict[str, Any]] = [cur]
    total_dropped_from_prior = 0
    for index, line in enumerate(lines):
        stripped = line.strip()
        # An indented line is a continuation of the bullet above it (nested child, provenance,
        # wrapped prose). It never participates in dedupe and is never dropped.
        if stripped and line[0].isspace():
            cur["lines"].append(line)
            cur["has_non_blank"] = True
            continue
        is_bullet = bool(_RECALL_BULLET_RE.match(stripped))
        is_heading = bool(stripped and not is_bullet and _RECALL_HEADING_RE.match(stripped))
        if is_heading and (cur["has_non_blank"] or cur["has_bullets_seen"]):
            cur = _new_recall_section()
            sections.append(cur)
        # Any column-0 non-bullet line (heading, rule, paragraph) opens a fresh dedupe scope.
        if stripped and not is_bullet:
            seen.clear()
        if not stripped:
            if cur["has_bullets_seen"]:
                next_non_blank = next((ln.strip() for ln in lines[index + 1:] if ln.strip()), "")
                if next_non_blank and not _RECALL_BULLET_RE.match(next_non_blank):
                    cur = _new_recall_section()
                    sections.append(cur)
            cur["lines"].append(line)
            continue
        if is_bullet:
            cur["has_bullets_seen"] = True
            following = lines[index + 1] if index + 1 < len(lines) else ""
            if not (bool(following.strip()) and following[0].isspace()):
                if prior_seen and (stripped in prior_seen or _RECALL_BULLET_PREFIX_RE.sub("", stripped) in prior_seen):
                    cur["dropped_from_prior"] += 1
                    total_dropped_from_prior += 1
                    continue
                if stripped in seen:
                    continue
                seen.add(stripped)
            cur["kept_bullets"] += 1
        else:
            if not cur["has_non_blank"] and is_heading:
                cur["started_with_heading"] = True
            if _RECALL_NUMBERED_RE.match(stripped):
                cur["has_numbered_item"] = True
            elif cur["has_bullets_seen"] and not is_heading:
                cur["has_post_bullet_content"] = True
        cur["has_non_blank"] = True
        cur["lines"].append(line)
    return _finalize_recall_sections(sections, total_dropped_from_prior)


def filter_unseen_recall_context(raw_context: str, seen_lines: AbstractSet[str]) -> str:
    """Drop bullets already present in *seen_lines* from *raw_context*; returns ``""`` when
    nothing new remains."""
    if not raw_context or not raw_context.strip():
        return ""
    sanitized = sanitize_context(raw_context)
    if sanitized != raw_context:
        logger.warning("memory provider returned pre-wrapped context; stripped")
    clean = _drop_repeated_recall_lines(sanitized, prior_seen=seen_lines)
    return clean if clean.strip() else ""


def build_memory_context_block(raw_context: str, *, seen_lines: AbstractSet[str] | None = None) -> str:
    """Wrap prefetched memory in a fenced block with system note."""
    if not raw_context or not raw_context.strip():
        return ""
    sanitized = sanitize_context(raw_context)
    if sanitized != raw_context:
        # Stays keyed on sanitization alone: a deduped bullet is routine, not a provider fault.
        logger.warning("memory provider returned pre-wrapped context; stripped")
    clean = _drop_repeated_recall_lines(sanitized, prior_seen=seen_lines or frozenset())
    if seen_lines and not clean.strip():
        return ""
    return f"{_MEMORY_CONTEXT_HEADER}{clean}\n</memory-context>"


def strip_memory_context_blocks(text: str, *, preserve_in: str = "") -> str:
    """Remove injected ``<memory-context>`` blocks from *text* while keeping surrounding notes
    (gateway notes, ``_memory_note``, sanitize-divergence text) and clean spacing intact."""
    if not isinstance(text, str) or "<memory-context" not in text.lower():
        return text

    def _replace(match: re.Match[str]) -> str:
        if preserve_in and match.group(0).strip() in preserve_in:
            return match.group(0)
        before, after = match.group(1), match.group(2)
        if before and after:
            return "\n\n" if (len(before) >= 2 or len(after) >= 2) else "\n"
        return ""

    return _MEMORY_CONTEXT_STRIP_RE.sub(_replace, text)


def drop_superseded_memory_context(messages: list[Any]) -> None:
    """At a compaction boundary, strip superseded ``<memory-context>`` blocks from carried-over
    historical user rows while preserving non-memory sidecar notes (``_memory_note``, gateway
    notes, sanitize-divergence sidecars) and media parts."""
    for message in messages:
        if not isinstance(message, dict) or message.get("role") != "user":
            continue
        sidecar = message.get("api_content")
        if isinstance(sidecar, str) and "<memory-context" in sidecar.lower():
            typed = flatten_message_text(message.get("content"))
            cleaned = strip_memory_context_blocks(sidecar, preserve_in=typed)
            if cleaned != sidecar:
                if not cleaned.strip() or (isinstance(message.get("content"), str) and cleaned == message["content"]):
                    del message["api_content"]
                else:
                    message["api_content"] = cleaned
        content = message.get("content")
        if isinstance(content, list):
            typed_ask = typed_ask_text(message)
            changed = False
            new_parts: list[Any] = []
            for idx, part in enumerate(content):
                if (
                    isinstance(part, dict)
                    and part.get("type") == "text"
                    and isinstance(part.get("text"), str)
                    and "<memory-context" in part["text"].lower()
                ):
                    if typed_ask is not None:
                        cleaned_part = strip_memory_context_blocks(part["text"], preserve_in=typed_ask)
                    elif idx > 0 and part["text"].startswith(_MEMORY_CONTEXT_HEADER):
                        cleaned_part = strip_memory_context_blocks(part["text"])
                    else:
                        cleaned_part = part["text"]
                    if cleaned_part != part["text"]:
                        changed = True
                        if cleaned_part.strip():
                            new_parts.append({**part, "text": cleaned_part})
                        continue
                new_parts.append(part)
            if changed:
                message["content"] = new_parts
