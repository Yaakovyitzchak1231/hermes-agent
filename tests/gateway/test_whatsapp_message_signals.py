"""Inbound WhatsApp reactions and poll votes act on another message, so they are not text to batch.

Regression for #80062: the bridge forwards both as TEXT events. The text debounce joined one with a
message typed next to it, and the merged event kept the reaction's metadata, so a plugin that skips
or consumes reactions took the user's real message with it. Removing a reaction also started a turn.

The events enter through ``_process_inbound`` in the shape ``extractBridgeEvent`` emits.
"""

import asyncio

import pytest

from gateway.config import PlatformConfig
from plugins.platforms.whatsapp.adapter import WhatsAppAdapter
from tests.waiting import async_wait_until

CHAT = "15551234567@s.whatsapp.net"


@pytest.fixture(autouse=True)
def _open_dms(monkeypatch):
    monkeypatch.setenv("WHATSAPP_ALLOW_ALL_USERS", "true")


def _payload(message_id, body, **overrides):
    return {
        "messageId": message_id, "chatId": CHAT, "senderId": CHAT, "senderName": "Tester", "chatName": "Tester",
        "isGroup": False, "body": body, "hasMedia": False, "mediaType": "", "mediaUrls": [], "nativeType": "",
        "nativeMetadata": {}, "hasQuotedMessage": False, "botIds": [], "mentionedIds": [], **overrides,
    }


def _reaction(message_id, emoji, target="BOT-MSG"):
    return _payload(
        message_id, f"[Reaction: {emoji} to {target}]", mediaType="reaction", nativeType="reactionMessage",
        nativeMetadata={"reaction": {"text": emoji, "messageId": target, "remoteJid": CHAT, "participant": ""}})


def _poll_vote(message_id, option):
    return _payload(
        message_id, option, mediaType="poll_update", nativeType="pollUpdateMessage", hasQuotedMessage=True,
        quotedMessageId="POLL", nativeMetadata={"pollUpdate": {"pollId": "POLL", "selectedOptions": [option]}})


def _adapter():
    return WhatsAppAdapter(PlatformConfig(enabled=True, extra={
        "session_name": "test", "dm_policy": "open", "text_batch_delay_seconds": 0.05}))


def _seen(event):
    return event.message_id, event.text, event.metadata.get("whatsapp_native_type")


def _dispatched(*payloads):
    """What reaches ``handle_message`` when the bridge delivers ``payloads`` in one poll."""
    async def run():
        adapter, events = _adapter(), []

        async def record(event):
            events.append(event)

        adapter.handle_message = record
        for payload in payloads:
            await adapter._process_inbound(payload)
        await async_wait_until(lambda: not adapter._pending_text_batches and not adapter._pending_text_batch_tasks,
                               what="text batches flushed")
        return [_seen(event) for event in events]

    return asyncio.run(run())


@pytest.mark.parametrize("signal", [_reaction("S", "👍"), _poll_vote("S", "Yes")], ids=["reaction", "poll vote"])
def test_signal_between_texts_keeps_its_own_event_and_arrival_order(signal):
    assert _dispatched(_payload("A", "first"), signal, _payload("B", "second"), _payload("C", "third")) == [
        ("A", "first", None),
        ("S", signal["body"], signal["nativeType"]),
        ("B", "second\nthird", None),
    ]


def test_removed_reaction_starts_no_turn_and_leaves_the_text_batch_alone():
    assert _dispatched(_payload("A", "first"), _reaction("S", ""), _payload("B", "second")) == [
        ("A", "first\nsecond", None)]


def test_signal_stays_separate_from_text_queued_behind_a_running_turn():
    """``busy_text_mode: queue`` debounces follow-ups too; that window must not join them either."""
    async def run():
        adapter, turns, release = _adapter(), [], asyncio.Event()
        adapter._busy_text_mode = "queue"
        adapter._busy_text_debounce_seconds = 0.05

        async def handler(event):
            turns.append(_seen(event))
            await release.wait()

        adapter.set_message_handler(handler)
        await adapter._process_inbound(_reaction("S1", "👀"))
        await async_wait_until(lambda: turns, what="first turn running")
        await adapter._process_inbound(_payload("A", "do it"))
        await adapter._process_inbound(_reaction("S2", "👍"))
        await async_wait_until(lambda: not adapter._pending_text_batches, what="text reached the busy queue")
        release.set()
        await async_wait_until(lambda: not (adapter._active_sessions or adapter._pending_messages
                                            or adapter._text_debounce_store()), what="queue drained")
        return turns

    assert asyncio.run(run()) == [
        ("S1", "[Reaction: 👀 to BOT-MSG]", "reactionMessage"),
        ("A", "do it", None),
        ("S2", "[Reaction: 👍 to BOT-MSG]", "reactionMessage"),
    ]
