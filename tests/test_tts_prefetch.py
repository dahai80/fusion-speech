from __future__ import annotations

import asyncio
import time
from io import BytesIO

import numpy as np
import pytest

from fusion_speech.engines import TTSEngine
from fusion_speech.tts_prefetch import SpeakPrefetcher

pytestmark = pytest.mark.timeout(30)


def _wav_payload(seconds: float = 0.1) -> bytes:
    buf = BytesIO()
    with wave_open(buf) as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(np.zeros(int(16000 * seconds), dtype=np.int16).tobytes())
    return buf.getvalue()


def wave_open(buf):
    import wave

    return wave.open(buf, "wb")


def _chunk_factory(chunks, delay: float = 0.0, fail: Exception | None = None):
    async def _gen():
        for c in chunks:
            if delay:
                await asyncio.sleep(delay)
            if fail is not None:
                raise fail
            yield c

    return _gen


class TestSpeakPrefetcher:
    async def test_collects_all_chunks(self):
        chunks = [b"abc", b"def", b"ghi"]
        pf = SpeakPrefetcher(_chunk_factory(chunks))
        assert not pf.ready
        assert pf.start()
        assert await pf.wait(timeout=2.0)
        assert pf.ready
        assert pf.chunks() == chunks

    async def test_double_start_is_noop(self):
        pf = SpeakPrefetcher(_chunk_factory([b"x"]))
        assert pf.start()
        assert not pf.start()
        assert await pf.wait(timeout=2.0)
        assert pf.chunks() == [b"x"]

    async def test_overflow_aborts_unready(self):
        pf = SpeakPrefetcher(_chunk_factory([b"12345678", b"90"]), max_bytes=8)
        pf.start()
        assert await pf.wait(timeout=2.0)
        assert not pf.ready
        assert pf.chunks() == []

    async def test_synthesis_error_is_swallowed_unready(self):
        pf = SpeakPrefetcher(_chunk_factory([b"x"], fail=RuntimeError("boom")))
        pf.start()
        assert await pf.wait(timeout=2.0)
        assert not pf.ready
        assert pf.chunks() == []

    async def test_wait_timeout_when_slow(self):
        pf = SpeakPrefetcher(_chunk_factory([b"x"], delay=5.0))
        pf.start()
        t0 = time.monotonic()
        assert not await pf.wait(timeout=0.05)
        assert time.monotonic() - t0 < 1.0
        pf.cancel()

    async def test_cancel_stops_task(self):
        pf = SpeakPrefetcher(_chunk_factory([b"x"], delay=5.0))
        pf.start()
        pf.cancel()
        await asyncio.sleep(0.05)
        assert pf.chunks() == []
        assert not pf.ready


# --- integration: prefetch fires during playback of the previous sentence ---

_SYNTH_LOG: list[tuple[str, float]] = []


class _LoggingTTSEngine(TTSEngine):
    name = "log_stub"

    def __init__(self, config, **kwargs):
        self.config = config

    def synthesize(self, text, *, voice="", model="", ref_audio="", ref_text=""):
        _SYNTH_LOG.append((text, time.monotonic()))
        return self._gen()

    async def _gen(self):
        buf = BytesIO()
        import wave as _wave

        with _wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(16000)
            w.writeframes(np.zeros(4800, dtype=np.int16).tobytes())  # 0.3s
        payload = buf.getvalue()
        for i in range(0, len(payload), 600):
            await asyncio.sleep(0.01)
            yield payload[i : i + 600]

    async def cancel(self):
        pass


from fusion_speech.engines import register_tts_engine  # noqa: E402

register_tts_engine("log_stub", _LoggingTTSEngine)


def _recv_until(ws, predicate, timeout: float = 8.0, collect: list | None = None):
    import json as _json

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        frame = ws.receive()
        if "text" in frame and frame["text"] is not None:
            payload = _json.loads(frame["text"])
            if collect is not None:
                collect.append(payload)
            if predicate(payload):
                return payload
    raise TimeoutError("expected event not received")


@pytest.fixture()
def prefetch_daemon(monkeypatch):
    from fusion_speech.server import SpeechDaemon

    _SYNTH_LOG.clear()
    return SpeechDaemon()


def test_prefetch_synthesizes_next_during_playback(prefetch_daemon):
    from fastapi.testclient import TestClient

    first, second = "first prefetch sentence", "second prefetch sentence"
    client = TestClient(prefetch_daemon.build_app())
    with client.websocket_connect("/stream/audio") as ws:
        ws.send_json({"type": "start", "mode": "full_duplex", "tts_engine": "log_stub"})
        ws.receive_json()
        ws.send_json({"type": "speak", "text": first})
        ws.send_json({"type": "speak", "text": second})
        collect: list = []
        _recv_until(
            ws,
            lambda p: p.get("event") == "speech.tts" and p.get("state") == "done" and p.get("chars") == len(first),
            collect=collect,
        )
        t_done_first = time.monotonic()
        _recv_until(ws, lambda p: p.get("event") == "speech.session" and p.get("state") == "listening", collect=collect)
        starts = {text: ts for text, ts in _SYNTH_LOG}
        assert first in starts and second in starts, _SYNTH_LOG
        assert starts[second] < t_done_first, (
            f"second synth started at {starts[second]:.3f} after first done at {t_done_first:.3f} — prefetch did not fire"
        )
        errors = [p for p in collect if p.get("event") == "speech.session.error"]
        assert not errors, errors


async def test_clear_speak_queue_cancels_prefetch(prefetch_daemon):
    from fusion_speech.tts_prefetch import SpeakPrefetcher
    from fusion_speech.ws_ingress import WsIngressSession

    class _FakeWs:
        async def send_json(self, payload):
            pass

    session = WsIngressSession(prefetch_daemon, _FakeWs())
    item = {"text": "stale"}
    pf = SpeakPrefetcher(_chunk_factory([b"x"], delay=5.0))
    pf.start()
    session._prefetch = pf
    session._prefetch_item = item
    session._clear_speak_queue(reason="barge-in")
    assert session._prefetch is None
    assert session._prefetch_item is None
    assert pf.chunks() == []
