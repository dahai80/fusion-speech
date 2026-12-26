from __future__ import annotations

import asyncio
import struct

import numpy as np
import pytest

from fusion_speech.config import load_config
from fusion_speech.ipc.methods import _validate_epoch_id, handle_speak, handle_stop_tts
from fusion_speech.stt_stream import StreamingListener
from fusion_speech.tts_playback import StreamingPlayer


def _wav_header(sample_rate: int, num_samples: int) -> bytes:
    data = num_samples * 2
    return (
        b"RIFF"
        + struct.pack("<I", 36 + data)
        + b"WAVE"
        + b"fmt "
        + struct.pack("<IHHIIHH", 16, 1, 1, sample_rate, sample_rate * 2, 2, 16)
        + b"data"
        + struct.pack("<I", data)
    )


class _FakeOutStream:
    def __init__(self, **kwargs):
        self.written: list[np.ndarray] = []

    def start(self):
        pass

    def stop(self):
        pass

    def close(self):
        pass

    def write(self, data: np.ndarray):
        self.written.append(np.asarray(data, dtype=np.float32))


def _make_player(synth, *, captured=None, chars_per_sec=14.0):
    cfg = load_config()
    cfg.tts_chars_per_sec = chars_per_sec

    def factory(**kwargs):
        s = _FakeOutStream(**kwargs)
        if captured is not None:
            captured["stream"] = s
        return s

    return StreamingPlayer(cfg, synthesize=synth, stream_factory=factory)


def _synth_chunks(rate=16000, chunks=3, samples_per_chunk=1600):
    header = _wav_header(rate, chunks * samples_per_chunk)
    first = header + (np.zeros(samples_per_chunk, dtype=np.int16)).tobytes()
    rest = [(np.full(samples_per_chunk, 1000, dtype=np.int16)).tobytes() for _ in range(chunks - 1)]
    return [first, *rest]


@pytest.mark.asyncio
async def test_speak_echoes_epoch_in_events_and_result():
    events = []

    async def notify(payload):
        events.append(payload)

    async def synth(cfg, text, **kwargs):
        for c in _synth_chunks():
            yield c

    player = _make_player(synth)
    player._notifier = notify
    result = await player.speak("hello world", epoch_id=7)
    assert result["epoch_id"] == 7
    states = [e.get("state") for e in events]
    assert "starting" in states and "speaking" in states and "done" in states
    for e in events:
        assert e["epoch_id"] == 7


@pytest.mark.asyncio
async def test_no_epoch_omits_key():
    events = []

    async def notify(payload):
        events.append(payload)

    async def synth(cfg, text, **kwargs):
        for c in _synth_chunks():
            yield c

    player = _make_player(synth)
    player._notifier = notify
    result = await player.speak("hi")
    assert "epoch_id" not in result
    assert all("epoch_id" not in e for e in events)


@pytest.mark.asyncio
async def test_cancel_epoch_mismatch_is_noop():
    started = asyncio.Event()

    async def synth(cfg, text, **kwargs):
        yield _wav_header(16000, 160000) + np.zeros(1600, dtype=np.int16).tobytes()
        started.set()
        for _ in range(200):
            await asyncio.sleep(0.01)
            yield np.full(1600, 500, dtype=np.int16).tobytes()

    player = _make_player(synth)
    task = asyncio.create_task(player.speak("hello world", epoch_id=5))
    await started.wait()
    await asyncio.sleep(0.05)
    result = await player.cancel(epoch_id=99)
    assert result["stopped"] is False
    assert result["epoch_mismatch"] is True
    assert result["active_epoch_id"] == 5
    result2 = await player.cancel(epoch_id=5)
    assert result2["stopped"] is True
    assert "played_ms" in result2 and "played_char_offset" in result2
    assert "epoch_id" in result2 and result2["epoch_id"] == 5
    await task


@pytest.mark.asyncio
async def test_played_offset_done_reports_full_text():
    async def synth(cfg, text, **kwargs):
        for c in _synth_chunks():
            yield c

    player = _make_player(synth)
    await player.speak("abcdefgh", epoch_id=1)
    off = player.played_offset()
    assert off["played_char_offset"] == 8
    assert off["played_ms"] == 0


def test_validate_epoch_id():
    assert _validate_epoch_id({}) is None
    assert _validate_epoch_id({"epoch_id": ""}) is None
    assert _validate_epoch_id({"epoch_id": 0}) == 0
    assert _validate_epoch_id({"epoch_id": 2**64 - 1}) == 2**64 - 1
    with pytest.raises(ValueError):
        _validate_epoch_id({"epoch_id": -1})
    with pytest.raises(ValueError):
        _validate_epoch_id({"epoch_id": 2**64})
    with pytest.raises(ValueError):
        _validate_epoch_id({"epoch_id": "5"})
    with pytest.raises(ValueError):
        _validate_epoch_id({"epoch_id": True})


@pytest.mark.asyncio
async def test_handle_speak_passes_epoch(daemon_stub=None):
    captured = {}

    class _Daemon:
        config = load_config()
        audio_lane = {"tts_models": ["kokoro"]}

        async def speak(self, text, voice="", model="", *, epoch_id=None, **kwargs):
            captured["epoch_id"] = epoch_id
            return {"played": True}

    _ = daemon_stub
    await handle_speak({"text": "hi", "epoch_id": 42}, _Daemon())
    assert captured["epoch_id"] == 42


@pytest.mark.asyncio
async def test_handle_stop_tts_passes_epoch():
    captured = {}

    class _Daemon:
        async def stop_tts(self, epoch_id=None):
            captured["epoch_id"] = epoch_id
            return {"stopped": True}

    await handle_stop_tts({"epoch_id": 9}, _Daemon())
    assert captured["epoch_id"] == 9


@pytest.mark.asyncio
async def test_interim_partials_emitted():
    cfg = load_config()
    cfg.asr_interim_ms = 20
    events = []

    async def notify(payload):
        events.append(payload)

    calls = []

    async def transcribe(config, wav_bytes, **kwargs):
        calls.append(wav_bytes)
        return {"text": f"partial {len(calls)}"}

    listener = StreamingListener(cfg, transcribe=transcribe, notifier=notify)
    listener._loop = asyncio.get_running_loop()
    listener._active = True
    listener._capture_start = 0
    listener._capture = [np.zeros(3200, dtype=np.float32)]
    listener._segment_seq = 0
    listener._segment_open = True
    task = asyncio.create_task(listener._interim_loop())
    await asyncio.sleep(0.12)
    listener._segment_open = False
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    partials = [e for e in events if e["event"] == "speech.asr_partial"]
    assert len(partials) >= 2
    assert partials[0]["part_seq"] == 1
    assert partials[0]["text"].startswith("partial")
    assert partials[0]["seq"] == 1
    assert partials[0]["stability"] >= 0.0
    assert "ts_ms" in partials[0]


@pytest.mark.asyncio
async def test_asr_final_echoes_epoch():
    cfg = load_config()
    events = []

    async def notify(payload):
        events.append(payload)

    async def transcribe(config, wav_bytes, **kwargs):
        return {"text": "hi there", "language": "en"}

    listener = StreamingListener(cfg, transcribe=transcribe, notifier=notify)
    listener._epoch_id = 3
    seg = type("S", (), {"samples": cfg.sample_rate // 2, "start_sample": 0, "end_sample": 0})()
    listener._capture = [np.zeros(cfg.sample_rate // 2, dtype=np.float32)]
    listener._capture_start = 0
    await listener._transcribe_segment(seg, 1)
    final = [e for e in events if e.get("state") == "final" and e.get("text") == "hi there"]
    assert final and final[0]["epoch_id"] == 3
