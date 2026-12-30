from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import AsyncIterator, Awaitable, Callable

import numpy as np

from fusion_speech.latency import LatencyRecorder
from fusion_speech.mlx_bridge import _parse_wav_sample_rate, synthesize_stream

# Barge-in budget: max in-flight blocking output write, in seconds. Fetch
# slices queued audio to this granularity so cancel waits at most one slice.
_WRITE_SLICE_S = 0.04

logger = logging.getLogger(__name__)

_WAV_HEADER_LEN = 44


class TtsPlaybackError(RuntimeError):
    pass


class StreamingPlayer:
    def __init__(
        self,
        config,
        *,
        synthesize: Callable[..., AsyncIterator[bytes]] | None = None,
        notifier: Callable[[dict], Awaitable[None]] | None = None,
        stream_factory: Callable[..., object] | None = None,
    ):
        self.config = config
        self._synthesize = synthesize or synthesize_stream
        self._notifier = notifier
        self._stream_factory = stream_factory
        # Playback clock: first audio frame written -> write loop ends
        # (full-duplex Phase 0). JSONL opt-in via config.latency_log_dir.
        self._latency = LatencyRecorder(log_dir=getattr(config, "latency_log_dir", "") or None)
        self._out_stream = None
        self._queue: asyncio.Queue | None = None
        self._fetch_task: asyncio.Task | None = None
        self._write_task: asyncio.Task | None = None
        self._active = False
        self._speaking = False
        self._cancelled = False
        self._sample_rate = 0
        # Issue #16 gaps 2+3: caller-supplied epoch passthrough + played-offset
        # accounting (frames written -> played_ms -> estimated char offset).
        self.epoch_id: int | None = None
        self._text_len = 0
        self._played_frames = 0
        self._playback_done = False

    @property
    def active(self) -> bool:
        return self._active

    @property
    def speaking(self) -> bool:
        return self._speaking

    async def speak(self, text: str, voice: str = "", model: str = "", epoch_id: int | None = None) -> dict:
        if self._active:
            logger.warning("speak already in flight")
            return {"played": False, "error": "already speaking"}
        self._active = True
        self._cancelled = False
        self._sample_rate = 0
        self.epoch_id = epoch_id
        self._text_len = len(text)
        self._played_frames = 0
        self._playback_done = False
        # clamp buffer_s to a sane upper bound; lower-bound the cap at 1 so a
        # zero/tiny buffer cannot degenerate into a 0-slot queue (audit P1),
        # but do not force a 0.1s floor — a legitimately small buffer (e.g.
        # 0.05s for low-latency playback) must keep its configured cap.
        buffer_s = min(10.0, max(0.0, float(self.config.tts_playback_buffer_s)))
        cap = max(1, int(buffer_s * self.config.sample_rate))
        self._queue = asyncio.Queue(maxsize=cap)
        await self._notify({"event": "speech.tts", "state": "starting", "chars": len(text), **self._epoch()})
        self._fetch_task = asyncio.create_task(self._fetch_loop(text, voice, model))
        self._write_task = asyncio.create_task(self._write_loop())
        try:
            # return_exceptions: cancel() kills the fetch task, which surfaces
            # as CancelledError here — that is the prompt-cancel path, not an
            # error. Only a real exception (transport/decode/write) is raised
            # to the error branch.
            results = await asyncio.gather(self._fetch_task, self._write_task, return_exceptions=True)
        finally:
            self._close_stream()
            self._active = False
        err = next((r for r in results
                    if isinstance(r, BaseException) and not isinstance(r, asyncio.CancelledError)), None)
        if err is not None:
            logger.warning("speak failed: %s", err)
            self._cancelled = True
            for task in (self._fetch_task, self._write_task):
                if task is not None and not task.done():
                    task.cancel()
            await self._notify({"event": "speech.tts", "state": "error", "error": str(err)})
            return {"played": False, "error": str(err)}
        if self._cancelled:
            await self._notify({"event": "speech.tts", "state": "cancelled", **self._epoch()})
            result = {"played": False, "cancelled": True, **self.played_offset()}
            return {**result, **self._epoch()}
        await self._notify({"event": "speech.tts", "state": "done", "chars": len(text), **self._epoch()})
        self._playback_done = True
        return {"played": True, "chars": len(text), "sample_rate": self._sample_rate, **self._epoch()}

    async def _fetch_loop(self, text: str, voice: str, model: str) -> None:
        header_seen = False
        leftover = b""
        try:
            async for chunk in self._synthesize(self.config, text, voice=voice, model=model, stream=True):
                if self._cancelled:
                    break
                if not chunk:
                    continue
                if not header_seen:
                    if len(chunk) < _WAV_HEADER_LEN:
                        logger.warning("tts first chunk < header (%d)", len(chunk))
                        raise TtsPlaybackError("first chunk shorter than WAV header")
                    self._sample_rate = _parse_wav_sample_rate(chunk[:_WAV_HEADER_LEN])
                    logger.info("tts stream rate=%d", self._sample_rate)
                    header_seen = True
                    data = chunk[_WAV_HEADER_LEN:]
                else:
                    data = chunk
                if leftover:
                    data = leftover + data
                    leftover = b""
                if len(data) % 2 != 0:
                    leftover = data[-1:]
                    data = data[:-1]
                if not data:
                    continue
                pcm = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
                if self._sample_rate and self._sample_rate != self.config.sample_rate:
                    pcm = _resample(pcm, self._sample_rate, self.config.sample_rate)
                # Slice to <=40ms sub-frames: a whole streaming_interval handed
                # to the blocking output write in one call would stall cancel
                # for the frame duration (and block the event loop with it).
                slice_n = max(1, int(self.config.sample_rate * _WRITE_SLICE_S))
                for i in range(0, pcm.size, slice_n):
                    await self._queue.put(pcm[i:i + slice_n])
            self._queue.put_nowait(None)
        except Exception:
            with contextlib.suppress(asyncio.QueueFull):
                self._queue.put_nowait(None)
            raise

    async def _write_loop(self) -> None:
        assert self._queue is not None
        started = False
        t0: float | None = None
        try:
            while True:
                frame = await self._queue.get()
                if frame is None:
                    break
                if self._cancelled:
                    continue
                if not started:
                    self._start_output()
                    started = True
                    t0 = time.monotonic()
                    self._speaking = True
                    await self._notify({"event": "speech.tts", "state": "speaking", **self._epoch()})
                if self._out_stream is not None:
                    # Blocking sounddevice write must not stall the event loop
                    # (WS keepalive, cancel handling) — run it off-loop. Frames
                    # are pre-sliced to <=40ms so a cancel waits at most one
                    # slice for the in-flight write.
                    await asyncio.get_running_loop().run_in_executor(
                        None, self._write_frame, frame)
                    # Issue #16 gap 3: count frames actually handed to the
                    # output stream so a cancel can report played playback time.
                    self._played_frames += frame.size
        finally:
            if t0 is not None:
                self._latency.record("playback", time.monotonic() - t0)
            self._speaking = False

    def _start_output(self) -> None:
        device = self.config.tts_output_device or None
        factory = self._stream_factory or self._default_stream_factory
        try:
            stream = factory(
                samplerate=self.config.sample_rate,
                channels=1,
                dtype="float32",
                device=device,
            )
            stream.start()
            self._out_stream = stream
            logger.info("tts output started rate=%d device=%s", self.config.sample_rate, device)
        except Exception as e:
            logger.error("tts output open failed: %s", e)
            self._out_stream = None
            raise TtsPlaybackError(f"cannot open output stream: {e}") from e

    def _default_stream_factory(self, *, samplerate, channels, dtype, device):
        import sounddevice as sd

        return sd.OutputStream(samplerate=samplerate, channels=channels, dtype=dtype, device=device)

    def _write_frame(self, frame: np.ndarray) -> None:
        stream = self._out_stream
        if stream is None:
            return
        try:
            stream.write(np.ascontiguousarray(frame, dtype=np.float32))
        except Exception as e:
            logger.exception("tts write failed")
            raise TtsPlaybackError(f"write failed: {e}") from e

    def _close_stream(self) -> None:
        stream = self._out_stream
        if stream is None:
            return
        self._out_stream = None
        with contextlib.suppress(Exception):
            stream.stop()
        with contextlib.suppress(Exception):
            stream.close()
        logger.info("tts output closed")

    async def cancel(self, epoch_id: int | None = None) -> dict:
        # Issue #16 gap 2: epoch-scoped cancel. A late cancel carrying an older
        # epoch must not kill audio of a newer epoch. No epoch = unconditional.
        if not self._active:
            return {"stopped": False}
        if epoch_id is not None and self.epoch_id is not None and epoch_id != self.epoch_id:
            logger.info("tts cancel ignored: epoch %s != active %s", epoch_id, self.epoch_id)
            return {"stopped": False, "epoch_mismatch": True, "active_epoch_id": self.epoch_id}
        self._cancelled = True
        if self._queue is not None:
            with contextlib.suppress(asyncio.QueueFull):
                self._queue.put_nowait(None)
        # Barge-in budget: the fetch task must die NOW, not when the next TTS
        # HTTP chunk lands (~1s later on Kokoro). The sentinel above unblocks
        # the writer; this unblocks gather.
        if self._fetch_task is not None and not self._fetch_task.done():
            self._fetch_task.cancel()
        logger.info("tts cancel requested")
        return {"stopped": True, **self.played_offset(), **self._epoch()}

    def played_offset(self) -> dict:
        # Issue #16 gap 3: played_ms is exact (frames written to the output
        # stream); played_char_offset is an estimate at the configured nominal
        # speaking rate — the bridge cannot map PCM frames back to source chars.
        if self._playback_done:
            return {"played_ms": 0, "played_char_offset": self._text_len}
        rate = self._sample_rate or self.config.sample_rate
        played_ms = round(self._played_frames * 1000.0 / rate) if rate else 0
        offset = round(played_ms / 1000.0 * self.config.tts_chars_per_sec)
        return {"played_ms": played_ms, "played_char_offset": min(self._text_len, offset)}

    def _epoch(self) -> dict:
        return {"epoch_id": self.epoch_id} if self.epoch_id is not None else {}

    async def _notify(self, payload: dict) -> None:
        if self._notifier is None:
            return
        try:
            await self._notifier(payload)
        except Exception:
            logger.exception("tts notifier failed")


def _resample(pcm: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    if src_rate == dst_rate or pcm.size == 0:
        return pcm
    # Prefer scipy's polyphase resampler (anti-aliased, correct). Fall back to
    # linear interp if scipy is unavailable — log loudly once (audit P1: linear
    # interp aliases when downsampling).
    try:
        from scipy.signal import resample_poly
    except Exception as e:
        logger.warning("scipy unavailable, falling back to linear resample: %s", e)
        n_out = int(round(pcm.size * dst_rate / src_rate))
        if n_out <= 0:
            return np.empty(0, dtype=np.float32)
        idx = np.linspace(0, pcm.size - 1, n_out)
        out = np.interp(idx, np.arange(pcm.size), pcm).astype(np.float32)
        logger.debug("resample(linear) %d -> %d (%d samples)", src_rate, dst_rate, out.size)
        return out
    out = resample_poly(pcm, dst_rate, src_rate).astype(np.float32, copy=False)
    logger.debug("resample(poly) %d -> %d (%d samples)", src_rate, dst_rate, out.size)
    return out
