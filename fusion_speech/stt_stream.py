from __future__ import annotations

import asyncio
import contextlib
import logging
import time
import wave
from collections.abc import Awaitable, Callable
from io import BytesIO

import numpy as np

from fusion_speech.audio_source import AudioSource
from fusion_speech.latency import LatencyRecorder
from fusion_speech.metrics import metrics
from fusion_speech.ring_buffer import RingBuffer
from fusion_speech.vad import SileroVadEngine, VadSegment

logger = logging.getLogger(__name__)

_RING_CAPACITY = 16000 * 5  # 5s @ 16k, drop-oldest on overrun


class SttStreamError(RuntimeError):
    pass


class StreamingListener:
    # One active mic-listening session. Producer = AudioSource (PortAudio
    # callback) writing PCM into the ring; consumer = the drain task, which
    # feeds VAD windows. VAD emits segment-open / segment-close; the listener
    # captures the PCM between start_sample and end_sample (clamped to what the
    # ring still holds), encodes a 16k mono WAV, posts it to mlx_bridge for
    # transcription, and emits a final speech.asr notification through
    # `notifier`. A short listening-start partial is emitted on onset. All
    # inference is async + off-thread; capture never blocks.
    def __init__(
        self,
        config,
        *,
        transcribe: Callable[..., Awaitable[dict]],
        notifier: Callable[[dict], Awaitable[None]] | None = None,
        audio_source: AudioSource | None = None,
        vad: SileroVadEngine | None = None,
    ):
        self.config = config
        self._transcribe = transcribe
        self._notifier = notifier
        self._own_source = audio_source is None
        if audio_source is not None:
            # reuse the source's ring so the producer and this consumer share
            # one buffer; the drain task reads from the same ring the callback
            # writes to.
            self.ring = audio_source.ring
        else:
            self.ring = RingBuffer(_RING_CAPACITY)
        self.source = audio_source or AudioSource(
            self.ring,
            sample_rate=config.sample_rate,
            channels=config.channels,
        )
        self._own_vad = vad is None
        self.vad = vad or SileroVadEngine(
            sample_rate=config.sample_rate,
            threshold=config.vad_speech_threshold,
            on_open=self._on_open,
            on_close=self._on_close,
        )
        self._drain_task: asyncio.Task | None = None
        self._active = False
        self._capture: list[np.ndarray] = []
        self._capture_start: int | None = None
        self._segment_seq = 0
        self._loop: asyncio.AbstractEventLoop | None = None
        self._transcribe_tasks: set[asyncio.Task] = set()
        # R4: bound in-flight segment transcribes at CREATION, not just
        # execution. The old Semaphore(2) gated _transcribe_segment's body but
        # _on_close created a task per close unbounded -> long speech + slow
        # mlx piled tasks. A single inflight counter (mutated only on the loop
        # thread) caps creation at _max_inflight; overflow drops the segment
        # with a warning (backpressure).
        self._inflight = 0
        self._max_inflight = 4
        # Issue #16 gap 2: opaque caller-supplied epoch echoed on ASR events.
        self._epoch_id: int | None = None
        # Issue #16 gap 1: interim partial state (one tick task per segment).
        self._interim_task: asyncio.Task | None = None
        self._segment_open = False
        self._interim_seq = 0
        self._last_partial = ""
        # FD-2: adaptive endpointing — retune the VAD close threshold per ASR
        # partial tail (sentence-final -> short silence, mid-thought -> hold).
        self._endpointer = None
        if getattr(config, "asr_adaptive_endpointing", False):
            from fusion_speech.endpointing import AdaptiveEndpointer

            base = int(getattr(config, "min_silence_ms", 600))
            self._endpointer = AdaptiveEndpointer(
                base_ms=base,
                min_ms=int(getattr(config, "endpointing_min_ms", 250)),
                max_ms=int(getattr(config, "endpointing_max_ms", 900)),
            )
            logger.info(
                "adaptive endpointing on: base=%d min=%d max=%d",
                base,
                self._endpointer.min_ms,
                self._endpointer.max_ms,
            )
        # Phase 2 fast tier: deterministic early-action gate on interim
        # partials (speech.early_action). Off by default; needs
        # asr_interim_ms > 0 upstream to have partials to judge.
        self._early_gate = None
        if getattr(config, "early_action_enabled", False):
            from fusion_speech.early_action import EarlyActionGate

            self._early_gate = EarlyActionGate(
                min_chars=int(getattr(config, "early_action_min_chars", 8)),
                min_stability=float(getattr(config, "early_action_min_stability", 0.6)),
            )
            logger.info(
                "early action gate on: min_chars=%d min_stability=%.2f",
                self._early_gate.min_chars,
                self._early_gate.min_stability,
            )
        # Pipeline latency clocks (full-duplex Phase 0). JSONL is opt-in via
        # config.latency_log_dir; the Prometheus histogram is always on.
        self._latency = LatencyRecorder(log_dir=getattr(config, "latency_log_dir", "") or None)

    @property
    def active(self) -> bool:
        return self._active

    async def start(self, epoch_id: int | None = None) -> dict:
        if self._active:
            logger.warning("streaming listener already active")
            return {"listening": True, "already": True}
        self._loop = asyncio.get_running_loop()
        self._epoch_id = epoch_id
        self.vad.reset()
        self._capture = []
        self._capture_start = None
        self._segment_seq = 0
        self.ring.reset()
        try:
            self.source.start()
        except Exception as e:
            logger.error("cannot start audio source: %s", e)
            raise SttStreamError(f"cannot start audio source: {e}") from e
        self._active = True
        self._drain_task = asyncio.create_task(self._drain_loop())
        logger.info(
            "streaming listener started rate=%d vad_energy_only=%s",
            self.config.sample_rate,
            self.vad.energy_only,
        )
        await self._notify(
            {
                "event": "speech.asr",
                "state": "listening",
                "seq": 0,
                **self._epoch(),
            }
        )
        return {"listening": True}

    async def stop(self) -> dict:
        if not self._active:
            return {"listening": False}
        self._active = False
        if self._drain_task and not self._drain_task.done():
            self._drain_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._drain_task
            self._drain_task = None
        # cancel any in-flight segment transcribes so they don't outlive the
        # session as orphan tasks (audit A1). R6: bound the gather so a wedged
        # mlx transcribe cannot hang stop beyond DRAIN_TIMEOUT; leftover tasks
        # are cancelled (gather above already fired cancel on each).
        for t in list(self._transcribe_tasks):
            t.cancel()
        if self._transcribe_tasks:
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(
                    asyncio.gather(*self._transcribe_tasks, return_exceptions=True),
                    timeout=10.0,
                )
        self._transcribe_tasks.clear()
        await self._cancel_interim()
        self.vad.flush()
        if self._own_source:
            self.source.stop()
        logger.info("streaming listener stopped segments=%d", self._segment_seq)
        return {"listening": False, "segments": self._segment_seq}

    async def _drain_loop(self) -> None:
        # Consumer: pull everything the producer has written, feed VAD in
        # windows, and mirror every sample into _capture so a closed segment's
        # PCM is available without re-reading the (possibly already-drained)
        # ring. Polls the ring; short sleep when empty to avoid busy spin.
        try:
            while self._active:
                chunk = self.ring.read(self.ring.available())
                if chunk.size > 0:
                    self._capture.append(chunk)
                    await self.vad.feed_async(chunk)
                else:
                    await asyncio.sleep(0.02)
        except asyncio.CancelledError:
            raise

    def _on_open(self, start_sample: int) -> None:
        # remember how much capture precedes onset so on_close can slice from
        # here; keep a small lead-in for context.
        lead = min(int(self.config.sample_rate * 0.2), sum(c.size for c in self._capture))
        self._capture_start = sum(c.size for c in self._capture) - lead
        if self._capture_start < 0:
            self._capture_start = 0
        self._segment_open = True
        self._interim_seq = 0
        self._last_partial = ""
        # FD-2b-1 evidence: a reopen within 2s of the previous endpoint is a
        # possible premature cut; the tail class of the cut partial says
        # whether the deterministic tail could have seen it coming.
        close_ts = getattr(self, "_endpoint_close_ts", None)
        if close_ts is not None:
            within = time.monotonic() - close_ts
            if within < 2.0:
                metrics.endpoint_reopen_total.inc()
                logger.info(
                    "endpoint reopen %.2fs after close (possible premature cut) tail_class=%s",
                    within,
                    getattr(self, "_last_endpoint_class", None),
                )
        if self._loop is not None and self._notifier is not None:
            asyncio.run_coroutine_threadsafe(
                self._notify({"event": "speech.asr", "state": "speaking", "seq": 0, **self._epoch()}),
                self._loop,
            )
            # Issue #16 gap 1: opt-in interim partials while the user speaks.
            if self.config.asr_interim_ms > 0:
                self._interim_task = asyncio.ensure_future(self._interim_loop(), loop=self._loop)

    def _epoch(self) -> dict:
        return {"epoch_id": self._epoch_id} if self._epoch_id is not None else {}

    async def _cancel_interim(self) -> None:
        self._segment_open = False
        if self._interim_task is not None and not self._interim_task.done():
            self._interim_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._interim_task
        self._interim_task = None

    async def _interim_loop(self) -> None:
        # While the segment is open, periodically re-transcribe the open
        # segment's buffer and emit speech.asr_partial. One tick in flight —
        # a slow transcribe skips ticks rather than piling up (mlx is
        # batch-only; the partial cost is a full segment re-transcribe).
        interval = self.config.asr_interim_ms / 1000.0
        try:
            while self._segment_open and self._active:
                await asyncio.sleep(interval)
                if not self._segment_open or not self._active:
                    return
                pcm = self._open_segment_pcm()
                if pcm.size < self.config.sample_rate // 10:
                    continue
                try:
                    wav_bytes = pcm_to_wav(pcm, self.config.sample_rate)
                    result = await self._transcribe(
                        self.config,
                        wav_bytes,
                        filename=f"interim-{self._segment_seq}.wav",
                        language=self.config.language,
                    )
                except asyncio.CancelledError:
                    raise
                except Exception as e:
                    logger.warning("interim transcribe failed (seq %d): %s", self._segment_seq, e)
                    continue
                if not self._segment_open:
                    return
                text = (result.get("text") or "").strip()
                # prefix stability: how much of the previous partial survived
                prev = self._last_partial
                stability = 0.0
                if prev and text.startswith(prev[: max(1, int(len(prev) * 0.8))]):
                    stability = min(1.0, len(prev) / max(1, len(text)))
                self._last_partial = text
                self._apply_endpointing(text)
                await self._apply_early_action(text, stability, self._interim_seq + 1)
                self._interim_seq += 1
                await self._notify(
                    {
                        "event": "speech.asr_partial",
                        "seq": self._segment_seq + 1,
                        "part_seq": self._interim_seq,
                        "text": text,
                        "stability": round(stability, 3),
                        "ts_ms": int(time.time() * 1000),
                        **self._epoch(),
                    }
                )
        except asyncio.CancelledError:
            raise

    async def _apply_early_action(self, text: str, stability: float, part_seq: int) -> None:
        # Judge the fresh partial for execution readiness; a fired gate emits
        # speech.early_action alongside the interim partial stream. Fail-soft:
        # a gate bug must never take the interim loop down.
        if getattr(self, "_early_gate", None) is None:
            return
        try:
            event = self._early_gate.feed(
                {
                    "text": text,
                    "stability": stability,
                    "part_seq": part_seq,
                    "epoch_id": self._epoch_id,
                }
            )
        except Exception:
            logger.exception("early action gate feed failed")
            return
        if event is None:
            return
        from fusion_speech.metrics import metrics

        metrics.early_action_total.inc()
        await self._notify(event)

    def _apply_endpointing(self, text: str) -> None:
        # Called per interim partial. No-op when the feature is off (config
        # rollback keeps the fixed min_silence_ms threshold).
        if getattr(self, "_endpointer", None) is None:
            return
        tail_class, ms = self._endpointer.classify(text)
        # FD-2b-1 evidence: log decisions only on change (a partial stream
        # re-fires per token; per-token logs would flood the daemon log).
        if ms != getattr(self, "_last_endpoint_ms", None):
            logger.info(
                "endpoint decision: tail_class=%s ms=%d",
                tail_class,
                ms,
            )
            self._last_endpoint_ms = ms
            self._last_endpoint_class = tail_class
        with contextlib.suppress(Exception):
            self.vad.set_min_silence_ms(ms)

    def _open_segment_pcm(self) -> np.ndarray:
        # Capture tail from the current segment onset to now (no trim — read
        # only; _collect_pcm owns trimming on close).
        if not self._capture or self._capture_start is None:
            return np.empty(0, dtype=np.float32)
        full = np.concatenate(self._capture)
        if self._capture_start >= full.size:
            return np.empty(0, dtype=np.float32)
        return full[self._capture_start :].astype(np.float32, copy=False)

    def _on_close(self, segment: VadSegment) -> None:
        # Called on the drain task (asyncio thread) — safe to schedule directly.
        # May also be reached from flush() (still loop thread). R4: cap creation.
        # FD-2b-1 evidence: remember when the endpoint fired so a fast reopen
        # on the next segment can be scored as a possible premature cut.
        self._endpoint_close_ts = time.monotonic()
        if self._loop is None:
            return
        self._segment_open = False
        if self._interim_task is not None and not self._interim_task.done():
            self._interim_task.cancel()
        self._interim_task = None
        self._segment_seq += 1
        seq = self._segment_seq
        if self._inflight >= self._max_inflight:
            logger.warning(
                "segment %d dropped: %d inflight >= cap %d (backpressure)",
                seq,
                self._inflight,
                self._max_inflight,
            )
            metrics.asr_segments_dropped_total.inc()
            return
        self._inflight += 1
        task = asyncio.ensure_future(self._transcribe_segment(segment, seq), loop=self._loop)
        self._transcribe_tasks.add(task)

        def _done(t: asyncio.Task) -> None:
            self._transcribe_tasks.discard(t)
            self._inflight = max(0, self._inflight - 1)

        task.add_done_callback(_done)

    async def _transcribe_segment(self, segment: VadSegment, seq: int) -> None:
        # gate on the VAD's pure-speech length (segment.samples), not the
        # capture length (which includes a lead-in for STT context).
        if segment.samples < self.config.sample_rate // 10:  # < 0.1s -> skip
            logger.info("segment %d too short (%d speech samples), skip", seq, segment.samples)
            await self._notify(
                {
                    "event": "speech.asr",
                    "state": "final",
                    "seq": seq,
                    "text": "",
                    "skipped": True,
                    **self._epoch(),
                }
            )
            return
        pcm = self._collect_pcm(segment)
        if pcm.size == 0:
            logger.info("segment %d empty capture, skip", seq)
            await self._notify(
                {
                    "event": "speech.asr",
                    "state": "final",
                    "seq": seq,
                    "text": "",
                    "skipped": True,
                    **self._epoch(),
                }
            )
            return
        wav_bytes = pcm_to_wav(pcm, self.config.sample_rate)
        self._latency.record("observation", segment.samples / self.config.sample_rate)
        await self._notify(
            {
                "event": "speech.asr",
                "state": "transcribing",
                "seq": seq,
                "duration": round(pcm.size / self.config.sample_rate, 3),
                **self._epoch(),
            }
        )
        metrics.asr_segments_total.inc()
        t0 = time.monotonic()
        try:
            with self._latency.span("inference"):
                result = await self._transcribe(
                    self.config,
                    wav_bytes,
                    filename=f"seg-{seq}.wav",
                    language=self.config.language,
                )
        except Exception as e:
            metrics.asr_transcribe_seconds.observe(time.monotonic() - t0)
            logger.exception("segment %d transcribe failed", seq)
            await self._notify(
                {
                    "event": "speech.asr",
                    "state": "error",
                    "seq": seq,
                    "error": str(e),
                    **self._epoch(),
                }
            )
            return
        metrics.asr_transcribe_seconds.observe(time.monotonic() - t0)
        text = (result.get("text") or "").strip()
        logger.info("segment %d final: %r", seq, text[:120])
        final = {
            "event": "speech.asr",
            "state": "final",
            "seq": seq,
            "text": text,
            "language": result.get("language", ""),
            "duration": result.get("duration"),
        }
        # Issue #4: cloud engines append alignment + dialect metadata. Forward
        # only when present so local-engine events keep their exact shape.
        for key in ("engine", "words", "dialect", "dialect_detected"):
            if result.get(key) is not None:
                final[key] = result[key]
        with self._latency.span("dispatch"):
            await self._notify({**final, **self._epoch()})

    def _collect_pcm(self, segment: VadSegment) -> np.ndarray:
        # Slice from the drain-mirrored _capture (onset marked by _on_open),
        # not the ring — the ring is already drained by the consumer task and
        # may have drop-oldest truncated long segments. _capture grows
        # unbounded only for the session; trim it after each segment below.
        # Trim drops whole consumed chunks rather than re-slicing+copying the
        # full buffer (audit P3) — avoids the quadratic full[cut:].copy().
        if not self._capture:
            return np.empty(0, dtype=np.float32)
        full = np.concatenate(self._capture)
        start = self._capture_start or 0
        if start >= full.size:
            return np.empty(0, dtype=np.float32)
        pcm = full[start:].astype(np.float32, copy=False)
        keep = min(int(self.config.sample_rate * 0.2), pcm.size)
        cut = full.size - keep
        if cut <= 0:
            return pcm
        # Drop consumed leading chunks wholesale; retain the tail crossing cut
        # as a single (possibly partial) chunk so the next segment keeps its
        # lead-in without a full-buffer copy.
        new_capture: list[np.ndarray] = []
        running = 0
        for chunk in self._capture:
            n = chunk.size
            if running + n <= cut:
                running += n
                continue
            if running < cut:
                offset = cut - running
                new_capture.append(chunk[offset:].copy())
            else:
                new_capture.append(chunk)
            running += n
        if not new_capture:
            new_capture = [full[cut:].copy()]
        self._capture = new_capture
        self._capture_start = 0
        return pcm

    async def _notify(self, payload: dict) -> None:
        if self._notifier is None:
            return
        try:
            await self._notifier(payload)
        except Exception:
            logger.exception("asr notifier failed")


def pcm_to_wav(pcm: np.ndarray, sample_rate: int) -> bytes:
    # 16-bit PCM mono WAV for /audio/transcriptions.
    mono = np.asarray(pcm, dtype=np.float32).reshape(-1)
    clipped = np.clip(mono, -1.0, 1.0)
    i16 = (clipped * 32767.0).astype(np.int16)
    buf = BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(i16.tobytes())
    return buf.getvalue()
