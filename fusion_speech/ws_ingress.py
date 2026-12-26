from __future__ import annotations

import asyncio
import contextlib
import logging
import time
import uuid

import numpy as np

from fusion_speech.engines import make_tts_engine, tts_engine_adapter
from fusion_speech.metrics import metrics
from fusion_speech.ring_buffer import RingBuffer
from fusion_speech.session import SESSION_INTERRUPTED, SESSION_LISTENING, SESSION_SPEAKING, VoiceSession
from fusion_speech.tts_playback import StreamingPlayer
from fusion_speech.tts_prefetch import SpeakPrefetcher

logger = logging.getLogger(__name__)

_WS_SINK_QUEUE = 64  # frames; drop-oldest, same contract as the event bus

_CLOSE_POLICY_DISABLED = 4404
_CLOSE_POLICY_UNAUTHORIZED = 4401
_CLOSE_POLICY_BUSY = 4409
_CLOSE_POLICY_BAD_FRAME = 4402


class StreamAudioSource:
    # AudioSource-compatible PCM source fed from a WebSocket instead of a mic
    # device (M-A). Same RingBuffer contract as the mic path, so
    # StreamingListener consumes WS-fed audio identically to capture (parity).
    # feed() runs on the WS receive task; the listener's drain task is the
    # single reader (SPSC preserved). No hardware in start/stop — lifecycle
    # is the socket.
    def __init__(self, *, sample_rate: int = 16000, capacity_s: float = 5.0):
        self.ring = RingBuffer(int(sample_rate * capacity_s))
        self.sample_rate = sample_rate
        self._active = False
        self._fed = 0

    @property
    def active(self) -> bool:
        return self._active

    @property
    def fed(self) -> int:
        return self._fed

    def start(self) -> None:
        self._active = True
        logger.info("ws audio source started rate=%d", self.sample_rate)

    def stop(self) -> None:
        self._active = False
        self.ring.close()
        logger.info("ws audio source stopped fed=%d dropped=%d", self._fed, self.ring.total_dropped)

    def feed(self, pcm: np.ndarray) -> int:
        if not self._active:
            return 0
        self._fed += pcm.size
        return self.ring.write(np.asarray(pcm, dtype=np.float32).reshape(-1))


def decode_pcm(data: bytes, encoding: str) -> np.ndarray:
    # Wire formats: int16 LE (default, compact) or float32 LE (numpy-native).
    # Both 16 kHz mono — the pipeline contract; anything else is upstream of
    # this layer (resample client-side).
    if encoding == "float32":
        if len(data) % 4 != 0:
            raise ValueError(f"float32 frame size {len(data)} not a multiple of 4")
        return np.frombuffer(data, dtype="<f4").astype(np.float32)
    if len(data) % 2 != 0:
        raise ValueError(f"int16 frame size {len(data)} not a multiple of 2")
    return np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0


class WsTtsSink:
    # OutputStream-like write target for StreamingPlayer when the session's
    # TTS sink is the WebSocket (browser plays the audio and owns AEC, M-B).
    # write() only enqueues — the player's write loop must never block on
    # socket backpressure — and a drain task converts float32 frames to int16
    # LE and sends them as binary WS messages. flush() drops pending frames
    # (barge-in must stop audio immediately, not drain the tail).
    def __init__(self, ws):
        self._ws = ws
        self._queue: asyncio.Queue = asyncio.Queue(maxsize=_WS_SINK_QUEUE)
        self._drain_task: asyncio.Task | None = None
        self.active = False
        self.dropped = 0

    def start(self) -> None:
        self.active = True
        self._drain_task = asyncio.create_task(self._drain_loop())

    async def _drain_loop(self) -> None:
        try:
            while True:
                frame = await self._queue.get()
                if frame is None:
                    break
                i16 = (np.clip(frame, -1.0, 1.0) * 32767.0).astype(np.int16)
                await self._ws.send_bytes(i16.tobytes())
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("ws tts sink drain failed")

    def write(self, frame: np.ndarray) -> None:
        if not self.active:
            return
        try:
            self._queue.put_nowait(frame)
        except asyncio.QueueFull:
            try:
                self._queue.get_nowait()
                self._queue.put_nowait(frame)
            except asyncio.QueueEmpty:
                pass
            self.dropped += 1

    def stop(self) -> None:
        # Sentinel lets the drain task send whatever is still queued, then
        # exit — natural completion must not truncate the audio tail. A full
        # queue drops one frame for the sentinel (never lose the exit signal:
        # a lost sentinel would leak the drain task).
        self.active = False
        try:
            self._queue.put_nowait(None)
        except asyncio.QueueFull:
            with contextlib.suppress(asyncio.QueueEmpty):
                self._queue.get_nowait()
            with contextlib.suppress(asyncio.QueueFull):
                self._queue.put_nowait(None)

    def flush(self) -> None:
        # Barge-in: drop every queued frame now. Called BEFORE player.cancel()
        # so the tail does not keep playing after the user interrupted.
        while True:
            try:
                self._queue.get_nowait()
            except asyncio.QueueEmpty:
                break

    def close(self) -> None:
        pass


_PREFETCH_WAIT_S = 2.0


class WsIngressSession:
    # One /stream/audio connection = one voice session (M-A + M-B). Owns the
    # WS-fed StreamAudioSource, the StreamingListener (via AsrService — same
    # VAD -> segment -> transcribe pipeline as the mic path), the VoiceSession
    # state machine, and the TTS player. Full-duplex: the listener stays live
    # while TTS plays; VAD onset during playback (seen on the event pump)
    # fires barge-in + cancels TTS. Half-duplex keeps the mic-era behavior
    # (ASR stopped during playback). One ASR stream at a time (mic or WS) —
    # AsrService has a single listener slot by design.
    def __init__(
        self,
        daemon,
        ws,
        *,
        mode: str = "full_duplex",
        encoding: str = "int16",
        tts_sink: str = "ws",
        asr_engine: str = "local",
        tts_engine: str = "local",
        barge_in: bool | None = None,
        reprompt_min_confidence: float | None = None,
        session_id: str = "",
    ):
        self.daemon = daemon
        self.ws = ws
        self.config = daemon.config
        self.mode = mode
        self.encoding = encoding
        self.tts_sink = tts_sink
        self.asr_engine_name = asr_engine
        self.tts_engine_name = tts_engine
        self.session_id = session_id or uuid.uuid4().hex[:12]
        self.full_duplex = mode == "full_duplex"
        self.session = VoiceSession(
            self.session_id,
            barge_in=barge_in if barge_in is not None else (self.full_duplex and self.config.barge_in_enabled),
            reprompt_min_confidence=(
                reprompt_min_confidence if reprompt_min_confidence is not None else self.config.reprompt_min_confidence
            ),
            on_event=daemon.broadcast,
        )
        self.source = StreamAudioSource(sample_rate=self.config.sample_rate)
        self._pump_task: asyncio.Task | None = None
        self._pump_queue: asyncio.Queue | None = None
        self.player: StreamingPlayer | None = None
        self.sink: WsTtsSink | None = None
        # M-E (issue #3): bounded FIFO of pending speak frames. A streaming
        # agent sends sentences milliseconds apart; rejecting the second one
        # killed the session, so they queue instead and a single worker drains
        # them in order. Overflow drops the OLDEST frame and emits
        # speech.queue_overflow (drop-oldest: the newest sentence is the one
        # still worth playing).
        self._speak_queue: asyncio.Queue = asyncio.Queue(maxsize=self.config.tts_queue_max)
        self._speak_task: asyncio.Task | None = None
        self._speak_inflight = False
        self._stopping = False
        # FD-1: prefetch of the next queued sentence's synthesis while the
        # current one plays (None = no prefetch in flight).
        self._prefetch: SpeakPrefetcher | None = None
        self._prefetch_item: dict | None = None
        # Ownership latch: a session rejected at start (ASR slot busy) must not
        # tear down shared daemon state in stop() — it never took any.
        self._started = False

    async def start(self) -> dict:
        if self.daemon.asr.listener is not None and self.daemon.asr.listener.active:
            raise RuntimeError("ASR already active (mic listening or another WS session); one stream at a time")
        metrics.sessions.inc(1)
        await self.daemon.asr.start_listening(audio_source=self.source, engine=self.asr_engine_name)
        await self.session.start()
        self._started = True
        self._pump_queue = self.daemon.subscribe()
        self._pump_task = asyncio.create_task(self._pump_loop())
        info = {
            "event": "speech.session.info",
            "session": self.session_id,
            "mode": self.mode,
            "encoding": self.encoding,
            "tts_sink": self.tts_sink,
            "asr_engine": self.asr_engine_name,
            "tts_engine": self.tts_engine_name,
            "barge_in": self.session.barge_in,
            "sample_rate": self.config.sample_rate,
        }
        await self.ws.send_json(info)
        logger.info("ws session %s started mode=%s encoding=%s", self.session_id, self.mode, self.encoding)
        return info

    async def _pump_loop(self) -> None:
        # Single forwarder: EventBus subscriber queue -> WS JSON frames.
        # Also watches the stream for the two session reactions: VAD onset
        # during playback (barge-in) and ASR final (low-confidence reprompt).
        assert self._pump_queue is not None
        try:
            while True:
                payload = await self._pump_queue.get()
                if payload.get("event") == "speech.asr":
                    if payload.get("state") == "speaking":
                        await self._maybe_barge_in()
                    elif payload.get("state") == "final":
                        await self.session.on_asr_final(payload)
                await self.ws.send_json(payload)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("ws session %s pump failed", self.session_id)

    async def _maybe_barge_in(self) -> None:
        # VAD onset while TTS plays: flush the sink (drop pending audio),
        # cancel the player, count the barge-in. All in-loop ops — bounded
        # well under the 100 ms server-side cancel budget.
        if not self.session.speaking or not self.session.barge_in:
            return
        t0 = time.monotonic()
        # queued sentences belong to the interrupted answer — drop them with
        # the in-flight audio, or the user's question gets answered anyway
        self._clear_speak_queue(reason="barge-in")
        if self.sink is not None:
            self.sink.flush()
        if self.player is not None and self.player.active:
            await self.player.cancel()
        event = await self.session.on_vad_onset()
        metrics.barge_in_total.inc()
        logger.info(
            "ws session %s barge-in #%s cancel_ms=%.1f",
            self.session_id,
            event.get("count") if event else "?",
            (time.monotonic() - t0) * 1000.0,
        )

    def feed(self, data: bytes) -> None:
        pcm = decode_pcm(data, self.encoding)
        if pcm.size:
            self.source.feed(pcm)

    async def speak(self, params: dict) -> dict:
        # M-E (issue #3): never reject a concurrent speak — enqueue it. The
        # worker synthesizes FIFO, so sentence N+1 starts the moment N's
        # playback finishes (no client-side serialization gate needed).
        text = params.get("text", "")
        if not text:
            return {"error": "text required"}
        if len(text) > 5000:
            return {"error": "text too long"}
        if self._stopping:
            return {"error": "session stopping"}
        item = {
            "text": text,
            "voice": params.get("voice", ""),
            "model": params.get("model", ""),
            "ref_audio": params.get("ref_audio", ""),
            "ref_text": params.get("ref_text", ""),
            # Issue #16 gap 2: opaque epoch passthrough (None = unscoped).
            "epoch_id": params.get("epoch_id"),
        }
        if self._speak_task is None or self._speak_task.done():
            # no worker: spawn one; the queue is empty so the put cannot fail
            self._speak_queue.put_nowait(item)
            self._speak_task = asyncio.create_task(self._speak_worker())
            return {"speaking": True, "session": self.session_id, "queue_depth": 0}
        if self._speak_task is not None and not self._speak_task.done():
            self._maybe_start_prefetch(item)
        try:
            self._speak_queue.put_nowait(item)
        except asyncio.QueueFull:
            # drop-oldest overflow: make room, retry once, tell downstream
            with contextlib.suppress(asyncio.QueueEmpty):
                self._speak_queue.get_nowait()
            with contextlib.suppress(asyncio.QueueFull):
                self._speak_queue.put_nowait(item)
            metrics.tts_queue_overflow_total.inc()
            await self.daemon.broadcast(
                {
                    "event": "speech.queue_overflow",
                    "session": self.session_id,
                    "queue_depth": self._speak_queue.qsize(),
                    "ts": time.time(),
                }
            )
        queued = self._speak_inflight
        return {
            "queued" if queued else "speaking": True,
            "session": self.session_id,
            "queue_depth": self._speak_queue.qsize(),
        }

    def _maybe_start_prefetch(self, item: dict) -> None:
        # FD-1: a sentence is still playing and the caller just queued the
        # next one — start synthesizing it now so playback continues without
        # paying first-chunk synthesis latency between sentences.
        if self._prefetch is not None or self._stopping:
            return
        try:
            engine = make_tts_engine(self.tts_engine_name, self.config)
            synth = tts_engine_adapter(engine, ref_audio=item.get("ref_audio", ""), ref_text=item.get("ref_text", ""))
            text = item["text"]
            voice = item.get("voice", "")
            model = item.get("model", "")

            def _factory():
                return synth(self.config, text, voice=voice, model=model, stream=True)

            prefetch = SpeakPrefetcher(_factory)
            prefetch.start()
            self._prefetch = prefetch
            self._prefetch_item = item
            logger.info("ws session %s tts prefetch started (%d chars)", self.session_id, len(text))
        except Exception as exc:
            logger.warning("ws session %s tts prefetch spawn failed: %r", self.session_id, exc)

    def _cancel_prefetch(self) -> None:
        if self._prefetch is not None:
            self._prefetch.cancel()
            self._prefetch = None
        self._prefetch_item = None

    async def _take_prefetch(self, item: dict):
        # Returns a cached synthesize callable when the prefetch for THIS item
        # settled ready (after a short wait budget), else None — the prefetch
        # slot is always cleared and an unsettled prefetch is cancelled so the
        # live synthesis path runs (status quo behavior).
        prefetch = self._prefetch if self._prefetch_item is item else None
        self._prefetch = None
        self._prefetch_item = None
        if prefetch is None:
            return None
        if not prefetch.ready and not await prefetch.wait(_PREFETCH_WAIT_S):
            prefetch.cancel()
            return None
        if not prefetch.ready:
            return None
        chunks = prefetch.chunks()

        def _cached_synthesis(config, text, voice="", model="", stream=True, **kwargs):
            async def _gen():
                for chunk in chunks:
                    yield chunk

            return _gen()

        logger.info("ws session %s tts prefetch hit (%d chunks)", self.session_id, len(chunks))
        return _cached_synthesis

    def _clear_speak_queue(self, *, reason: str) -> int:
        # Drop every pending speak frame (tts_cancel / barge-in / item
        # failure): the queued sentences belong to the aborted utterance and
        # are stale the moment playback stops.
        self._cancel_prefetch()
        dropped = 0
        while True:
            try:
                self._speak_queue.get_nowait()
                dropped += 1
            except asyncio.QueueEmpty:
                break
        if dropped:
            logger.info("ws session %s dropped %d queued speak frames (%s)", self.session_id, dropped, reason)
        return dropped

    async def _speak_worker(self) -> None:
        # Single consumer of the speak queue — one playback at a time, in
        # order. Stays alive between sentences (idle await on get()) so a
        # follow-up speak reuses the same worker and the same session state.
        try:
            while True:
                item = await self._speak_queue.get()
                self._speak_inflight = True
                try:
                    await self._speak_item(item)
                except asyncio.CancelledError:
                    raise
                except Exception:
                    logger.exception("ws session %s speak item failed", self.session_id)
                    await self.daemon.broadcast(
                        {"event": "speech.tts", "state": "error", "error": "speak failed", "session": self.session_id}
                    )
                    # fail-soft: recover the state machine so the next speak
                    # is not stuck behind a half-spoken session
                    with contextlib.suppress(Exception):
                        await self.session.end_speak(cancelled=True)
                finally:
                    self._speak_inflight = False
        except asyncio.CancelledError:
            raise

    async def _speak_item(self, item: dict) -> None:
        state = self.session.state
        stopped_asr = False
        if state == SESSION_LISTENING:
            if not await self.session.begin_speak():
                await self.daemon.broadcast(
                    {
                        "event": "speech.tts",
                        "state": "error",
                        "error": "session not listening",
                        "session": self.session_id,
                    }
                )
                return
            if not self.full_duplex:
                # half-duplex: mic-era behavior — ASR paused during playback so
                # the outgoing audio is never transcribed (no browser AEC
                # assumed). Queued continuations keep it paused until the
                # whole queue drains.
                with contextlib.suppress(Exception):
                    await self.daemon.asr.stop_listening()
                stopped_asr = True
        elif state not in (SESSION_SPEAKING, SESSION_INTERRUPTED):
            await self.daemon.broadcast(
                {
                    "event": "speech.tts",
                    "state": "error",
                    "error": f"session cannot speak in state {state}",
                    "session": self.session_id,
                }
            )
            return
        synthesize_fn = await self._take_prefetch(item)
        engine = make_tts_engine(self.tts_engine_name, self.config)
        sink = None
        stream_factory = None
        if self.tts_sink == "ws":
            sink = WsTtsSink(self.ws)
            self.sink = sink

            def stream_factory(**kwargs):
                return sink

        if synthesize_fn is None:
            synthesize_fn = tts_engine_adapter(
                engine, ref_audio=item.get("ref_audio", ""), ref_text=item.get("ref_text", "")
            )
        self.player = StreamingPlayer(
            self.config,
            notifier=self.daemon.broadcast,
            synthesize=synthesize_fn,
            stream_factory=stream_factory,
        )
        try:
            result = await self.player.speak(
                item["text"], voice=item.get("voice", ""), model=item.get("model", ""), epoch_id=item.get("epoch_id")
            )
        finally:
            self.player = None
            self.sink = None
        cancelled = bool(result.get("cancelled"))
        if cancelled:
            self._clear_speak_queue(reason="playback cancelled")
        if self._speak_queue.empty():
            # queue drained: hand the state back to listening (speaking or
            # interrupted both land here) and re-arm half-duplex ASR
            await self.session.end_speak(cancelled=cancelled)
            if stopped_asr and not self._stopping:
                with contextlib.suppress(Exception):
                    await self.daemon.asr.start_listening(audio_source=self.source, engine=self.asr_engine_name)
        # else: more sentences queued — stay in speaking, worker loops

    async def cancel_tts(self, epoch_id: int | None = None) -> dict:
        player = self.player
        self._clear_speak_queue(reason="tts_cancel")
        if player is None:
            return {"stopped": False, "queue_cleared": True}
        if self.sink is not None:
            self.sink.flush()
        result = await player.cancel(epoch_id)
        result["queue_cleared"] = True
        return result

    async def stop(self) -> None:
        if self._stopping:
            return
        self._stopping = True
        if not self._started:
            # rejected at start: nothing owned, nothing to release (releasing
            # the shared ASR slot here would kill the ACTIVE session's listener)
            logger.info("ws session %s stop: never started, nothing to release", self.session_id)
            return
        self._clear_speak_queue(reason="session stop")
        if self._speak_task is not None and not self._speak_task.done():
            self._speak_task.cancel()
            # CancelledError is BaseException on py3.14 — suppress it with the
            # task awaits or it escapes and kills the caller (same pattern as
            # SpeechDaemon.stop, audit R6).
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._speak_task
            self._speak_task = None
        if self.player is not None and self.player.active:
            with contextlib.suppress(Exception):
                await self.player.cancel()
            self.player = None
        if self._pump_task is not None and not self._pump_task.done():
            self._pump_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._pump_task
            self._pump_task = None
        if self._pump_queue is not None:
            self.daemon.unsubscribe(self._pump_queue)
            self._pump_queue = None
        with contextlib.suppress(Exception):
            await self.daemon.asr.stop_listening()
        with contextlib.suppress(Exception):
            await self.session.stop()
        metrics.sessions.dec(1)
        logger.info("ws session %s stopped", self.session_id)
