from __future__ import annotations

import contextlib
import json
import logging
import os
import threading
import time

from fusion_speech.metrics import metrics

logger = logging.getLogger(__name__)

# Pipeline latency clocks (full-duplex research 2026-12-26, Phase 0). Each
# stage is one named clock observed by the daemon-side pipeline:
#   observation - speech segment duration as seen at VAD close
#   transport   - fusion-mlx HTTP round trip incl. retry backoff (bridge)
#   inference   - end-to-end transcribe call as seen by the consumer
#                 (transport + remote model time; remote-internal attribution
#                 stays on the fusion-mlx side, not this daemon)
#   dispatch    - final speech.asr event fan-out to subscribers
#   playback    - first TTS audio frame written to stream close
# Prometheus histogram is always on; per-session JSONL is opt-in via
# FUSION_SPEECH_LATENCY_LOG_DIR (empty = disabled). JSONL write failures are
# fail-soft: one warning log, the daemon keeps running.

STAGES = ("observation", "transport", "inference", "dispatch", "playback")


class LatencyRecorder:
    # Observes stage durations into the shared pipeline_stage_seconds histogram
    # and (optionally) per-session JSONL files named session-<id>.jsonl inside
    # log_dir. log_dir=None disables JSONL (metrics only).
    def __init__(self, log_dir: str | None = None):
        self.log_dir = log_dir
        self._stage_counts: dict[str, int] = {s: 0 for s in STAGES}
        self._warned = False
        self._lock = threading.Lock()
        if log_dir:
            with contextlib.suppress(OSError):
                os.makedirs(log_dir, exist_ok=True)

    def record(self, stage: str, seconds: float, session: str = "") -> None:
        if stage not in STAGES:
            raise ValueError(f"unknown latency stage: {stage!r} (expected one of {STAGES})")
        metrics.pipeline_stage_seconds.observe(float(seconds), labels={"stage": stage})
        with self._lock:
            self._stage_counts[stage] += 1
        if not self.log_dir:
            return
        path = os.path.join(self.log_dir, f"session-{session or 'default'}.jsonl")
        line = json.dumps(
            {"ts": round(time.time(), 6), "stage": stage, "seconds": round(float(seconds), 6), "session": session},
            ensure_ascii=True,
        )
        try:
            with open(path, "a") as f:
                f.write(line + "\n")
        except OSError as e:
            if not self._warned:
                self._warned = True
                logger.warning("latency jsonl write failed (disabled after first failure): %s", e)

    @contextlib.contextmanager
    def span(self, stage: str, session: str = ""):
        t0 = time.monotonic()
        try:
            yield
        finally:
            self.record(stage, time.monotonic() - t0, session=session)


_default_recorder = LatencyRecorder(log_dir=None)


def record_stage(stage: str, seconds: float, session: str = "") -> None:
    # Module-level convenience bound to the shared metrics-only recorder. The
    # daemon wires per-component recorders when a JSONL dir is configured.
    _default_recorder.record(stage, seconds, session=session)
