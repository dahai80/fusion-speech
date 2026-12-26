import asyncio
import json
import time

import pytest

from fusion_speech.latency import STAGES, LatencyRecorder, record_stage
from fusion_speech.metrics import metrics, render_prometheus


def _read_lines(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def test_stages_enum_covers_pipeline_clocks():
    assert STAGES == ("observation", "transport", "inference", "dispatch", "playback")


def test_record_writes_jsonl_and_observes_histogram(tmp_path):
    log = tmp_path / "latency"
    rec = LatencyRecorder(log_dir=str(log))
    before = metrics.pipeline_stage_seconds.snapshot()
    rec.record("inference", 0.25, session="s1")
    rec.record("transport", 0.1, session="s1")
    lines = _read_lines(log / "session-s1.jsonl")
    assert len(lines) == 2
    assert lines[0]["stage"] == "inference"
    assert abs(lines[0]["seconds"] - 0.25) < 1e-6
    assert lines[0]["session"] == "s1"
    assert "ts" in lines[0]
    after = metrics.pipeline_stage_seconds.snapshot()
    assert after[("inference",)]["count"] - before.get(("inference",), {"count": 0})["count"] == 1
    assert after[("transport",)]["count"] - before.get(("transport",), {"count": 0})["count"] == 1


def test_invalid_stage_raises():
    rec = LatencyRecorder(log_dir=None)
    with pytest.raises(ValueError):
        rec.record("nonsense", 0.1)


def test_disabled_log_dir_records_metrics_only(tmp_path):
    rec = LatencyRecorder(log_dir=None)
    rec.record("dispatch", 0.01, session="s2")
    assert not (tmp_path / "session-s2.jsonl").exists()
    assert ("dispatch",) in metrics.pipeline_stage_seconds.snapshot()


def test_jsonl_write_failure_is_fail_soft(tmp_path, caplog):
    # log path is a file, not a dir -> open() fails; must log a warning, never raise
    blocker = tmp_path / "blocker"
    blocker.write_text("x")
    rec = LatencyRecorder(log_dir=str(blocker))
    rec.record("playback", 0.5, session="s3")
    assert any("latency" in r.getMessage().lower() for r in caplog.records)


def test_span_context_manager_measures_elapsed():
    rec = LatencyRecorder(log_dir=None)
    before = metrics.pipeline_stage_seconds.snapshot()
    with rec.span("inference", session="s4"):
        time.sleep(0.02)
    after = metrics.pipeline_stage_seconds.snapshot()
    delta = after[("inference",)]["sum"] - before.get(("inference",), {"sum": 0.0})["sum"]
    assert delta >= 0.02


def test_prometheus_renders_pipeline_stage_seconds():
    record_stage("observation", 0.5)
    out = render_prometheus()
    assert "# HELP pipeline_stage_seconds" in out
    assert "# TYPE pipeline_stage_seconds histogram" in out
    assert 'pipeline_stage_seconds_bucket{stage="observation",le="+Inf"}' in out


def test_transcribe_stream_records_transport_clock(monkeypatch):
    # wiring test: mlx_bridge.transcribe_stream must observe the transport clock
    import fusion_speech.mlx_bridge as bridge

    class FakeResp:
        status_code = 200

        def json(self):
            return {"text": "hello", "language": "en"}

    class FakeHttp:
        async def post(self, path, files=None, data=None):
            return FakeResp()

    class FakeClient:
        client = FakeHttp()

        async def close(self):
            pass

    rec = LatencyRecorder(log_dir=None)
    monkeypatch.setattr(bridge, "_build_client", lambda config, timeout: FakeClient())
    monkeypatch.setattr(bridge, "_latency", rec)

    class Cfg:
        stt_model = "m"
        language = "en"

    result = asyncio.run(bridge.transcribe_stream(Cfg(), b"wav-bytes"))
    assert result["text"] == "hello"
    assert rec._stage_counts["transport"] == 1


def test_streaming_listener_records_observation_inference_dispatch():
    # wiring test: _transcribe_segment must observe observation/inference/dispatch
    import numpy as np

    from fusion_speech.stt_stream import StreamingListener
    from fusion_speech.vad import VadSegment

    rec = LatencyRecorder(log_dir=None)

    class Cfg:
        sample_rate = 16000
        channels = 1
        language = "en"
        vad_speech_threshold = 0.3

    async def fake_transcribe(config, wav_bytes, **kw):
        return {"text": "hi", "language": "en"}

    sent = []

    async def notifier(payload):
        sent.append(payload)

    listener = StreamingListener(Cfg(), transcribe=fake_transcribe, notifier=notifier)
    listener._latency = rec
    seg = VadSegment(start_sample=0, end_sample=3200)
    listener._capture = [np.zeros(3200, dtype="float32")]
    listener._capture_start = 0
    asyncio.run(listener._transcribe_segment(seg, 1))
    assert rec._stage_counts["observation"] == 1
    assert rec._stage_counts["inference"] == 1
    assert rec._stage_counts["dispatch"] == 1
    assert sent[-1]["state"] == "final"
