from fusion_speech.early_action import EarlyActionGate


def _partial(text, stability=0.9, part_seq=1, epoch_id=7):
    return {
        "event": "speech.asr_partial",
        "part_seq": part_seq,
        "text": text,
        "stability": stability,
        "epoch_id": epoch_id,
    }


def test_fires_on_sentence_final_stable_partial():
    gate = EarlyActionGate(min_chars=8, min_stability=0.6)
    event = gate.feed(_partial("open the garage door."))
    assert event is not None
    assert event["event"] == "speech.early_action"
    assert event["text"] == "open the garage door."
    assert event["stability"] == 0.9
    assert event["epoch_id"] == 7
    assert event["part_seq"] == 1
    assert "ts" in event


def test_holds_on_mid_thought_tail():
    gate = EarlyActionGate(min_chars=8, min_stability=0.6)
    assert gate.feed(_partial("open the garage door,")) is None
    assert gate.feed(_partial("open the garage and")) is None
    assert gate.feed(_partial("then")) is None


def test_holds_on_unstable_partial():
    gate = EarlyActionGate(min_chars=8, min_stability=0.6)
    assert gate.feed(_partial("open the garage door.", stability=0.3)) is None


def test_holds_on_too_short_partial():
    gate = EarlyActionGate(min_chars=8, min_stability=0.6)
    assert gate.feed(_partial("stop.", stability=0.9)) is None


def test_fires_once_per_epoch_then_rearms():
    gate = EarlyActionGate(min_chars=8, min_stability=0.6)
    first = gate.feed(_partial("open the garage door.", part_seq=1, epoch_id=7))
    assert first is not None
    grown = gate.feed(_partial("open the garage door. now", part_seq=2, epoch_id=7))
    assert grown is None
    rearm = gate.feed(_partial("turn on the lights.", part_seq=3, epoch_id=8))
    assert rearm is not None


def test_scorer_seam_can_veto():
    gate = EarlyActionGate(min_chars=8, min_stability=0.6, scorer=lambda text: 0.1)
    assert gate.feed(_partial("open the garage door.")) is None
    gate2 = EarlyActionGate(min_chars=8, min_stability=0.6, scorer=lambda text: 0.9)
    assert gate2.feed(_partial("open the garage door.")) is not None


def test_scorer_exception_is_veto_not_crash():
    def bad_scorer(text):
        raise RuntimeError("head failed")

    gate = EarlyActionGate(min_chars=8, min_stability=0.6, scorer=bad_scorer)
    assert gate.feed(_partial("open the garage door.")) is None


def test_empty_and_missing_fields_are_safe():
    gate = EarlyActionGate(min_chars=8, min_stability=0.6)
    assert gate.feed({}) is None
    assert gate.feed(_partial("")) is None
    assert gate.feed(_partial("   ")) is None


def test_listener_emits_early_action_on_ready_partial():
    import asyncio

    from fusion_speech.early_action import EarlyActionGate
    from fusion_speech.stt_stream import StreamingListener

    class _Cfg:
        early_action_min_chars = 8
        early_action_min_stability = 0.6

    listener = StreamingListener.__new__(StreamingListener)
    listener.config = _Cfg()
    listener._epoch_id = 5
    events = []

    async def _capture(payload):
        events.append(payload)

    listener._notify = _capture
    listener._early_gate = EarlyActionGate(min_chars=8, min_stability=0.6)
    asyncio.run(listener._apply_early_action("open the garage door.", 0.9, 3))
    assert len(events) == 1
    assert events[0]["event"] == "speech.early_action"
    assert events[0]["epoch_id"] == 5
    assert events[0]["part_seq"] == 3


def test_listener_without_gate_emits_nothing():
    import asyncio

    from fusion_speech.stt_stream import StreamingListener

    listener = StreamingListener.__new__(StreamingListener)
    listener._early_gate = None
    events = []

    async def _capture(payload):
        events.append(payload)

    listener._notify = _capture
    asyncio.run(listener._apply_early_action("open the garage door.", 0.9, 3))
    assert events == []


def test_config_early_action_defaults_and_validation():
    import pytest

    from fusion_speech.config import SpeechConfig

    base = SpeechConfig()
    assert base.early_action_enabled is False
    assert base.early_action_min_chars == 8
    assert base.early_action_min_stability == 0.6
    with pytest.raises(ValueError):
        SpeechConfig(early_action_min_chars=-1)
    with pytest.raises(ValueError):
        SpeechConfig(early_action_min_stability=1.5)


def test_metrics_counts_early_actions():
    from fusion_speech.metrics import metrics

    assert hasattr(metrics, "early_action_total")
    before = metrics.early_action_total.snapshot().get((), 0.0)
    metrics.early_action_total.inc()
    assert metrics.early_action_total.snapshot().get((), 0.0) == before + 1
