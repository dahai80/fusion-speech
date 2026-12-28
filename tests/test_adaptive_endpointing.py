from __future__ import annotations

import pytest

from fusion_speech.endpointing import AdaptiveEndpointer

pytestmark = pytest.mark.timeout(30)


class TestAdaptiveEndpointer:
    def test_sentence_final_punctuation_suggests_min(self):
        ep = AdaptiveEndpointer(base_ms=600, min_ms=250, max_ms=900)
        assert ep.suggest_ms("hello there.") == 250
        assert ep.suggest_ms("what time is it?") == 250
        assert ep.suggest_ms("watch out!") == 250
        assert ep.suggest_ms("今天天气不错。") == 250

    def test_trailing_continuation_punctuation_suggests_max(self):
        ep = AdaptiveEndpointer(base_ms=600, min_ms=250, max_ms=900)
        assert ep.suggest_ms("first of all,") == 900
        assert ep.suggest_ms("比如说，") == 900
        assert ep.suggest_ms("as follows:") == 900

    def test_trailing_conjunction_suggests_max(self):
        ep = AdaptiveEndpointer(base_ms=600, min_ms=250, max_ms=900)
        assert ep.suggest_ms("apples and") == 900
        assert ep.suggest_ms("I would go but") == 900
        assert ep.suggest_ms("苹果和") == 900
        assert ep.suggest_ms("然而") == 900

    def test_neutral_text_suggests_base(self):
        ep = AdaptiveEndpointer(base_ms=600, min_ms=250, max_ms=900)
        assert ep.suggest_ms("the quick brown fox") == 600
        assert ep.suggest_ms("") == 600

    def test_case_insensitive_conjunction(self):
        ep = AdaptiveEndpointer(base_ms=600, min_ms=250, max_ms=900)
        assert ep.suggest_ms("apples AND") == 900

    def test_internal_punctuation_ignored(self):
        # only the TAIL decides: a comma in the middle is not continuation
        ep = AdaptiveEndpointer(base_ms=600, min_ms=250, max_ms=900)
        assert ep.suggest_ms("first, second part") == 600

    def test_word_boundary_conjunction_not_substring(self):
        # "band" ends with "and" but is not a conjunction
        ep = AdaptiveEndpointer(base_ms=600, min_ms=250, max_ms=900)
        assert ep.suggest_ms("music band") == 600

    def test_vad_set_min_silence_ms_updates_threshold(self):
        from fusion_speech.vad import SileroVadEngine

        vad = SileroVadEngine(sample_rate=16000, model_path="/nonexistent/silero_vad.onnx")
        base = vad.min_silence_samples
        vad.set_min_silence_ms(250)
        assert vad.min_silence_samples == int(16000 * 250 / 1000)
        assert vad.min_silence_samples != base or base == int(16000 * 250 / 1000)
        vad.set_min_silence_ms(900)
        assert vad.min_silence_samples == int(16000 * 900 / 1000)

    def test_listener_applies_endpointing_on_partial(self, monkeypatch):
        # wiring: a partial text must reach the VAD threshold setter
        from fusion_speech.stt_stream import StreamingListener

        class _FakeVad:
            def __init__(self):
                self.calls: list[int] = []

            def set_min_silence_ms(self, ms: int) -> None:
                self.calls.append(ms)

        class _Cfg:
            sample_rate = 16000
            asr_adaptive_endpointing = True
            endpointing_min_ms = 250
            endpointing_max_ms = 900
            min_silence_ms = 600

        listener = StreamingListener.__new__(StreamingListener)
        listener.vad = _FakeVad()
        listener.config = _Cfg()
        listener._endpointer = AdaptiveEndpointer(base_ms=600, min_ms=250, max_ms=900)
        listener._apply_endpointing("I think that.")
        assert listener.vad.calls == [250]
        listener._apply_endpointing("I think that. and then")
        assert listener.vad.calls == [250, 900]

    def test_listener_disabled_keeps_base_threshold(self):
        from fusion_speech.stt_stream import StreamingListener

        class _FakeVad:
            def __init__(self):
                self.calls: list[int] = []

            def set_min_silence_ms(self, ms: int) -> None:
                self.calls.append(ms)

        class _Cfg:
            asr_adaptive_endpointing = False
            min_silence_ms = 600

        listener = StreamingListener.__new__(StreamingListener)
        listener.vad = _FakeVad()
        listener.config = _Cfg()
        listener._apply_endpointing("hello.")
        assert listener.vad.calls == []


class TestClassify:
    # FD-2b-1 evidence instrumentation: per-decision tail class must be
    # observable so rollout logs can split premature cuts into
    # tail-blind (fixable by semantics) vs tail-said-complete (not fixable).
    def test_classify_returns_class_and_ms(self):
        ep = AdaptiveEndpointer(base_ms=600, min_ms=250, max_ms=900)
        assert ep.classify("") == ("empty", 600)
        assert ep.classify("done.") == ("sentence_final", 250)
        assert ep.classify("first,") == ("continuation_punct", 900)
        assert ep.classify("and then") == ("conjunction", 900)
        assert ep.classify("hello") == ("bare", 600)

    def test_suggest_ms_matches_classify(self):
        ep = AdaptiveEndpointer(base_ms=600, min_ms=250, max_ms=900)
        for text in ("", "done.", "first,", "and then", "hello"):
            assert ep.suggest_ms(text) == ep.classify(text)[1]
