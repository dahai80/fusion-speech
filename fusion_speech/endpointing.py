from __future__ import annotations

import logging
import re

logger = logging.getLogger(__name__)

# Freeze-Omni-style insight applied deterministically: end-of-turn confidence
# can be read off the ASR partial tail, no learned head needed. Sentence-final
# punctuation -> the utterance is likely complete -> short silence closes it.
# Trailing commas/colons/conjunctions -> the sentence is mid-thought -> hold
# the segment open longer so the VAD does not cut the user off mid-phrase.

_SENTENCE_FINAL = tuple(".!?。！？…")
_CONTINUATION_PUNCT = tuple(",;:、，；：")
_CONJUNCTIONS = (
    "and",
    "or",
    "but",
    "so",
    "then",
    "because",
    "which",
    "while",
    "when",
    "if",
    "that",
    "和",
    "或",
    "但是",
    "然而",
    "然后",
    "因为",
    "如果",
    "还有",
    "以及",
    "而且",
)


class AdaptiveEndpointer:
    # Pure mapping: ASR partial text -> suggested VAD silence threshold (ms).
    # Stateless: each partial is judged on its own tail, so a re-transcribe
    # that rewrites history cannot get stuck.
    def __init__(self, *, base_ms: int, min_ms: int, max_ms: int):
        self.base_ms = max(0, int(base_ms))
        self.min_ms = max(0, int(min_ms))
        self.max_ms = max(self.min_ms, int(max_ms))
        if self.min_ms > self.base_ms or self.base_ms > self.max_ms:
            logger.warning(
                "adaptive endpointing bounds unordered: min=%d base=%d max=%d (clamping to base)",
                self.min_ms,
                self.base_ms,
                self.max_ms,
            )
            self.min_ms = min(self.min_ms, self.base_ms)
            self.max_ms = max(self.max_ms, self.base_ms)

    def suggest_ms(self, partial_text: str) -> int:
        return self.classify(partial_text)[1]

    def classify(self, partial_text: str) -> tuple[str, int]:
        # FD-2b-1 evidence instrumentation: expose the tail class alongside
        # the decision so rollout logs can split premature cuts into
        # tail-blind (fixable by semantics) vs tail-said-complete (not
        # fixable by semantics — different problem).
        text = (partial_text or "").strip()
        if not text:
            return "empty", self.base_ms
        tail = text[-1]
        if tail in _SENTENCE_FINAL:
            return "sentence_final", self.min_ms
        if tail in _CONTINUATION_PUNCT:
            return "continuation_punct", self.max_ms
        # CJK has no spaces: a conjunction is a trailing char/char-pair, not a
        # whitespace-delimited word. Latin: check the last word whole.
        if text[-1] in _CONJUNCTIONS or text[-2:] in _CONJUNCTIONS:
            return "conjunction", self.max_ms
        last_word = re.split(r"[\s]+", text)[-1].lower()
        if last_word in _CONJUNCTIONS:
            return "conjunction", self.max_ms
        return "bare", self.base_ms
