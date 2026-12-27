from __future__ import annotations

import logging
import time
from collections.abc import Callable

from .endpointing import _SENTENCE_FINAL

logger = logging.getLogger(__name__)

# Fast/slow dual brain, deterministic fast tier (#research full-duplex
# skydive 5.4): judge an in-flight ASR partial for execution readiness
# while the user is still talking, so the caller's slow brain (LLM) can
# start acting before the endpoint closes. Reuses the FD-2 tail classes
# so the two fast-path decisions never disagree: what the endpointer
# treats as likely-complete, the early-action gate treats as actionable.
# The optional scorer seam is where a learned state-prediction head
# plugs in later (AND-veto, default off keeps the tier fully
# deterministic).


class EarlyActionGate:
    def __init__(
        self,
        *,
        min_chars: int,
        min_stability: float,
        scorer: Callable[[str], float] | None = None,
    ):
        self.min_chars = max(0, int(min_chars))
        self.min_stability = min(1.0, max(0.0, float(min_stability)))
        self.scorer = scorer
        self._armed_epoch: object = _UNARMED

    def feed(self, partial: dict) -> dict | None:
        # One consumer call per interim partial (stt_stream interim loop).
        # One-shot per epoch: as the partial grows past the trigger the
        # gate must not refire on every tick; a new epoch re-arms it.
        text = (partial.get("text") or "").strip()
        if not self._ready(text, partial):
            return None
        epoch_id = partial.get("epoch_id")
        if epoch_id is None:
            epoch_id = partial.get("part_seq")
        if self._armed_epoch == epoch_id:
            return None
        self._armed_epoch = epoch_id
        event = {
            "event": "speech.early_action",
            "text": text,
            "stability": partial.get("stability"),
            "part_seq": partial.get("part_seq"),
            "ts": time.time(),
        }
        if partial.get("epoch_id") is not None:
            event["epoch_id"] = partial.get("epoch_id")
        logger.info(
            "early action fired part_seq=%s chars=%d stability=%s",
            partial.get("part_seq"),
            len(text),
            partial.get("stability"),
        )
        return event

    def _ready(self, text: str, partial: dict) -> bool:
        if len(text) < self.min_chars:
            return False
        if text[-1] not in _SENTENCE_FINAL:
            return False
        stability = partial.get("stability")
        if stability is not None and float(stability) < self.min_stability:
            return False
        if self.scorer is None:
            return True
        try:
            return float(self.scorer(text)) >= 0.5
        except Exception:
            # A broken head must degrade to the deterministic tier, never
            # take the stream down (fail-soft contract).
            logger.exception("early action scorer failed; treating as veto")
            return False


_UNARMED = object()
