---
doc_id: fusion-speech/changelog
product: fusion-speech
class: app
entry: service
doc_type: changelog
title: { zh: "变更日志", en: "Changelog" }
audience: engineer
status: draft
version: 0.1.12
updated: 2026-12-27
owner: "@dahai"
source_of_truth:
  - CHANGELOG.md
  - README.md
---

# Changelog

All notable changes to fusion-speech are documented here. The
milestone-by-milestone history (M1-M7, hardening passes) lives in README.md
("Status" section); this file tracks changes going forward in
Keep-a-Changelog format.

## [Unreleased]

### Added
- Early-action gate (Phase 2 fast tier): `EarlyActionGate` judges interim
  ASR partials for execution readiness (sentence-final tail, stability and
  length thresholds; optional scorer seam for a future learned head) and
  emits `speech.early_action` so the caller's planner can act before the
  endpoint closes. Config-gated (`FUSION_SPEECH_EARLY_ACTION`,
  `FUSION_SPEECH_EARLY_ACTION_MIN_CHARS`, `FUSION_SPEECH_EARLY_ACTION_MIN_STABILITY`,
  default off); Prometheus `early_action_total`.

## [0.1.12] - 2026-12-27

### Added
- TTS sentence prefetch (FD-1, PR #18): `SpeakPrefetcher` collects the next
  queued sentence's synthesis chunks during current playback — sentence
  boundaries no longer pay first-chunk synthesis latency. Prefetch is
  dropped on every queue-clear path (barge-in, tts_cancel, session stop);
  oversized/failed prefetches fall back to live synthesis.
- Adaptive ASR endpointing (FD-2, PR #19): `AdaptiveEndpointer` maps the
  partial-text tail to a suggested VAD silence threshold (sentence-final
  punctuation -> min, trailing commas/conjunctions EN word-level + CJK
  char/pair-level -> max, neutral -> base). Applied per interim partial via
  `SileroVadEngine.set_min_silence_ms()`; config-gated
  (`FUSION_SPEECH_ADAPTIVE_ENDPOINTING`, default on) with
  `endpointing_min_ms`/`endpointing_max_ms` knobs.

### Verified
- Real-load gate 6/6 green for the first time (2026-12-27): STT step now
  passes — fusion-mlx #2100 fixed upstream + local whisper snapshot
  processor-config repair. Suite: 271 passed, 7 skipped.

## [0.1.11] - 2026-12-26

### Added
- Full-duplex Phase 1 for the osagent duplex loop (closes #16), all
  interface-compatible additions:
  - Interim ASR hypotheses: `speech.asr_partial {text, stability, part_seq,
    ts_ms, epoch_id?}` while the user speaks. Opt-in via
    `FUSION_SPEECH_ASR_INTERIM_MS` (0 = off) — the fusion-mlx delegated
    endpoint is batch-only, so each partial re-transcribes the open segment.
  - Epoch tagging: `epoch_id` (u64) accepted by `speech.speak`,
    `speech.stop_tts`, `speech.start_listening`, and the WebSocket
    speak/tts_cancel frames; echoed on ASR/TTS events. Cancellation is
    epoch-scoped — a late cancel for an older epoch cannot kill audio of a
    newer epoch (`{stopped: false, epoch_mismatch: true}`).
  - Played-offset reconciliation: `speech.stop_tts` / tts_cancel now report
    `{played_ms, played_char_offset}` so the caller can truncate the
    assistant's spoken history. `played_ms` is exact (frames written to the
    output stream); `played_char_offset` is estimated at
    `FUSION_SPEECH_TTS_CHARS_PER_SEC` (default 14.0).

## [0.1.10] - 2026-12-26

### Added
- Pipeline latency clocks (full-duplex Phase 0, PR #14): `LatencyRecorder`
  with 5 stages (observation/transport/inference/dispatch/playback),
  `pipeline_stage_seconds` histogram, per-session JSONL via
  `FUSION_SPEECH_LATENCY_LOG_DIR` (opt-in, fail-soft).

### Fixed
- Loopback proxy bypass (PR #15): macOS system proxies (e.g. Clash on
  :7897) hijacked httpx loopback traffic to fusion-mlx (502/timeout while
  curl got 200) — `start.sh` and test conftest now force
  `NO_PROXY=127.0.0.1,localhost` (workaround for dahai80/fusion-core#76).
- `speech.transcribe` STT 404 fallback (PR #15): registry-listed models
  with uncached weights no longer fail the call — retries the next probed
  candidate, re-probing the audio lane once if the probed set is empty.
  Explicit model params never fall back.

### Known upstream blockers
- Real-load gate step 2 (STT) skipped citing fusion-mlx #2100 (mlx-audio
  empty text-token slice crash on English-only tokenizers).

## [0.1.9] - 2026-11-26

### Changed
- Cleared the ruff lint stockpile: 25 violations -> 0, all auto-fixes
  (PEP 585/604 typing modernization, redundant open modes) confined to
  `ci/validate_docs.py` (PR #13, closes #12; resolves #11).

## [0.1.8] - 2026-11-16

### Added
- Offline test CI (PR #10, fusion#2 CI retrofit): `tests` workflow running
  `ruff check` + `pytest` (no model load) with concurrency cancel grouped by
  ref, pip cache keyed on the manifest, and path filters so docs-only PRs
  skip tests. `docs` workflow gained the same concurrency guard.

### Fixed
- `test_f2_fail_closed_rejects_unverified_peer` handles the server closing
  before the client's write completes (Linux race): a reset/broken pipe is
  treated as the rejection, same as an immediate EOF.

## [0.1.7] - 2026-11-07

### Added
- Adopted the fusion docs-system v1.1 contract (grid position app x service):
  `docs/product-page.md`, `docs/get-started.md`, `docs/api-reference.md`,
  `docs/config-reference.md`, `docs/architecture.md`, `docs/troubleshooting.md`,
  `CHANGELOG.md`, 12-key frontmatter on in-scope markdown, and CI validation
  via `ci/validate_docs.py` gating markdown PRs (`.github/workflows/docs.yml`).

### Fixed
- `tests/test_wake_word.py::test_r2_download_off_loop` now skips with a cited
  reason when the optional `[audio]` extra is absent, instead of failing on the
  real openwakeword cold-import path (env precondition, not a code defect).
