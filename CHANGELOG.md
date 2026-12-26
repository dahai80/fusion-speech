---
doc_id: fusion-speech/changelog
product: fusion-speech
class: app
entry: service
doc_type: changelog
title: { zh: "变更日志", en: "Changelog" }
audience: engineer
status: draft
version: 0.1.10
updated: 2026-12-26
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
