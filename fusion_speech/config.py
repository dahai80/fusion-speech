from __future__ import annotations

import contextlib
import os
from dataclasses import dataclass, field
from pathlib import Path

from fusion_core import config as _core_config

logger = _core_config.logger

DEFAULT_PORT = 11465
DEFAULT_SOCKET_NAME = "fusion-speech.sock"
DEFAULT_SAMPLE_RATE = 16000
DEFAULT_CHANNELS = 1
# Multilingual whisper: tiny.en is English-only and emits empty text for
# non-English speech (observed 2026-12-31, Chinese session text='').
DEFAULT_STT_MODEL = "mlx-community--whisper-small-mlx"
DEFAULT_TTS_MODEL = "kokoro"
DEFAULT_TTS_VOICE = "af_heart"
# Empty = omit the language form field, letting the STT model auto-detect.
DEFAULT_LANGUAGE = ""
VAD_SPEECH_THRESHOLD = 0.3
CHUNK_MS = 300
DEFAULT_WAKE_WORD = "hey_jarvis"
DEFAULT_WAKE_THRESHOLD = 0.5
DEFAULT_WAKE_AUTO_LISTEN_S = 8.0
DEFAULT_WAKE_DEBOUNCE_S = 1.0
DEFAULT_WAKE_MODEL_DIR = "~/.fusion-speech/models/wakeword"
DEFAULT_WAKE_MODEL_URL = "https://github.com/dscripka/openWakeWord/releases/download/v0.5.1"
DEFAULT_TTS_BUFFER_S = 2.0
DEFAULT_WS_KEEPALIVE_S = 30.0
DEFAULT_WS_SUBSCRIBER_QUEUE = 64
DEFAULT_WAKE_CHUNK_SAMPLES = 1280
DEFAULT_PROBE_INTERVAL_S = 60.0
DEFAULT_WS_INGRESS = True
DEFAULT_WS_TOKEN = ""
DEFAULT_WS_MAX_FRAME_BYTES = 65536
DEFAULT_BARGE_IN = True
DEFAULT_REPROMPT_CONFIDENCE = 0.0
DEFAULT_TTS_QUEUE_MAX = 8
# Issue #16 gap 1: interim ASR partial emission interval. 0 = disabled (the
# fusion-mlx delegated endpoint is batch-only; a partial tick re-transcribes
# the open segment's buffer, so it is opt-in).
DEFAULT_ASR_INTERIM_MS = 0
# Phase 2 fast/slow dual brain: deterministic early-action gate on interim
# ASR partials (speech.early_action). Opt-in like adaptive endpointing.
DEFAULT_EARLY_ACTION_ENABLED = False
DEFAULT_EARLY_ACTION_MIN_CHARS = 8
DEFAULT_EARLY_ACTION_MIN_STABILITY = 0.6
# Issue #16 gap 3: nominal speaking rate used to estimate played_char_offset
# from played_ms (the bridge cannot map PCM frames back to source chars).
DEFAULT_TTS_CHARS_PER_SEC = 14.0
DEFAULT_AZURE_LANGUAGE = "en-US"
DEFAULT_AZURE_TTS_VOICE = "en-US-AriaNeural"
REQUIRED_SAMPLE_RATE = 16000
REQUIRED_CHANNELS = 1
REQUIRED_WAKE_CHUNK = 1280


def _env_int(key: str, default: int) -> int:
    # Thin alias over the fusion-core single-point resolver (issue #6): local
    # resolvers are forbidden (config-conventions §2) — cast/warn semantics
    # live in fusion_core.config only.
    return _core_config.get_env(key, default, cast=int)


def _env_float(key: str, default: float) -> float:
    return _core_config.get_env(key, default, cast=float)


def _env_bool(key: str, default: bool) -> bool:
    return _core_config.get_env(key, default, cast=bool)


def _env_str(key: str, default: str) -> str:
    return _core_config.get_env(key, default)


def _data_dir() -> Path:
    # service_data_dir honors FUSION_SPEECH_DATA_DIR; the explicit default
    # keeps the long-standing ~/.fusion-speech layout (state, socket, logs —
    # referenced by port-registry and docs) instead of the ~/.speech generic.
    # Short app name ("speech", not "fusion-speech") — the helper prepends
    # the prefix itself; passing the full name builds the banned doubled
    # concat pattern (config-conventions §2).
    return _core_config.service_data_dir("speech", default=Path.home() / ".fusion-speech")


def _resolve_mlx_base_url() -> str:
    # Gateway-first resolution (inference routing iron rule). Direct
    # fusion-mlx URLs via FUSION_MLX_URL are a dev-only override and log a
    # warning so the bypass is visible in logs.
    direct = os.environ.get("FUSION_MLX_URL", "")
    if direct:
        logger.warning(
            "FUSION_MLX_URL=%s set: direct fusion-mlx connection bypasses "
            "fusion-gateway (:11432) — inference routing iron rule violation, "
            "dev use only",
            direct,
        )
        return _core_config.default_mlx_base_url()
    base = _core_config.gateway_base_url().rstrip("/")
    return f"{base}/v1"


@dataclass
class SpeechConfig:
    port: int = field(default_factory=lambda: _core_config.service_port("speech", default=DEFAULT_PORT))
    socket_path: str = field(default_factory=lambda: _resolve_socket_path())
    sample_rate: int = field(default_factory=lambda: _env_int("FUSION_SPEECH_SAMPLE_RATE", DEFAULT_SAMPLE_RATE))
    channels: int = 1
    stt_model: str = field(default_factory=lambda: _env_str("FUSION_SPEECH_STT_MODEL", DEFAULT_STT_MODEL))
    tts_model: str = field(default_factory=lambda: _env_str("FUSION_SPEECH_TTS_MODEL", DEFAULT_TTS_MODEL))
    tts_voice: str = field(default_factory=lambda: _env_str("FUSION_SPEECH_TTS_VOICE", DEFAULT_TTS_VOICE))
    language: str = field(default_factory=lambda: _env_str("FUSION_SPEECH_LANGUAGE", DEFAULT_LANGUAGE))
    # Inference routing iron rule: all inference traffic goes through
    # fusion-gateway (:11432), never straight to fusion-mlx (:11434).
    # FUSION_MLX_URL remains as an explicit direct-connect dev override, with
    # a warning (fusion-core#80 flips the fusion-core default the same way).
    mlx_base_url: str = field(default_factory=lambda: _resolve_mlx_base_url())
    # Issue #6: single-point key resolution (fusion-core#31). client_key honors
    # the canonical client credential with the deprecated mlx-era names as
    # alias chain; dev missing key = "" + warning, prod profile = RuntimeError.
    mlx_api_key: str = field(default_factory=_core_config.client_key)
    vad_speech_threshold: float = field(
        default_factory=lambda: _env_float("FUSION_SPEECH_VAD_THRESHOLD", VAD_SPEECH_THRESHOLD)
    )
    chunk_ms: int = field(default_factory=lambda: _env_int("FUSION_SPEECH_CHUNK_MS", CHUNK_MS))
    wake_default_word: str = field(default_factory=lambda: _env_str("FUSION_SPEECH_WAKE_WORD", DEFAULT_WAKE_WORD))
    wake_threshold: float = field(
        default_factory=lambda: _env_float("FUSION_SPEECH_WAKE_THRESHOLD", DEFAULT_WAKE_THRESHOLD)
    )
    wake_auto_listen_s: float = field(
        default_factory=lambda: _env_float("FUSION_SPEECH_WAKE_AUTO_LISTEN_S", DEFAULT_WAKE_AUTO_LISTEN_S)
    )
    wake_debounce_s: float = field(
        default_factory=lambda: _env_float("FUSION_SPEECH_WAKE_DEBOUNCE_S", DEFAULT_WAKE_DEBOUNCE_S)
    )
    wake_model_dir: str = field(
        default_factory=lambda: os.path.expanduser(_env_str("FUSION_SPEECH_WAKE_MODEL_DIR", DEFAULT_WAKE_MODEL_DIR))
    )
    wake_model_url: str = field(
        default_factory=lambda: _env_str("FUSION_SPEECH_WAKE_MODEL_URL", DEFAULT_WAKE_MODEL_URL)
    )
    tts_playback_buffer_s: float = field(
        default_factory=lambda: _env_float("FUSION_SPEECH_TTS_BUFFER_S", DEFAULT_TTS_BUFFER_S)
    )
    ws_keepalive_s: float = field(
        default_factory=lambda: _env_float("FUSION_SPEECH_WS_KEEPALIVE_S", DEFAULT_WS_KEEPALIVE_S)
    )
    ws_subscriber_queue: int = field(
        default_factory=lambda: _env_int("FUSION_SPEECH_WS_SUBSCRIBER_QUEUE", DEFAULT_WS_SUBSCRIBER_QUEUE)
    )
    wake_chunk_samples: int = field(
        default_factory=lambda: _env_int("FUSION_SPEECH_WAKE_CHUNK_SAMPLES", DEFAULT_WAKE_CHUNK_SAMPLES)
    )
    probe_interval_s: float = field(
        default_factory=lambda: _env_float("FUSION_SPEECH_PROBE_INTERVAL_S", DEFAULT_PROBE_INTERVAL_S)
    )
    # M-A/M-B (issue #2): WS PCM ingress on /stream/audio. Token is optional —
    # the HTTP port is localhost-bound; multi-tenant auth stays upstream
    # (fusion-identity / control plane) per the issue's non-goals.
    ws_ingress_enabled: bool = field(default_factory=lambda: _env_bool("FUSION_SPEECH_WS_INGRESS", DEFAULT_WS_INGRESS))
    ws_ingress_token: str = field(default_factory=lambda: _env_str("FUSION_SPEECH_WS_TOKEN", DEFAULT_WS_TOKEN).strip())
    ws_max_frame_bytes: int = field(
        default_factory=lambda: _env_int("FUSION_SPEECH_WS_MAX_FRAME", DEFAULT_WS_MAX_FRAME_BYTES)
    )
    barge_in_enabled: bool = field(default_factory=lambda: _env_bool("FUSION_SPEECH_BARGE_IN", DEFAULT_BARGE_IN))
    reprompt_min_confidence: float = field(
        default_factory=lambda: _env_float("FUSION_SPEECH_REPROMPT_CONFIDENCE", DEFAULT_REPROMPT_CONFIDENCE)
    )
    # M-E (issue #3): bounded per-session FIFO of speak frames. A streaming
    # agent feeds TTS sentence by sentence; overflow drops the OLDEST queued
    # sentence (the tail is the newest, most relevant one) and emits
    # speech.queue_overflow so downstream can decide to skip.
    tts_queue_max: int = field(default_factory=lambda: _env_int("FUSION_SPEECH_TTS_QUEUE_MAX", DEFAULT_TTS_QUEUE_MAX))
    # Issue #16 gap 1: interim ASR partials (speech.asr_partial). 0 = off.
    asr_interim_ms: int = field(
        default_factory=lambda: _env_int("FUSION_SPEECH_ASR_INTERIM_MS", DEFAULT_ASR_INTERIM_MS)
    )
    # Phase 2 fast tier: fire speech.early_action on an execution-ready
    # interim partial (sentence-final tail, stable, long enough) so the
    # caller's slow brain can start acting before the endpoint closes.
    # Requires asr_interim_ms > 0 to have partials to judge at all.
    early_action_enabled: bool = field(
        default_factory=lambda: _env_bool("FUSION_SPEECH_EARLY_ACTION", DEFAULT_EARLY_ACTION_ENABLED)
    )
    early_action_min_chars: int = field(
        default_factory=lambda: _env_int("FUSION_SPEECH_EARLY_ACTION_MIN_CHARS", DEFAULT_EARLY_ACTION_MIN_CHARS)
    )
    early_action_min_stability: float = field(
        default_factory=lambda: _env_float(
            "FUSION_SPEECH_EARLY_ACTION_MIN_STABILITY", DEFAULT_EARLY_ACTION_MIN_STABILITY
        )
    )
    # FD-2: deterministic adaptive endpointing. The streaming listener
    # retunes the VAD close threshold per ASR partial tail: sentence-final
    # punctuation closes after endpointing_min_ms of silence, mid-thought
    # tails (commas/conjunctions) hold up to endpointing_max_ms. 0 ms values
    # fall back to min_silence_ms at runtime; the feature switch allows a
    # config-only rollback to the fixed threshold.
    asr_adaptive_endpointing: bool = field(
        default_factory=lambda: _env_bool("FUSION_SPEECH_ADAPTIVE_ENDPOINTING", True)
    )
    endpointing_min_ms: int = field(default_factory=lambda: _env_int("FUSION_SPEECH_ENDPOINTING_MIN_MS", 250))
    endpointing_max_ms: int = field(default_factory=lambda: _env_int("FUSION_SPEECH_ENDPOINTING_MAX_MS", 900))
    # Issue #16 gap 3: nominal chars/sec for played_char_offset estimation.
    tts_chars_per_sec: float = field(
        default_factory=lambda: _env_float("FUSION_SPEECH_TTS_CHARS_PER_SEC", DEFAULT_TTS_CHARS_PER_SEC)
    )
    tts_output_device: str = field(default_factory=lambda: _env_str("FUSION_SPEECH_TTS_OUTPUT_DEVICE", ""))
    # Issue #4: Azure AI Speech cloud engines. Empty key/region keeps azure
    # unregistered (fail-soft — local engine stays the default); real values
    # come from fusion-identity issuance, never a committed .env.
    azure_key: str = field(default_factory=lambda: _env_str("FUSION_SPEECH_AZURE_KEY", "").strip())
    azure_region: str = field(default_factory=lambda: _env_str("FUSION_SPEECH_AZURE_REGION", "").strip())
    azure_language: str = field(
        default_factory=lambda: _env_str("FUSION_SPEECH_AZURE_LANGUAGE", DEFAULT_AZURE_LANGUAGE)
    )
    # Comma-separated LID candidates (e.g. "ar-EG,ar-SA,en-US"). Non-empty
    # enables language ID — the exam pipeline's dialect flag depends on it.
    azure_stt_languages: str = field(default_factory=lambda: _env_str("FUSION_SPEECH_AZURE_STT_LANGUAGES", "").strip())
    azure_tts_voice: str = field(
        default_factory=lambda: _env_str("FUSION_SPEECH_AZURE_TTS_VOICE", DEFAULT_AZURE_TTS_VOICE)
    )
    log_level: str = field(default_factory=lambda: _env_str("FUSION_SPEECH_LOG_LEVEL", "INFO").upper())
    # Pipeline latency clocks (full-duplex Phase 0): per-session JSONL dir.
    # Empty = disabled (Prometheus histogram still on). Fail-soft on write.
    latency_log_dir: str = field(default_factory=lambda: _env_str("FUSION_SPEECH_LATENCY_LOG_DIR", "").strip())
    log_dir: str = field(
        default_factory=lambda: os.environ.get("FUSION_SPEECH_LOG_DIR", "").strip() or str(_data_dir() / "logs")
    )

    def __post_init__(self) -> None:
        # E4: fail-loud validation. Audio pipeline (Silero VAD + openwakeword)
        # hard-contracts 16k mono + 1280-sample (80ms) wake frames. A non-16000
        # sample_rate or non-mono channels silently corrupts detection; raise so
        # startup fails instead of running broken. Other fields bound-checked to
        # catch bad env values early (negative buffers, out-of-range thresholds).
        if self.sample_rate != REQUIRED_SAMPLE_RATE:
            raise ValueError(
                f"sample_rate must be {REQUIRED_SAMPLE_RATE} (VAD/wake/openwakeword contract), got {self.sample_rate}"
            )
        if self.channels != REQUIRED_CHANNELS:
            raise ValueError(f"channels must be {REQUIRED_CHANNELS} (mono pipeline), got {self.channels}")
        if not 0 < self.wake_threshold <= 1:
            raise ValueError(f"wake_threshold must be in (0, 1], got {self.wake_threshold}")
        if self.wake_auto_listen_s <= 0:
            raise ValueError(f"wake_auto_listen_s must be > 0, got {self.wake_auto_listen_s}")
        if self.wake_debounce_s < 0:
            raise ValueError(f"wake_debounce_s must be >= 0, got {self.wake_debounce_s}")
        if not 0 < self.vad_speech_threshold < 1:
            raise ValueError(f"vad_speech_threshold must be in (0, 1), got {self.vad_speech_threshold}")
        if not 0 < self.tts_playback_buffer_s <= 10:
            raise ValueError(f"tts_playback_buffer_s must be in (0, 10], got {self.tts_playback_buffer_s}")
        if self.chunk_ms <= 0:
            raise ValueError(f"chunk_ms must be > 0, got {self.chunk_ms}")
        if not 0 <= self.port <= 65535:
            raise ValueError(f"port must be in [0, 65535] (0 = ephemeral), got {self.port}")
        if self.wake_chunk_samples != REQUIRED_WAKE_CHUNK:
            raise ValueError(
                f"wake_chunk_samples must be {REQUIRED_WAKE_CHUNK} (openwakeword 80ms frame contract), got {self.wake_chunk_samples}"
            )
        if self.ws_keepalive_s <= 0:
            raise ValueError(f"ws_keepalive_s must be > 0, got {self.ws_keepalive_s}")
        if self.ws_subscriber_queue <= 0:
            raise ValueError(f"ws_subscriber_queue must be > 0, got {self.ws_subscriber_queue}")
        if self.probe_interval_s <= 0:
            raise ValueError(f"probe_interval_s must be > 0, got {self.probe_interval_s}")
        if self.ws_max_frame_bytes <= 0:
            raise ValueError(f"ws_max_frame_bytes must be > 0, got {self.ws_max_frame_bytes}")
        if self.asr_interim_ms < 0:
            raise ValueError(f"asr_interim_ms must be >= 0, got {self.asr_interim_ms}")
        if self.early_action_min_chars < 0:
            raise ValueError(f"early_action_min_chars must be >= 0, got {self.early_action_min_chars}")
        if not 0 <= self.early_action_min_stability <= 1:
            raise ValueError(f"early_action_min_stability must be in [0, 1], got {self.early_action_min_stability}")
        if self.endpointing_min_ms < 0 or self.endpointing_max_ms < self.endpointing_min_ms:
            raise ValueError(f"endpointing bounds invalid: min={self.endpointing_min_ms} max={self.endpointing_max_ms}")
        if self.tts_chars_per_sec <= 0:
            raise ValueError(f"tts_chars_per_sec must be > 0, got {self.tts_chars_per_sec}")
        if not 0 <= self.reprompt_min_confidence <= 1:
            raise ValueError(
                f"reprompt_min_confidence must be in [0, 1] (0 = disabled), got {self.reprompt_min_confidence}"
            )
        if self.tts_queue_max <= 0:
            raise ValueError(f"tts_queue_max must be > 0, got {self.tts_queue_max}")


def _resolve_socket_path() -> str:
    # FUSION_SOCKET_DIR override wins (tests isolate via tmp dirs); default
    # derives from the single-point service_data_dir (issue #6).
    socket_dir = os.environ.get("FUSION_SOCKET_DIR", "").strip()
    if not socket_dir:
        socket_dir = str(_data_dir() / "run")
    socket_dir = os.path.expanduser(socket_dir)
    os.makedirs(socket_dir, mode=0o700, exist_ok=True)
    with contextlib.suppress(OSError):
        os.chmod(socket_dir, 0o700)
    logger.info("config: socket dir=%s", socket_dir)
    return os.path.join(socket_dir, DEFAULT_SOCKET_NAME)


def load_config() -> SpeechConfig:
    cfg = SpeechConfig()
    os.makedirs(cfg.log_dir, exist_ok=True)
    logger.info(
        "config loaded port=%d socket=%s sample_rate=%d stt=%s tts=%s/%s mlx=%s wake=%s/%.2f",
        cfg.port,
        cfg.socket_path,
        cfg.sample_rate,
        cfg.stt_model,
        cfg.tts_model,
        cfg.tts_voice,
        cfg.mlx_base_url,
        cfg.wake_default_word,
        cfg.wake_threshold,
    )
    return cfg
