"""Gateway routing iron rule: all inference traffic via fusion-gateway :11432."""

from __future__ import annotations


def test_default_mlx_base_url_points_at_gateway(monkeypatch):
    for var in ("FUSION_MLX_URL", "FUSION_GATEWAY_URL", "FUSION_GATEWAY_BASE_URL"):
        monkeypatch.delenv(var, raising=False)
    from fusion_speech.config import SpeechConfig

    cfg = SpeechConfig()
    assert cfg.mlx_base_url == "http://127.0.0.1:11432/v1"


def test_gateway_env_override_honored(monkeypatch):
    monkeypatch.setenv("FUSION_GATEWAY_BASE_URL", "http://127.0.0.1:21432")
    monkeypatch.delenv("FUSION_MLX_URL", raising=False)
    from fusion_speech.config import SpeechConfig

    cfg = SpeechConfig()
    assert cfg.mlx_base_url == "http://127.0.0.1:21432/v1"


def test_direct_mlx_url_still_supported_but_warns(monkeypatch):
    import logging

    monkeypatch.setenv("FUSION_MLX_URL", "http://127.0.0.1:11434/v1")
    from fusion_speech.config import SpeechConfig

    records: list[logging.LogRecord] = []

    class _Catch(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record)

    logging.getLogger().addHandler(_Catch())
    try:
        cfg = SpeechConfig()
    finally:
        logging.getLogger().removeHandler(_Catch())
    assert cfg.mlx_base_url == "http://127.0.0.1:11434/v1"
    assert any("direct" in (r.getMessage().lower()) for r in records), (
        "direct fusion-mlx override must log a warning naming the gateway rule"
    )
