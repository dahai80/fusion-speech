from __future__ import annotations

import os

# Regression guard: macOS system proxies (scutil, e.g. Clash) are honored by
# httpx via urllib.getproxies() and break all loopback traffic to fusion-mlx.
# start.sh must export a loopback NO_PROXY for the daemon; conftest.py sets
# the same for tests (asserted here too, since it is env plumbing).

_START_SH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "start.sh"))


def test_start_sh_exports_loopback_no_proxy():
    with open(_START_SH) as f:
        content = f.read()
    assert "export NO_PROXY=" in content
    assert "127.0.0.1" in content.split("export NO_PROXY=", 1)[1].splitlines()[0]
    assert "export no_proxy=" in content


def test_conftest_sets_loopback_no_proxy():
    path = os.path.join(os.path.dirname(_START_SH), "tests", "conftest.py")
    with open(path) as f:
        conftest = f.read()
    assert 'os.environ.setdefault("NO_PROXY"' in conftest
    assert "127.0.0.1,localhost" in conftest


def test_no_proxy_env_actually_bypasses_proxy():
    # Behavioral check: with NO_PROXY set, httpx must reach a local socket
    # directly even when a system proxy is configured. Bind a listener and
    # confirm the connection arrives (a proxy would fail/502 instead).
    import socket

    import httpx

    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]
    os.environ.setdefault("NO_PROXY", "127.0.0.1,localhost")
    os.environ.setdefault("no_proxy", "127.0.0.1,localhost")
    srv.settimeout(5)
    try:
        httpx.get(f"http://127.0.0.1:{port}/", timeout=2.0)
    except Exception:
        pass
    finally:
        try:
            conn, _ = srv.accept()
            peer_is_local = conn.getpeername()[0] == "127.0.0.1"
            conn.close()
        except OSError:
            peer_is_local = False
        srv.close()
    assert peer_is_local, "request did not reach local socket directly (proxy interference)"
