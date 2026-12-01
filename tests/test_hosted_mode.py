"""Testes abrangentes para o modo hospedado (NOTESID_HOSTED=1) e segurança."""

from __future__ import annotations

import io
import json
import time
from pathlib import Path

import pytest
import soundfile as sf
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from guitar_string_identifier.profiles.schema import GuitarProfile
from guitar_string_identifier.profiles.store import ClientProfileStore, validate_client_profile
from guitar_string_identifier.synth.stiff_string import SynthParams, synthesize_stiff_string
from guitar_string_identifier.web.app import create_app
from guitar_string_identifier.web.hosted import (
    SESSION_COOKIE_NAME,
    HostedConfig,
    create_session_token,
)


def _make_hosted_config(**overrides) -> HostedConfig:
    defaults = dict(
        hosted=True,
        port=10000,
        password="segredo-teste-123",
        allow_open=False,
        secret="chave-hmac-fixa-para-testes-unitarios",
        cookie_secure=True,
        session_ttl_sec=3600,
        max_ws_connections=4,
        max_ws_duration_sec=60,
        max_ws_message_bytes=262_144,
        max_upload_bytes=512_000,
        max_profile_bytes=65_536,
        login_max_attempts=3,
        login_window_sec=60,
        login_backoff_base_sec=0.0,
        trust_proxy_headers=True,
    )
    defaults.update(overrides)
    return HostedConfig(**defaults)


def _make_wav_bytes(f0: float = 261.63, b_val: float = 3.5e-5, sr: int = 48000) -> bytes:
    audio = synthesize_stiff_string(
        SynthParams(f0=f0, b_coeff=b_val, sr=sr, duration=0.8, seed=42)
    )
    buf = io.BytesIO()
    sf.write(buf, audio, sr, format="WAV")
    return buf.getvalue()


def test_hosted_refuses_to_start_without_password(tmp_path: Path):
    cfg = HostedConfig(hosted=True, password=None, allow_open=False)
    with pytest.raises(RuntimeError, match="NOTESID_PASSWORD"):
        create_app(profiles_dir=tmp_path, hosted_config=cfg)


def test_hosted_allows_open_only_when_explicit(tmp_path: Path):
    cfg = HostedConfig(hosted=True, password=None, allow_open=True)
    app = create_app(profiles_dir=tmp_path, hosted_config=cfg)
    client = TestClient(app, base_url="https://testserver")
    resp = client.get("/api/mode")
    assert resp.status_code == 200
    assert resp.json()["hosted"] is True
    assert resp.json()["auth_enabled"] is False


def test_healthz_unauthenticated_and_security_headers(tmp_path: Path):
    app = create_app(profiles_dir=tmp_path, hosted_config=_make_hosted_config())
    client = TestClient(app, base_url="https://testserver")

    resp = client.get("/healthz")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}
    assert resp.headers["x-content-type-options"] == "nosniff"
    assert resp.headers["referrer-policy"] == "no-referrer"
    assert "microphone=(self)" in resp.headers["permissions-policy"]


def test_auth_gate_http_and_websocket(tmp_path: Path):
    cfg = _make_hosted_config()
    app = create_app(profiles_dir=tmp_path, hosted_config=cfg)
    client = TestClient(app, base_url="https://testserver")

    # Sem cookie: / redireciona para /login, API retorna 401, static app.js retorna 401
    r_root = client.get("/", follow_redirects=False)
    assert r_root.status_code == 303
    assert r_root.headers["location"] == "/login"
    assert client.get("/api/mode").status_code == 401
    assert client.get("/api/profiles").status_code == 401
    assert client.get("/static/app.js").status_code == 401
    assert client.get("/login").status_code == 200
    assert client.get("/static/login.css").status_code == 200

    # WebSocket sem cookie deve ser recusado
    with pytest.raises(WebSocketDisconnect) as exc_info, client.websocket_connect("/ws/live"):
        pass
    assert exc_info.value.code == 4401

    # Login com senha válida emite cookie HttpOnly, Secure, SameSite=Lax
    r_login = client.post(
        "/login",
        data={"password": "segredo-teste-123"},
        follow_redirects=False,
    )
    assert r_login.status_code == 303
    set_cookie = r_login.headers.get("set-cookie", "").lower()
    assert SESSION_COOKIE_NAME in set_cookie
    assert "httponly" in set_cookie
    assert "secure" in set_cookie
    assert "samesite=lax" in set_cookie

    # Com cookie (HTTPS/WSS): rotas e WebSocket funcionam
    assert client.get("/api/mode").status_code == 200
    assert client.get("/static/app.js").status_code == 200
    cookie_val = client.cookies.get(SESSION_COOKIE_NAME)
    with client.websocket_connect(
        "wss://testserver/ws/live",
        headers={"cookie": f"{SESSION_COOKIE_NAME}={cookie_val}"},
    ) as ws:
        ws.send_json({"type": "config", "sample_rate": 48000, "profile": "egfxset"})
        msg1 = ws.receive_json()
        msg2 = ws.receive_json()
        assert {msg1["type"], msg2["type"]} == {"ready", "status"}


def test_login_rate_limiting(tmp_path: Path):
    cfg = _make_hosted_config(login_max_attempts=3, login_backoff_base_sec=0.0)
    app = create_app(profiles_dir=tmp_path, hosted_config=cfg)
    client = TestClient(app, base_url="https://testserver")

    for _ in range(3):
        r = client.post(
            "/login", data={"password": "errada"}, headers={"Accept": "application/json"}
        )
        assert r.status_code == 401

    # 4a tentativa na mesma janela deve retornar 429
    r_blocked = client.post(
        "/login", data={"password": "errada"}, headers={"Accept": "application/json"}
    )
    assert r_blocked.status_code == 429
    assert "Retry-After" in r_blocked.headers


def test_hosted_profile_write_endpoints_return_403(tmp_path: Path):
    cfg = _make_hosted_config()
    app = create_app(profiles_dir=tmp_path, hosted_config=cfg)
    client = TestClient(app, base_url="https://testserver")
    client.cookies.set(SESSION_COOKIE_NAME, create_session_token(cfg.secret))

    prof = GuitarProfile(name="user_guitar").model_dump(mode="json")
    assert client.post("/api/profiles", json=prof).status_code == 403
    assert client.put("/api/profiles/user_guitar", json=prof).status_code == 403
    assert client.post("/api/profiles/egfxset/activate").status_code == 403
    r_dup = client.post("/api/profiles/egfxset/duplicate", json={"new_name": "copia"})
    assert r_dup.status_code == 403
    r_ren = client.post("/api/profiles/egfxset/rename", json={"new_name": "outro"})
    assert r_ren.status_code == 403
    assert client.delete("/api/profiles/egfxset").status_code == 403

    # Dataset também bloqueado em modo hospedado
    r_ds = client.post("/api/analyze/dataset", json={"rel_path": "Clean/Bridge/2-1.wav"})
    assert r_ds.status_code == 403
    ds_list = client.get("/api/dataset/files").json()
    assert ds_list["available"] is False
    assert ds_list["files"] == []

    # ClientProfileStore diretamente também recusa escrita
    cstore = ClientProfileStore(tmp_path)
    assert cstore.is_read_only is True
    with pytest.raises(PermissionError):
        cstore.save(GuitarProfile(name="x"))


def test_two_clients_with_different_profiles_are_isolated(tmp_path: Path):
    cfg = _make_hosted_config()
    app = create_app(profiles_dir=tmp_path, hosted_config=cfg)
    client = TestClient(app, base_url="https://testserver")
    client.cookies.set(SESSION_COOKIE_NAME, create_session_token(cfg.secret))

    # Perfil A: calibrado favorecendo Corda 2 (B0 baixo ~3.4e-5)
    prof_a = GuitarProfile(name="guitarra_a")
    prof_a.calibration.b0_by_string = {
        1: 1.5e-5,
        2: 3.1e-5,
        3: 1.1e-4,
        4: 6.0e-5,
        5: 7.5e-5,
        6: 1.4e-4,
    }
    # Perfil B: afinação Drop D (corda 6 = D2) e nome diferente
    prof_b = GuitarProfile(name="guitarra_b")
    prof_b.instrument.tuning[6] = "D2"
    prof_b.calibration.b0_by_string = {
        1: 8.0e-5,
        2: 9.0e-5,
        3: 2.0e-4,
        4: 1.5e-4,
        5: 1.8e-4,
        6: 2.5e-4,
    }

    wav_bytes = _make_wav_bytes(f0=261.63, b_val=3.5e-5)

    # Snapshot de arquivos em tmp_path antes da análise
    files_before = sorted(p.name for p in tmp_path.iterdir())

    r_a = client.post(
        "/api/analyze/upload",
        files={"file": ("nota_a.wav", wav_bytes, "audio/wav")},
        data={"profile": "guitarra_a", "profile_json": json.dumps(prof_a.model_dump(mode="json"))},
    )
    r_b = client.post(
        "/api/analyze/upload",
        files={"file": ("nota_b.wav", wav_bytes, "audio/wav")},
        data={"profile": "guitarra_b", "profile_json": json.dumps(prof_b.model_dump(mode="json"))},
    )
    assert r_a.status_code == 200
    assert r_b.status_code == 200

    # Verifica que cada cliente recebeu predição baseada em seu próprio perfil
    cands_a = {(c["string"], c["fret"]): c["expected_b"] for c in r_a.json()["candidates"]}
    cands_b = {(c["string"], c["fret"]): c["expected_b"] for c in r_b.json()["candidates"]}
    assert cands_a[(2, 1)] != cands_b[(2, 1)]

    # Dois WebSockets simultâneos com perfis diferentes também ficam isolados
    with (
        client.websocket_connect("/ws/live") as ws1,
        client.websocket_connect("/ws/live") as ws2,
    ):
        ws1.send_json(
            {"type": "config", "sample_rate": 48000, "profile_data": prof_a.model_dump(mode="json")}
        )
        ws2.send_json(
            {"type": "config", "sample_rate": 48000, "profile_data": prof_b.model_dump(mode="json")}
        )
        r1 = ws1.receive_json()
        ws1.receive_json()
        r2 = ws2.receive_json()
        ws2.receive_json()
        assert r1["profile"] == "guitarra_a"
        assert r2["profile"] == "guitarra_b"

    # Nenhum arquivo de áudio ou perfil foi gravado em disco
    files_after = sorted(p.name for p in tmp_path.iterdir())
    assert files_after == files_before


def test_limits_ws_connections_duration_message_and_upload(tmp_path: Path):
    # 1. Limite de upload (413)
    cfg = _make_hosted_config(
        max_upload_bytes=1024,
        max_ws_connections=1,
        max_ws_message_bytes=1024,
        max_ws_duration_sec=5,
    )
    app = create_app(profiles_dir=tmp_path, hosted_config=cfg)
    client = TestClient(app, base_url="https://testserver")
    client.cookies.set(SESSION_COOKIE_NAME, create_session_token(cfg.secret))

    r_big = client.post(
        "/api/analyze/upload",
        files={"file": ("grande.wav", b"0" * 2048, "audio/wav")},
    )
    assert r_big.status_code == 413

    # 2. Limite de conexões WebSocket simultâneas (max=1)
    with client.websocket_connect("/ws/live") as ws1:
        ws1.send_json({"type": "config", "sample_rate": 48000})
        ws1.receive_json()
        ws1.receive_json()

        with client.websocket_connect("/ws/live") as ws2:
            err_msg = ws2.receive_json()
            assert err_msg["type"] == "error"
            assert "Limite de conexões" in err_msg["message"]

    # 3. Limite de tamanho de mensagem WebSocket
    with client.websocket_connect("/ws/live") as ws:
        ws.send_bytes(b"\x00" * 2048)
        err_msg = ws.receive_json()
        assert err_msg["type"] == "error"
        assert "limite máximo" in err_msg["message"]

    # 4. Limite de duração máxima da conexão WebSocket
    cfg_short = _make_hosted_config(max_ws_duration_sec=1)
    app_short = create_app(profiles_dir=tmp_path, hosted_config=cfg_short)
    c_short = TestClient(app_short, base_url="https://testserver")
    c_short.cookies.set(SESSION_COOKIE_NAME, create_session_token(cfg_short.secret))
    with c_short.websocket_connect("/ws/live") as ws:
        t0 = time.monotonic()
        msg = ws.receive_json()
        elapsed = time.monotonic() - t0
        assert msg["type"] == "error"
        assert "Tempo máximo" in msg["message"]
        assert elapsed >= 0.9

    # 5. Limite de tamanho de perfil JSON
    with pytest.raises(ValueError, match="tamanho máximo"):
        validate_client_profile({"name": "x", "description": "a" * 5000}, max_bytes=1024)


def test_calibration_and_autotune_apply_do_not_write_to_disk_in_hosted_mode(tmp_path: Path):
    cfg = _make_hosted_config()
    app = create_app(profiles_dir=tmp_path, hosted_config=cfg)
    client = TestClient(app, base_url="https://testserver")
    client.cookies.set(SESSION_COOKIE_NAME, create_session_token(cfg.secret))

    files_before = sorted(p.name for p in tmp_path.iterdir())

    # Calibração apply devolve perfil sem salvar no servidor
    cal_resp = client.post(
        "/api/calibration/apply",
        json={
            "profile": "minha_strato",
            "profile_data": GuitarProfile(name="minha_strato").model_dump(mode="json"),
            "samples": [
                {
                    "string": 2,
                    "fret": 0,
                    "accepted": True,
                    "f0": 246.94,
                    "b_measured": 3.2e-5,
                    "b0_implied": 3.2e-5,
                    "residual_cents": 1.1,
                    "n_partials": 6,
                }
            ],
        },
    )
    assert cal_resp.status_code == 200
    body = cal_resp.json()
    assert body["saved_on_server"] is False
    assert body["profile"]["name"] == "minha_strato"

    # Auto Tuning apply também devolve perfil sem salvar no servidor
    strato_dump = GuitarProfile(name="minha_strato").model_dump(mode="json")
    sess = client.post(
        "/api/autotune/session",
        json={"mode": "live", "profile_data": strato_dump},
    ).json()
    apply_resp = client.post(
        f"/api/autotune/session/{sess['session_id']}/apply",
        json={"action": "save_as_new", "new_name": "minha_strato_at"},
    )
    assert apply_resp.status_code == 200
    assert apply_resp.json()["saved_on_server"] is False
    assert apply_resp.json()["profile"]["name"] == "minha_strato_at"

    # Nada gravado em disco
    assert sorted(p.name for p in tmp_path.iterdir()) == files_before
