"""Backend FastAPI (REST + WebSocket) para o Identificador de Corda e Casa."""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import math
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Any, Literal

import numpy as np
import soundfile as sf
import uvicorn
from fastapi import (
    FastAPI,
    File,
    Form,
    HTTPException,
    Request,
    Response,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from guitar_string_identifier.autotune.device_probe import DeviceProbe
from guitar_string_identifier.autotune.session import AutoTuneProposal, AutoTuneSession
from guitar_string_identifier.calibration.calibrator import (
    CalibrationSampleResult,
    GuitarCalibrator,
)
from guitar_string_identifier.core.music import (
    freq_to_cents,
    midi_to_hz,
    string_fret_to_midi,
    string_fret_to_note,
)
from guitar_string_identifier.core.pipeline import GuitarIdentifierPipeline
from guitar_string_identifier.core.types import Note, Result
from guitar_string_identifier.profiles.schema import GuitarProfile
from guitar_string_identifier.profiles.store import (
    AbstractProfileStore,
    ClientProfileStore,
    DiskProfileStore,
    validate_client_profile,
)
from guitar_string_identifier.sources.dataset_source import (
    EGFxSetLabelProvider,
    list_egfxset_files,
)
from guitar_string_identifier.sources.file_source import FileAudioSource
from guitar_string_identifier.web.hosted import (
    SESSION_COOKIE_NAME,
    HostedConfig,
    LoginRateLimiter,
    WSConnectionLimiter,
    create_session_token,
    verify_password,
    verify_session_token,
)
from guitar_string_identifier.web.tls import ensure_self_signed_cert

STATIC_DIR = Path(__file__).parent / "static"


class RenameRequest(BaseModel):
    """Corpo de requisição para renomear ou duplicar um perfil."""

    new_name: str


class DatasetAnalyzeRequest(BaseModel):
    """Corpo de requisição para analisar um arquivo local do dataset EGFxSet."""

    rel_path: str
    profile: str | None = None


class CalibrationApplySample(BaseModel):
    """Amostra individual já medida enviada para consolidação na calibração."""

    string: int
    fret: int
    accepted: bool
    reason: str = "Aceita."
    f0: float | None = None
    b_measured: float | None = None
    b0_implied: float | None = None
    residual_cents: float = 0.0
    n_partials: int = 0
    decay_mean_db_s: float | None = None
    centroid_ratio: float | None = None


class CalibrationApplyRequest(BaseModel):
    """Requisição para consolidar e salvar a calibração no perfil selecionado."""

    profile: str | None = None
    profile_data: dict[str, Any] | None = None
    samples: list[CalibrationApplySample]
    notes_label: str = "Calibração guiada via interface web."


class CalibrationPlanRequest(BaseModel):
    """Requisição opcional com perfil do cliente para montar plano de calibração."""

    profile: str | None = None
    profile_data: dict[str, Any] | None = None


class CalibrationPcmRequest(BaseModel):
    """Requisição com bloco PCM em memória para medir uma nota de calibração."""

    profile: str | None = None
    profile_data: dict[str, Any] | None = None
    string: int
    fret: int
    sample_rate: int
    samples: list[float]


class AutoTuneCreateRequest(BaseModel):
    """Parâmetros iniciais para abrir uma sessão do assistente Auto Tuning."""

    mode: Literal["live", "dataset"] = "live"
    profile: str | None = None
    profile_data: dict[str, Any] | None = None


class DeviceRankRequest(BaseModel):
    """Lista de dispositivos de entrada do navegador para ordenação heurística."""

    devices: list[dict[str, str]]


class AutoTuneDeviceRequest(BaseModel):
    """Dados da placa, taxa real, canal e latência medidos na Etapa 1 do Auto Tuning."""

    device_name: str | None = None
    sample_rate: int = 48000
    channel: int = 0
    base_latency_sec: float | None = None


class AutoTuneSilenceRequest(BaseModel):
    """Áudio de silêncio (~2 s) enviado na Etapa 2 para piso de ruído e ronco 50/60 Hz."""

    sample_rate: int = 48000
    samples: list[float]


class AutoTuneLevelRequest(BaseModel):
    """Áudio de nota forte enviado na Etapa 3 para checagem de nível e clipping."""

    samples: list[float]


class AutoTuneTuningRequest(BaseModel):
    """Áudio de uma corda solta enviado na Etapa 4 para detecção de afinação."""

    string: int
    sample_rate: int = 48000
    samples: list[float]


class AutoTuneCalibrationRequest(BaseModel):
    """Áudio de uma nota `(corda, casa)` enviado na Etapa 5 do Auto Tuning."""

    string: int
    fret: int
    sample_rate: int = 48000
    samples: list[float]


class AutoTuneDatasetRequest(BaseModel):
    """Configuração do Auto Tuning offline restrito às casas de calibração do dataset."""

    cal_frets: list[int] = [0, 12]
    pickup: str | None = None
    target_error_rate: float = 0.10


class AutoTuneApplyRequest(BaseModel):
    """Confirmação explícita do usuário para aplicar a proposta ou salvar novo perfil."""

    action: Literal["apply_active", "save_as_new"] = "apply_active"
    new_name: str | None = None


def _serialize_proposal(prop: AutoTuneProposal) -> dict[str, Any]:
    return {
        "session_id": prop.session_id,
        "mode": prop.mode,
        "base_profile_name": prop.base_profile_name,
        "step_statuses": prop.step_statuses,
        "warnings": prop.warnings,
        "changes": [
            {
                "param": c.param,
                "label": c.label,
                "current_value": c.current_value,
                "proposed_value": c.proposed_value,
                "mode": c.mode,
                "how_obtained": c.how_obtained,
            }
            for c in prop.changes
        ],
        "proposed_profile": prop.proposed_profile.model_dump(mode="json"),
    }


def _serialize_result(result: Result) -> dict[str, Any]:
    """Converte Result em dicionário JSON amigável para o frontend."""
    feats = result.features
    partials_json = []
    if feats and feats.get("partials"):
        for p in feats.get("partials"):
            partials_json.append(
                {
                    "n": p.n,
                    "ideal_freq": round(p.ideal_freq, 2),
                    "measured_freq": round(p.measured_freq, 2),
                    "magnitude_db": round(p.magnitude_db, 2),
                    "deviation_cents": round(p.deviation_cents, 2),
                    "decay_rate": p.decay_rate,
                }
            )

    candidates_json = [
        {
            "string": c.string,
            "fret": c.fret,
            "note": c.note,
            "expected_f0": round(c.expected_f0, 2),
            "score": round(c.score, 4),
            "distance": round(c.distance, 3) if math.isfinite(c.distance) else None,
            "expected_b": c.expected_b,
        }
        for c in result.candidates
    ]

    label_json = None
    comparison = {
        "has_label": False,
        "status": "no_label",
        "string_match": None,
        "fret_match": None,
        "note_match": None,
    }
    if result.label is not None:
        lbl = result.label
        label_json = {
            "string": lbl.string,
            "fret": lbl.fret,
            "note": lbl.note,
            "pickup": lbl.pickup,
            "effect": lbl.effect,
        }
        s_ok = result.string == lbl.string
        f_ok = result.fret == lbl.fret
        n_ok = result.note == lbl.note
        if result.indeterminate:
            status = "indeterminate"
        elif s_ok and f_ok:
            status = "correct"
        else:
            status = "wrong"
        comparison = {
            "has_label": True,
            "status": status,
            "string_match": s_ok,
            "fret_match": f_ok,
            "note_match": n_ok,
        }

    b_res = feats.get("B_residual_cents") if feats else None
    return {
        "string": result.string,
        "fret": result.fret,
        "note": result.note,
        "f0": round(result.f0, 2) if result.f0 else None,
        "confidence": round(result.confidence, 4),
        "indeterminate": result.indeterminate,
        "input_warning": result.input_warning,
        "provisional": result.provisional,
        "candidates": candidates_json,
        "label": label_json,
        "comparison": comparison,
        "features": {
            "B": feats.get("B") if feats else None,
            "B_std": (
                feats.get("B_std")
                if feats and feats.get("B_std") is not None and math.isfinite(feats.get("B_std"))
                else None
            ),
            "B_residual_cents": (
                round(b_res, 2) if b_res is not None and math.isfinite(b_res) else None
            ),
            "B_r2": round(feats.get("B_r2", 0.0), 4) if feats else None,
            "n_partials_used": feats.get("n_partials_used", 0) if feats else 0,
            "decay_mean_db_s": (
                round(feats.get("decay_mean_db_s"), 2)
                if feats and feats.get("decay_mean_db_s") is not None
                else None
            ),
            "decay_ratio_high_low": (
                round(feats.get("decay_ratio_high_low"), 3)
                if feats and feats.get("decay_ratio_high_low") is not None
                else None
            ),
            "pluck_position_rel": feats.get("pluck_position_rel") if feats else None,
            "spectral_centroid_hz": (
                round(feats.get("spectral_centroid_hz"), 1)
                if feats and feats.get("spectral_centroid_hz") is not None
                else None
            ),
            "spectral_rolloff_hz": (
                round(feats.get("spectral_rolloff_hz"), 1)
                if feats and feats.get("spectral_rolloff_hz") is not None
                else None
            ),
        },
        "partials": partials_json,
        "spectrum": {
            "freqs": feats.get("spectrum_freqs", []) if feats else [],
            "db": feats.get("spectrum_db", []) if feats else [],
        },
    }


def _client_ip(request: Request, trust_proxy: bool) -> str:
    """Extrai o IP do cliente respeitando X-Forwarded-For quando atrás de proxy confiável."""
    if trust_proxy:
        xff = request.headers.get("x-forwarded-for", "")
        if xff:
            return xff.split(",")[0].strip() or "unknown"
    return request.client.host if request.client else "unknown"


def create_app(
    profiles_dir: Path | str = "configs/profiles",
    dataset_dir: Path | str = "data/egfxset",
    hosted_config: HostedConfig | None = None,
) -> FastAPI:
    """Factory do aplicativo FastAPI (facilita testes isolados e modo hospedado)."""
    cfg = hosted_config if hosted_config is not None else HostedConfig.from_env()
    cfg.validate()

    app = FastAPI(
        title="Identificador de Corda e Casa de Guitarra",
        description="Processamento clássico de sinais (sem ML) para identificação de corda e casa.",
        version="0.3.0",
    )

    store: AbstractProfileStore = (
        ClientProfileStore(profiles_dir) if cfg.hosted else DiskProfileStore(profiles_dir)
    )
    dataset_root = Path(dataset_dir)
    autotune_sessions: dict[str, AutoTuneSession] = {}
    login_limiter = LoginRateLimiter(
        max_attempts=cfg.login_max_attempts,
        window_sec=cfg.login_window_sec,
        backoff_base_sec=cfg.login_backoff_base_sec,
    )
    ws_limiter = WSConnectionLimiter(max_connections=cfg.max_ws_connections)

    state: dict[str, str] = {"active_profile": "egfxset"}
    if not store.exists("egfxset"):
        names = store.list_profiles()
        if names:
            state["active_profile"] = names[0]
        elif not store.is_read_only:
            default_p = GuitarProfile(name="egfxset", description="Perfil padrão.")
            store.save(default_p)

    def _require_writable_profiles() -> None:
        if cfg.hosted or store.is_read_only:
            raise HTTPException(
                status_code=403,
                detail=(
                    "No modo hospedado, o servidor não grava nem apaga perfis. "
                    "Gerencie e exporte seus perfis diretamente no navegador."
                ),
            )

    def _require_dataset_allowed() -> None:
        if cfg.hosted:
            raise HTTPException(
                status_code=403,
                detail="Dataset EGFxSet indisponível no modo hospedado.",
            )

    def _get_profile(
        name: str | None = None,
        profile_data: dict[str, Any] | str | None = None,
    ) -> GuitarProfile:
        if profile_data is not None:
            try:
                return validate_client_profile(profile_data, max_bytes=cfg.max_profile_bytes)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        target = name or state["active_profile"]
        try:
            return store.load(target)
        except FileNotFoundError as exc:
            if cfg.hosted:
                return store.load("egfxset")
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    def _get_session(sid: str) -> AutoTuneSession:
        sess = autotune_sessions.get(sid)
        if sess is None:
            raise HTTPException(
                status_code=404, detail=f"Sessão Auto Tuning '{sid}' não encontrada."
            )
        return sess

    def _is_authenticated_cookie(cookie_val: str | None) -> bool:
        if not cfg.auth_enabled:
            return True
        return verify_session_token(cookie_val, cfg.secret)

    # --- Middleware: cabeçalhos de segurança, cache e autenticação HTTP ---
    _public_paths = {"/healthz", "/login", "/static/login.css"}

    @app.middleware("http")
    async def security_and_auth_middleware(request: Request, call_next: Any) -> Response:
        """Aplica autenticação por cookie (modo hospedado), cabeçalhos de segurança e no-cache."""
        path = request.url.path
        if cfg.auth_enabled and path not in _public_paths:
            cookie_val = request.cookies.get(SESSION_COOKIE_NAME)
            if not _is_authenticated_cookie(cookie_val):
                if path == "/" and request.method == "GET":
                    resp: Response = RedirectResponse(url="/login", status_code=303)
                else:
                    resp = JSONResponse(
                        status_code=401,
                        content={"detail": "Autenticação necessária. Acesse /login."},
                    )
                resp.headers["X-Content-Type-Options"] = "nosniff"
                resp.headers["Referrer-Policy"] = "no-referrer"
                resp.headers["Permissions-Policy"] = "microphone=(self), camera=(), geolocation=()"
                return resp

        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Permissions-Policy"] = "microphone=(self), camera=(), geolocation=()"
        if path in {"/", "/login"} or path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
            response.headers["Pragma"] = "no-cache"
        return response

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    # --- Operação & Autenticação ---
    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        """Endpoint leve sem autenticação para health check do Render."""
        return {"status": "ok"}

    @app.get("/login")
    async def login_page(request: Request) -> Response:
        """Exibe a tela de login em pt-BR (ou redireciona para / se já autenticado)."""
        if not cfg.auth_enabled or _is_authenticated_cookie(
            request.cookies.get(SESSION_COOKIE_NAME)
        ):
            return RedirectResponse(url="/", status_code=303)
        return FileResponse(str(STATIC_DIR / "login.html"))

    @app.post("/login")
    async def login_submit(
        request: Request,
        password: Annotated[str, Form()] = "",
    ) -> Response:
        """Valida a senha compartilhada em tempo constante e emite cookie assinado."""
        if not cfg.auth_enabled:
            return RedirectResponse(url="/", status_code=303)

        ip = _client_ip(request, cfg.trust_proxy_headers)
        blocked, retry_after = login_limiter.is_blocked(ip)
        if blocked:
            accepts_html = "text/html" in request.headers.get("accept", "")
            if accepts_html:
                return RedirectResponse(url="/login?error=rate_limit", status_code=303)
            return JSONResponse(
                status_code=429,
                content={
                    "detail": (
                        "Muitas tentativas de login. "
                        f"Aguarde {retry_after} segundos e tente novamente."
                    )
                },
                headers={"Retry-After": str(retry_after)},
            )

        expected_pw = cfg.password or ""
        if not verify_password(password, expected_pw):
            delay = login_limiter.record_failure(ip)
            if delay > 0:
                await asyncio.sleep(delay)
            accepts_html = "text/html" in request.headers.get("accept", "")
            if accepts_html:
                return RedirectResponse(url="/login?error=invalid", status_code=303)
            return JSONResponse(status_code=401, content={"detail": "Senha incorreta."})

        login_limiter.record_success(ip)
        token = create_session_token(cfg.secret, ttl_sec=cfg.session_ttl_sec)
        resp = RedirectResponse(url="/", status_code=303)
        is_https = (
            request.url.scheme == "https"
            or (
                cfg.trust_proxy_headers
                and request.headers.get("x-forwarded-proto", "").lower() == "https"
            )
        )
        resp.set_cookie(
            key=SESSION_COOKIE_NAME,
            value=token,
            max_age=cfg.session_ttl_sec,
            httponly=True,
            secure=cfg.cookie_secure or is_https,
            samesite="lax",
            path="/",
        )
        return resp

    @app.post("/logout")
    async def logout_submit() -> Response:
        """Remove o cookie de sessão e volta à tela de login."""
        resp = RedirectResponse(url="/login", status_code=303)
        resp.delete_cookie(key=SESSION_COOKIE_NAME, path="/")
        return resp

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(str(STATIC_DIR / "index.html"))

    @app.get("/api/mode")
    async def get_mode() -> dict[str, Any]:
        """Informa ao frontend se o app está em modo hospedado e quais limites estão ativos."""
        return {
            "hosted": cfg.hosted,
            "auth_enabled": cfg.auth_enabled,
            "storage": "browser" if cfg.hosted else "server",
            "dataset_available": (not cfg.hosted) and (dataset_root / "Clean").exists(),
            "limits": {
                "max_ws_connections": cfg.max_ws_connections,
                "max_ws_duration_sec": cfg.max_ws_duration_sec,
                "max_ws_message_bytes": cfg.max_ws_message_bytes,
                "max_upload_bytes": cfg.max_upload_bytes,
                "max_profile_bytes": cfg.max_profile_bytes,
            },
        }

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "hosted": cfg.hosted,
            "active_profile": state["active_profile"],
            "dataset_available": (not cfg.hosted) and (dataset_root / "Clean").exists(),
        }

    # --- Perfis CRUD ---
    @app.get("/api/profiles")
    async def list_profiles() -> dict[str, Any]:
        return {
            "active": state["active_profile"],
            "profiles": store.list_profiles(),
            "read_only": store.list_profiles() if store.is_read_only else [],
        }

    @app.post("/api/profiles/validate")
    async def validate_profile_endpoint(payload: dict[str, Any]) -> dict[str, Any]:
        """Valida um perfil importado/editado no navegador com Pydantic e limite de tamanho."""
        try:
            prof = validate_client_profile(payload, max_bytes=cfg.max_profile_bytes)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return prof.model_dump(mode="json")

    @app.get("/api/profiles/{name}")
    async def get_profile(name: str) -> dict[str, Any]:
        return _get_profile(name).model_dump(mode="json")

    @app.post("/api/profiles")
    async def create_or_save_profile(profile: GuitarProfile) -> dict[str, Any]:
        _require_writable_profiles()
        store.save(profile)
        return profile.model_dump(mode="json")

    @app.put("/api/profiles/{name}")
    async def update_profile(name: str, profile: GuitarProfile) -> dict[str, Any]:
        _require_writable_profiles()
        if profile.name != name:
            profile = profile.model_copy(update={"name": name})
        store.save(profile)
        return profile.model_dump(mode="json")

    @app.post("/api/profiles/{name}/activate")
    async def activate_profile(name: str) -> dict[str, Any]:
        _require_writable_profiles()
        if not store.exists(name):
            raise HTTPException(status_code=404, detail=f"Perfil '{name}' não encontrado.")
        state["active_profile"] = name
        return {"active": name}

    @app.post("/api/profiles/{name}/duplicate")
    async def duplicate_profile(name: str, req: RenameRequest) -> dict[str, Any]:
        _require_writable_profiles()
        try:
            cloned = store.duplicate(name, req.new_name)
        except (FileNotFoundError, FileExistsError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return cloned.model_dump(mode="json")

    @app.post("/api/profiles/{name}/rename")
    async def rename_profile(name: str, req: RenameRequest) -> dict[str, Any]:
        _require_writable_profiles()
        try:
            renamed = store.rename(name, req.new_name)
        except (FileNotFoundError, FileExistsError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if state["active_profile"] == name:
            state["active_profile"] = renamed.name
        return renamed.model_dump(mode="json")

    @app.delete("/api/profiles/{name}")
    async def delete_profile(name: str) -> dict[str, Any]:
        _require_writable_profiles()
        all_names = store.list_profiles()
        if len(all_names) <= 1:
            raise HTTPException(
                status_code=400,
                detail="Não é possível excluir o único perfil restante.",
            )
        try:
            store.delete(name)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        if state["active_profile"] == name:
            remaining = store.list_profiles()
            state["active_profile"] = remaining[0]
        return {"deleted": name, "active": state["active_profile"]}

    # --- Navegador do Dataset EGFxSet ---
    @app.get("/api/dataset/files")
    async def get_dataset_files(
        pickup: str | None = None,
        string: int | None = None,
        fret: int | None = None,
    ) -> dict[str, Any]:
        if cfg.hosted:
            return {"available": False, "count": 0, "pickups": [], "files": []}
        items = list_egfxset_files(
            dataset_root,
            effect="Clean",
            pickup=pickup or None,
            string=string,
            fret=fret,
        )
        pickups = sorted({lbl.pickup for _, lbl in items if lbl.pickup})
        files_json = [
            {
                "rel_path": str(p.relative_to(dataset_root)).replace("\\", "/"),
                "name": p.name,
                "string": lbl.string,
                "fret": lbl.fret,
                "note": lbl.note,
                "pickup": lbl.pickup,
                "effect": lbl.effect,
            }
            for p, lbl in items
        ]
        return {
            "available": (dataset_root / "Clean").exists(),
            "count": len(files_json),
            "pickups": pickups,
            "files": files_json,
        }

    @app.post("/api/analyze/dataset")
    async def analyze_dataset_file(req: DatasetAnalyzeRequest) -> dict[str, Any]:
        _require_dataset_allowed()
        profile = _get_profile(req.profile)
        target = (dataset_root / req.rel_path).resolve()
        root_resolved = dataset_root.resolve()
        if not str(target).startswith(str(root_resolved)) or not target.exists():
            raise HTTPException(status_code=404, detail="Arquivo do dataset não encontrado.")

        pipeline = GuitarIdentifierPipeline(
            profile,
            label_provider=EGFxSetLabelProvider(tuning=profile.instrument.tuning),
            whole_file=True,
        )
        result = await asyncio.to_thread(pipeline.analyze_file, target)
        return _serialize_result(result)

    async def _read_limited_upload(file: UploadFile) -> bytes:
        raw_bytes = await file.read(cfg.max_upload_bytes + 1)
        if len(raw_bytes) > cfg.max_upload_bytes:
            mb = cfg.max_upload_bytes / (1024 * 1024)
            raise HTTPException(
                status_code=413,
                detail=(
                    f"Arquivo muito grande. O tamanho máximo permitido é {mb:.1f} MB."
                ),
            )
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Arquivo vazio.")
        return raw_bytes

    # --- Upload de arquivo de áudio ---
    @app.post("/api/analyze/upload")
    async def analyze_upload(
        file: Annotated[UploadFile, File(...)],
        profile: Annotated[str | None, Form()] = None,
        profile_json: Annotated[str | None, Form()] = None,
    ) -> dict[str, Any]:
        prof = _get_profile(profile, profile_data=profile_json)
        raw_bytes = await _read_limited_upload(file)

        try:
            data, sr = sf.read(io.BytesIO(raw_bytes), dtype="float64", always_2d=True)
        except Exception as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Não foi possível ler o arquivo de áudio: {exc}",
            ) from exc

        ch = prof.capture.channel
        mono = data[:, ch] if 0 <= ch < data.shape[1] else np.mean(data, axis=1)

        label_provider = EGFxSetLabelProvider(tuning=prof.instrument.tuning)
        pipeline = GuitarIdentifierPipeline(
            prof,
            label_provider=label_provider,
            whole_file=True,
            reject_bad_input=True,
        )
        results = await asyncio.to_thread(
            pipeline.analyze_audio,
            np.asarray(mono, dtype=np.float64),
            int(sr),
            source_path=file.filename,
        )
        if not results:
            raise HTTPException(status_code=422, detail="Nenhuma nota detectada no áudio.")

        res = results[0]
        if file.filename:
            res.label = label_provider.get_label(Path(file.filename))
        return _serialize_result(res)

    def _build_calibration_plan(prof: GuitarProfile) -> dict[str, Any]:
        steps = []
        for s in sorted(prof.instrument.tuning.keys()):
            for fret in (0, 12):
                if fret <= prof.instrument.num_frets:
                    midi = string_fret_to_midi(s, fret, tuning=prof.instrument.tuning)
                    steps.append(
                        {
                            "string": s,
                            "fret": fret,
                            "note": string_fret_to_note(s, fret, tuning=prof.instrument.tuning),
                            "expected_f0": round(midi_to_hz(midi, a4_hz=prof.instrument.a4_hz), 2),
                        }
                    )
        return {"profile": prof.name, "steps": steps}

    # --- Calibração guiada (existente) ---
    @app.get("/api/calibration/plan")
    async def calibration_plan(profile: str | None = None) -> dict[str, Any]:
        prof = _get_profile(profile)
        return _build_calibration_plan(prof)

    @app.post("/api/calibration/plan")
    async def calibration_plan_post(req: CalibrationPlanRequest) -> dict[str, Any]:
        prof = _get_profile(req.profile, profile_data=req.profile_data)
        return _build_calibration_plan(prof)

    @app.post("/api/calibration/measure-pcm")
    async def calibration_measure_pcm(req: CalibrationPcmRequest) -> dict[str, Any]:
        prof = _get_profile(req.profile, profile_data=req.profile_data)
        arr = np.asarray(req.samples, dtype=np.float64)
        if arr.size < 2048:
            raise HTTPException(status_code=400, detail="Áudio muito curto para calibração.")
        calibrator = GuitarCalibrator(analysis_config=prof.analysis)
        sample_res = await asyncio.to_thread(
            calibrator.measure_sample,
            Note(audio=arr, sr=req.sample_rate),
            req.string,
            req.fret,
        )
        return {
            "string": sample_res.string,
            "fret": sample_res.fret,
            "accepted": sample_res.accepted,
            "reason": sample_res.reason,
            "f0": round(sample_res.f0, 2) if sample_res.f0 else None,
            "b_measured": sample_res.b_measured,
            "b0_implied": sample_res.b0_implied,
            "residual_cents": (
                round(sample_res.residual_cents, 2)
                if math.isfinite(sample_res.residual_cents)
                else None
            ),
            "n_partials": sample_res.n_partials,
            "decay_mean_db_s": sample_res.decay_mean_db_s,
            "centroid_ratio": sample_res.centroid_ratio,
        }

    @app.post("/api/calibration/measure-upload")
    async def calibration_measure_upload(
        file: Annotated[UploadFile, File(...)],
        string: Annotated[int, Form(...)],
        fret: Annotated[int, Form(...)],
        profile: Annotated[str | None, Form()] = None,
        profile_json: Annotated[str | None, Form()] = None,
    ) -> dict[str, Any]:
        prof = _get_profile(profile, profile_data=profile_json)
        raw_bytes = await _read_limited_upload(file)
        try:
            data, sr = sf.read(io.BytesIO(raw_bytes), dtype="float64", always_2d=True)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Erro ao ler áudio: {exc}") from exc
        mono = np.mean(data, axis=1)
        calibrator = GuitarCalibrator(analysis_config=prof.analysis)
        sample_res = await asyncio.to_thread(
            calibrator.measure_sample,
            Note(audio=mono, sr=int(sr)),
            string,
            fret,
        )
        return {
            "string": sample_res.string,
            "fret": sample_res.fret,
            "accepted": sample_res.accepted,
            "reason": sample_res.reason,
            "f0": round(sample_res.f0, 2) if sample_res.f0 else None,
            "b_measured": sample_res.b_measured,
            "b0_implied": sample_res.b0_implied,
            "residual_cents": (
                round(sample_res.residual_cents, 2)
                if math.isfinite(sample_res.residual_cents)
                else None
            ),
            "n_partials": sample_res.n_partials,
            "decay_mean_db_s": sample_res.decay_mean_db_s,
            "centroid_ratio": sample_res.centroid_ratio,
        }

    @app.post("/api/calibration/apply")
    async def calibration_apply(req: CalibrationApplyRequest) -> dict[str, Any]:
        prof = _get_profile(req.profile, profile_data=req.profile_data)
        calibrator = GuitarCalibrator(analysis_config=prof.analysis)
        samples = [
            CalibrationSampleResult(
                string=s.string,
                fret=s.fret,
                accepted=s.accepted,
                reason=s.reason,
                f0=s.f0,
                b_measured=s.b_measured,
                b0_implied=s.b0_implied,
                residual_cents=s.residual_cents,
                n_partials=s.n_partials,
                decay_mean_db_s=s.decay_mean_db_s,
                centroid_ratio=s.centroid_ratio,
            )
            for s in req.samples
        ]
        report = calibrator.calibrate_from_samples(samples, notes_label=req.notes_label)
        if report.accepted_count == 0:
            raise HTTPException(
                status_code=400,
                detail="Nenhuma nota válida para aplicar na calibração.",
            )
        prof.calibration = report.calibration
        saved_on_server = False
        if not cfg.hosted and not store.is_read_only:
            store.save(prof)
            saved_on_server = True
        return {
            "profile": prof.model_dump(mode="json"),
            "saved_on_server": saved_on_server,
            "accepted": report.accepted_count,
            "rejected": report.rejected_count,
        }

    # ==================== AUTO TUNING (REST) ====================
    @app.post("/api/autotune/rank-devices")
    async def autotune_rank_devices(req: DeviceRankRequest) -> dict[str, Any]:
        probe = DeviceProbe()
        ranked = probe.rank_devices(req.devices)
        return {
            "devices": [
                {
                    "device_id": d.device_id,
                    "label": d.label,
                    "score": d.score,
                    "reason": d.reason,
                }
                for d in ranked
            ]
        }

    @app.post("/api/autotune/session")
    async def autotune_create_session(req: AutoTuneCreateRequest) -> dict[str, Any]:
        if cfg.hosted and req.mode == "dataset":
            raise HTTPException(
                status_code=403,
                detail="Auto Tuning por dataset não está disponível no modo hospedado.",
            )
        prof = _get_profile(req.profile, profile_data=req.profile_data)
        sess = AutoTuneSession(prof, mode=req.mode)
        autotune_sessions[sess.session_id] = sess
        return {
            "session_id": sess.session_id,
            "mode": sess.mode,
            "profile": prof.name,
            "step_statuses": sess.step_statuses,
            "warnings": sess.warnings,
        }

    @app.post("/api/autotune/session/{sid}/device")
    async def autotune_step_device(sid: str, req: AutoTuneDeviceRequest) -> dict[str, Any]:
        sess = _get_session(sid)
        return sess.apply_device_step(
            device_name=req.device_name,
            sample_rate=req.sample_rate,
            channel=req.channel,
            base_latency_sec=req.base_latency_sec,
        )

    @app.post("/api/autotune/session/{sid}/silence")
    async def autotune_step_silence(sid: str, req: AutoTuneSilenceRequest) -> dict[str, Any]:
        sess = _get_session(sid)
        arr = np.asarray(req.samples, dtype=np.float64)
        return await asyncio.to_thread(sess.apply_silence_step, arr, req.sample_rate)

    @app.post("/api/autotune/session/{sid}/level")
    async def autotune_step_level(sid: str, req: AutoTuneLevelRequest) -> dict[str, Any]:
        sess = _get_session(sid)
        arr = np.asarray(req.samples, dtype=np.float64)
        return await asyncio.to_thread(sess.apply_level_step, arr)

    @app.post("/api/autotune/session/{sid}/tuning")
    async def autotune_step_tuning(sid: str, req: AutoTuneTuningRequest) -> dict[str, Any]:
        sess = _get_session(sid)
        arr = np.asarray(req.samples, dtype=np.float64)
        return await asyncio.to_thread(
            sess.record_tuning_string, req.string, arr, req.sample_rate
        )

    @app.post("/api/autotune/session/{sid}/calibration")
    async def autotune_step_calibration(
        sid: str, req: AutoTuneCalibrationRequest
    ) -> dict[str, Any]:
        sess = _get_session(sid)
        arr = np.asarray(req.samples, dtype=np.float64)
        return await asyncio.to_thread(
            sess.record_calibration_note, req.string, req.fret, arr, req.sample_rate
        )

    @app.post("/api/autotune/session/{sid}/dataset-auto")
    async def autotune_dataset_auto(sid: str, req: AutoTuneDatasetRequest) -> dict[str, Any]:
        """Executa Auto Tuning offline no dataset usando APENAS as casas de calibração."""
        _require_dataset_allowed()
        sess = _get_session(sid)
        items = list_egfxset_files(dataset_root, effect="Clean", pickup=req.pickup)
        if not items:
            raise HTTPException(
                status_code=404,
                detail="Dataset EGFxSet não encontrado em data/egfxset/Clean.",
            )

        cal_frets = set(req.cal_frets)
        cal_items = [(p, lbl) for p, lbl in items if lbl.fret in cal_frets]
        if not cal_items:
            raise HTTPException(
                status_code=400,
                detail=f"Nenhum arquivo nas casas de calibração {sorted(cal_frets)}.",
            )

        # 1. Taxa de amostragem lida diretamente da fonte (modo auto)
        first_audio, first_sr = FileAudioSource(cal_items[0][0]).read()
        sess.proposed.capture.sample_rate = first_sr
        sess.proposed.param_modes["sample_rate"] = "auto"
        sess.reasons["capture.sample_rate"] = f"Lida diretamente dos arquivos WAV ({first_sr} Hz)"

        # 2. Afinação e referência A4 a partir das cordas soltas (casa 0, primeiro captador)
        open_by_string: dict[int, Path] = {}
        for p, lbl in cal_items:
            if lbl.fret == 0 and lbl.string not in open_by_string:
                open_by_string[lbl.string] = p
        for s_num, path in sorted(open_by_string.items()):
            aud, sr = FileAudioSource(path).read()
            sess.record_tuning_string(s_num, aud, sr)

        # 3. Calibração de B0, decaimento e pesos (Fisher) exclusivamente nas casas de calibração
        cal_loaded: list[tuple[Path, Any, np.ndarray, int]] = []
        for p, lbl in cal_items:
            aud, sr = FileAudioSource(p).read()
            cal_loaded.append((p, lbl, aud, sr))
            sess.record_calibration_note(
                lbl.string, lbl.fret, aud, sr, sample_key=lbl.pickup or str(p)
            )

        # 4. Validação interna por captador (leave-one-pickup-out) nas casas de calibração
        # para calibrar min_confidence e min_margin sem tocar nas casas de teste!
        pickups_in_cal = sorted({lbl.pickup or "default" for _, lbl, _, _ in cal_loaded})
        val_records: list[dict[str, Any]] = []
        if len(pickups_in_cal) >= 2:
            for held_pk in pickups_in_cal:
                train_subset = [
                    (Note(audio=aud, sr=sr), lbl.string, lbl.fret)
                    for _, lbl, aud, sr in cal_loaded
                    if (lbl.pickup or "default") != held_pk
                ]
                val_subset = [
                    (lbl, aud, sr)
                    for _, lbl, aud, sr in cal_loaded
                    if (lbl.pickup or "default") == held_pk
                ]
                fold_prof = sess.proposed.model_copy(deep=True)
                fold_cal = GuitarCalibrator(analysis_config=fold_prof.analysis).calibrate(
                    train_subset
                )
                fold_prof.calibration = fold_cal.calibration
                fold_pipe = GuitarIdentifierPipeline(fold_prof, whole_file=True)
                for lbl, aud, sr in val_subset:
                    res = fold_pipe.analyze_note(Note(audio=aud, sr=sr))
                    if len(res.candidates) >= 2:
                        top1 = res.candidates[0]
                        top2 = res.candidates[1]
                        val_records.append(
                            {
                                "confidence": res.confidence,
                                "margin": top1.score - top2.score,
                                "correct": top1.string == lbl.string and top1.fret == lbl.fret,
                                "n_candidates": len(res.candidates),
                            }
                        )

        sess.proposed.analysis.target_error_rate = req.target_error_rate
        sess.apply_threshold_calibration(val_records, target_error_rate=req.target_error_rate)
        sess.enable_adaptive_analysis()

        prop = sess.build_proposal()
        return _serialize_proposal(prop)

    @app.get("/api/autotune/session/{sid}/proposal")
    async def autotune_get_proposal(sid: str) -> dict[str, Any]:
        sess = _get_session(sid)
        return _serialize_proposal(sess.build_proposal())

    @app.post("/api/autotune/session/{sid}/apply")
    async def autotune_apply(sid: str, req: AutoTuneApplyRequest) -> dict[str, Any]:
        sess = _get_session(sid)
        prop = sess.build_proposal()
        target_profile = prop.proposed_profile

        if req.action == "save_as_new":
            if not req.new_name or not req.new_name.strip():
                raise HTTPException(status_code=400, detail="Informe o nome do novo perfil.")
            new_name = req.new_name.strip()
            if not cfg.hosted and store.exists(new_name):
                raise HTTPException(status_code=400, detail=f"Perfil '{new_name}' já existe.")
            target_profile = target_profile.model_copy(update={"name": new_name})

        saved_on_server = False
        if not cfg.hosted and not store.is_read_only:
            store.save(target_profile)
            state["active_profile"] = target_profile.name
            saved_on_server = True

        autotune_sessions.pop(sid, None)
        return {
            "active": target_profile.name,
            "saved_on_server": saved_on_server,
            "profile": target_profile.model_dump(mode="json"),
        }

    async def _ws_guard_and_acquire(websocket: WebSocket) -> bool:
        """Valida cookie de sessão e reserva slot de conexão antes de aceitar o WebSocket."""
        if cfg.auth_enabled:
            cookie_val = websocket.cookies.get(SESSION_COOKIE_NAME)
            if not _is_authenticated_cookie(cookie_val):
                await websocket.close(code=4401, reason="Autenticação necessária.")
                return False
        if not await ws_limiter.try_acquire():
            await websocket.accept()
            await websocket.send_json(
                {
                    "type": "error",
                    "message": (
                        "Limite de conexões simultâneas atingido "
                        f"({cfg.max_ws_connections}). Aguarde e tente novamente."
                    ),
                }
            )
            await websocket.close(code=4429, reason="Limite de conexões atingido.")
            return False
        await websocket.accept()
        return True

    def _ws_message_size(msg: dict[str, Any]) -> int:
        if msg.get("bytes") is not None:
            return len(msg["bytes"])
        if msg.get("text") is not None:
            return len(msg["text"].encode("utf-8"))
        return 0

    # ==================== WEBSOCKET: AUTO TUNING AO VIVO ====================
    @app.websocket("/ws/autotune")
    async def autotune_ws(websocket: WebSocket) -> None:
        """Streaming PCM float32 para etapas sem cliques do Auto Tuning ao vivo."""
        if not await _ws_guard_and_acquire(websocket):
            return
        session: AutoTuneSession | None = None
        sample_rate = 48000
        step_mode = "monitor"  # monitor | tuning | calibration
        target_string = 6
        target_fret = 0

        capturing = False
        chunks: list[np.ndarray] = []
        captured_n = 0
        target_n = int(0.70 * sample_rate)
        cooldown_n = 0
        onset_db = -36.0
        started_at = time.monotonic()

        try:
            while True:
                remaining = cfg.max_ws_duration_sec - (time.monotonic() - started_at)
                if remaining <= 0:
                    await websocket.send_json(
                        {
                            "type": "error",
                            "message": (
                                "Tempo máximo da sessão ao vivo atingido. "
                                "Clique em iniciar novamente para continuar."
                            ),
                        }
                    )
                    await websocket.close(code=4408, reason="Tempo máximo excedido.")
                    return

                try:
                    msg = await asyncio.wait_for(websocket.receive(), timeout=remaining)
                except TimeoutError:
                    await websocket.send_json(
                        {
                            "type": "error",
                            "message": (
                                "Tempo máximo da sessão ao vivo atingido. "
                                "Clique em iniciar novamente para continuar."
                            ),
                        }
                    )
                    await websocket.close(code=4408, reason="Tempo máximo excedido.")
                    return

                if msg.get("type") == "websocket.disconnect":
                    break

                if _ws_message_size(msg) > cfg.max_ws_message_bytes:
                    await websocket.send_json(
                        {
                            "type": "error",
                            "message": "Mensagem WebSocket excedeu o limite máximo permitido.",
                        }
                    )
                    await websocket.close(code=1009, reason="Mensagem muito grande.")
                    return

                if "text" in msg and msg["text"]:
                    payload = json.loads(msg["text"])
                    mtype = payload.get("type")
                    if mtype == "init":
                        sid = payload.get("session_id")
                        session = autotune_sessions.get(sid) if sid else None
                        sample_rate = int(payload.get("sample_rate", 48000))
                        if session and session.proposed.capture.onset_threshold_db:
                            onset_db = session.proposed.capture.onset_threshold_db
                        await websocket.send_json({"type": "ready", "sample_rate": sample_rate})
                    elif mtype == "set_step":
                        step_mode = str(payload.get("step", "monitor"))
                        target_string = int(payload.get("string", 6))
                        target_fret = int(payload.get("fret", 0))
                        target_n = int(0.75 * sample_rate)
                        capturing = False
                        chunks.clear()
                        captured_n = 0
                        cooldown_n = 0
                        await websocket.send_json(
                            {
                                "type": "step_ack",
                                "step": step_mode,
                                "string": target_string,
                                "fret": target_fret,
                            }
                        )
                    continue

                raw = msg.get("bytes")
                if not raw:
                    continue
                block = np.frombuffer(raw, dtype=np.float32).astype(np.float64)
                if block.size == 0:
                    continue

                peak = float(np.max(np.abs(block)))
                rms = float(np.sqrt(np.mean(block**2) + 1e-18))
                rms_db = 20.0 * math.log10(rms + 1e-12)
                await websocket.send_json(
                    {
                        "type": "level",
                        "rms_db": round(rms_db, 1),
                        "peak": round(peak, 4),
                        "clipping": peak >= 0.985,
                    }
                )

                if step_mode not in ("tuning", "calibration") or session is None:
                    continue

                if cooldown_n > 0:
                    cooldown_n = max(0, cooldown_n - block.size)
                    continue

                if not capturing and rms_db > onset_db:
                    capturing = True
                    chunks = [block]
                    captured_n = block.size
                elif capturing:
                    chunks.append(block)
                    captured_n += block.size
                    if captured_n >= target_n:
                        audio = np.concatenate(chunks)
                        if step_mode == "tuning":
                            res = await asyncio.to_thread(
                                session.record_tuning_string,
                                target_string,
                                audio,
                                sample_rate,
                            )
                            await websocket.send_json({"type": "tuning_result", "data": res})
                        elif step_mode == "calibration":
                            prof = session.proposed
                            exp_midi = string_fret_to_midi(
                                target_string, target_fret, tuning=prof.instrument.tuning
                            )
                            exp_f0 = midi_to_hz(exp_midi, a4_hz=prof.instrument.a4_hz)
                            res = await asyncio.to_thread(
                                session.record_calibration_note,
                                target_string,
                                target_fret,
                                audio,
                                sample_rate,
                            )
                            if res.get("f0") and abs(freq_to_cents(res["f0"], exp_f0)) > 80.0:
                                res["accepted"] = False
                                res["reason"] = (
                                    f"Nota tocada ({res['f0']:.1f} Hz) não corresponde à "
                                    f"Corda {target_string} Casa {target_fret} ({exp_f0:.1f} Hz)."
                                )
                            await websocket.send_json({"type": "calibration_result", "data": res})
                        capturing = False
                        chunks.clear()
                        captured_n = 0
                        cooldown_n = int(0.45 * sample_rate)
        except WebSocketDisconnect:
            return
        finally:
            await ws_limiter.release()

    # ==================== WEBSOCKET: CAPTURA AO VIVO CONTÍNUA E PROGRESSIVA ====================
    @app.websocket("/ws/live")
    async def live_audio_ws(websocket: WebSocket) -> None:
        if not await _ws_guard_and_acquire(websocket):
            return
        sample_rate = 48000
        profile = _get_profile(None)
        pipeline = GuitarIdentifierPipeline(profile, whole_file=True, reject_bad_input=True)

        capturing = False
        capture_chunks: list[np.ndarray] = []
        captured_samples = 0
        prev_rms = 0.0
        cooldown_samples = 0
        next_stage_idx = 0

        # Estágios progressivos (s): primeira estimativa ~0,30 s -> refina em 0,60 s -> final 0,95 s
        stage_secs = (0.30, 0.60, 0.95)
        started_at = time.monotonic()
        last_heartbeat = started_at

        try:
            while True:
                remaining = cfg.max_ws_duration_sec - (time.monotonic() - started_at)
                if remaining <= 0:
                    await websocket.send_json(
                        {
                            "type": "error",
                            "message": (
                                "Tempo máximo de escuta contínua atingido. "
                                "Clique em 'Iniciar escuta contínua' para reconectar."
                            ),
                        }
                    )
                    await websocket.close(code=4408, reason="Tempo máximo excedido.")
                    return

                try:
                    message = await asyncio.wait_for(websocket.receive(), timeout=remaining)
                except TimeoutError:
                    await websocket.send_json(
                        {
                            "type": "error",
                            "message": (
                                "Tempo máximo de escuta contínua atingido. "
                                "Clique em 'Iniciar escuta contínua' para reconectar."
                            ),
                        }
                    )
                    await websocket.close(code=4408, reason="Tempo máximo excedido.")
                    return

                if message.get("type") == "websocket.disconnect":
                    break

                if _ws_message_size(message) > cfg.max_ws_message_bytes:
                    await websocket.send_json(
                        {
                            "type": "error",
                            "message": "Mensagem WebSocket excedeu o limite máximo permitido.",
                        }
                    )
                    await websocket.close(code=1009, reason="Mensagem muito grande.")
                    return

                if "text" in message and message["text"]:
                    payload = json.loads(message["text"])
                    msg_type = payload.get("type")
                    if msg_type == "config":
                        sample_rate = int(payload.get("sample_rate", 48000))
                        prof_name = payload.get("profile") or state["active_profile"]
                        prof_data = payload.get("profile_data")
                        try:
                            profile = _get_profile(prof_name, profile_data=prof_data)
                        except HTTPException as exc:
                            await websocket.send_json(
                                {"type": "error", "message": str(exc.detail)}
                            )
                            continue
                        pipeline = GuitarIdentifierPipeline(
                            profile, whole_file=True, reject_bad_input=True
                        )
                        capturing = False
                        capture_chunks.clear()
                        captured_samples = 0
                        next_stage_idx = 0
                        last_heartbeat = time.monotonic()
                        await websocket.send_json(
                            {
                                "type": "ready",
                                "sample_rate": sample_rate,
                                "profile": profile.name,
                                "onset_threshold_db": profile.capture.onset_threshold_db,
                            }
                        )
                        await websocket.send_json(
                            {
                                "type": "status",
                                "state": "listening",
                                "sample_rate": sample_rate,
                                "profile": profile.name,
                            }
                        )
                    elif msg_type == "trigger" and capture_chunks:
                        audio = np.concatenate(capture_chunks)
                        res = await asyncio.to_thread(
                            pipeline.analyze_note,
                            Note(audio=audio, sr=sample_rate),
                            provisional=False,
                        )
                        await websocket.send_json(
                            {"type": "result", "data": _serialize_result(res)}
                        )
                        capturing = False
                        capture_chunks.clear()
                        captured_samples = 0
                        next_stage_idx = 0
                    continue

                raw_bytes = message.get("bytes")
                if not raw_bytes:
                    continue

                block = np.frombuffer(raw_bytes, dtype=np.float32).astype(np.float64)
                if block.size == 0:
                    continue

                peak = float(np.max(np.abs(block)))
                rms = float(np.sqrt(np.mean(block**2) + 1e-18))
                rms_db = 20.0 * math.log10(rms + 1e-12)
                clipping = peak >= 0.985

                await websocket.send_json(
                    {
                        "type": "level",
                        "rms_db": round(rms_db, 1),
                        "peak": round(peak, 4),
                        "clipping": clipping,
                    }
                )

                now = time.monotonic()
                if now - last_heartbeat >= 1.0:
                    last_heartbeat = now
                    await websocket.send_json(
                        {
                            "type": "heartbeat",
                            "state": "listening",
                            "rms_db": round(rms_db, 1),
                            "peak": round(peak, 4),
                            "clipping": clipping,
                        }
                    )

                onset_thresh = profile.capture.onset_threshold_db
                sustain_end_thresh = onset_thresh - 8.0
                rearm_samples = int(profile.capture.rearm_time_sec * sample_rate)

                if cooldown_samples > 0:
                    cooldown_samples = max(0, cooldown_samples - block.size)

                # Detecção contínua de ataque (sem Iniciar/Parar entre notas)
                if (
                    not capturing
                    and cooldown_samples == 0
                    and rms_db > onset_thresh
                    and (rms > prev_rms * 2.0 or rms_db > onset_thresh + 10.0)
                ):
                    capturing = True
                    capture_chunks = [block]
                    captured_samples = block.size
                    next_stage_idx = 0
                elif capturing:
                    capture_chunks.append(block)
                    captured_samples += block.size
                    dur_sec = captured_samples / sample_rate

                    # Verifica se o sustain terminou precocemente após 0,30 s
                    sustain_ended = dur_sec >= 0.30 and rms_db < sustain_end_thresh
                    reached_final = dur_sec >= stage_secs[-1]

                    if sustain_ended or reached_final:
                        audio = np.concatenate(capture_chunks)
                        res = await asyncio.to_thread(
                            pipeline.analyze_note,
                            Note(audio=audio, sr=sample_rate),
                            provisional=False,
                        )
                        await websocket.send_json(
                            {"type": "result", "data": _serialize_result(res)}
                        )
                        capturing = False
                        capture_chunks.clear()
                        captured_samples = 0
                        next_stage_idx = 0
                        cooldown_samples = rearm_samples
                    elif (
                        next_stage_idx < len(stage_secs) - 1
                        and dur_sec >= stage_secs[next_stage_idx]
                    ):
                        # Emite estimativa progressiva (confiança vai subindo conforme sustenta)
                        audio = np.concatenate(capture_chunks)
                        res = await asyncio.to_thread(
                            pipeline.analyze_note,
                            Note(audio=audio, sr=sample_rate),
                            provisional=True,
                        )
                        await websocket.send_json(
                            {"type": "result", "data": _serialize_result(res)}
                        )
                        next_stage_idx += 1

                prev_rms = 0.7 * prev_rms + 0.3 * rms

        except WebSocketDisconnect:
            return
        finally:
            await ws_limiter.release()

    return app


app = create_app()


def build_server_parser() -> argparse.ArgumentParser:
    """Constrói o parser de argumentos da CLI ``guitar-string-identifier``.

    Returns:
        Instância de ``ArgumentParser`` configurada com ``--host``, ``--port``,
        ``--https`` e ``--cert-dir`` (mensagens bilíngues pt-BR / EN).
    """
    parser = argparse.ArgumentParser(
        prog="guitar-string-identifier",
        description=(
            "Servidor web do NotesId (identificador clássico de corda e casa de guitarra) / "
            "NotesId web server (classical DSP guitar string and fret identifier)."
        ),
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help=(
            "Endereço de escuta (padrão: 127.0.0.1, apenas neste computador; "
            "use 0.0.0.0 para aceitar conexões da rede local) / "
            "Bind host (default: 127.0.0.1, local-only; use 0.0.0.0 for LAN access)."
        ),
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Porta TCP do servidor (padrão: 8000) / Server TCP port (default: 8000).",
    )
    parser.add_argument(
        "--https",
        action="store_true",
        help=(
            "Habilita HTTPS com certificado autoassinado local (necessário para captura "
            "de microfone em celular pela rede local) / "
            "Enable HTTPS with a local self-signed certificate (required by mobile "
            "browsers for microphone capture over LAN)."
        ),
    )
    parser.add_argument(
        "--cert-dir",
        type=Path,
        default=Path(".certs"),
        help=(
            "Diretório ignorado pelo Git para salvar cert.pem e key.pem (padrão: .certs) / "
            "Git-ignored directory for cert.pem and key.pem (default: .certs)."
        ),
    )
    return parser


def parse_server_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Faz o parse dos argumentos de linha de comando do servidor web.

    Args:
        argv: Lista opcional de argumentos; se omitida, lê ``sys.argv[1:]``.

    Returns:
        Namespace com ``host``, ``port``, ``https`` e ``cert_dir``.
    """
    return build_server_parser().parse_args(argv)


def run_server(argv: Sequence[str] | None = None) -> None:
    """Ponto de entrada CLI para rodar o servidor web do NotesId.

    No modo local (padrão), escuta em ``127.0.0.1:8000`` via HTTP e aceita
    ``--host``, ``--port``, ``--https`` e ``--cert-dir``.
    Quando ``NOTESID_HOSTED=1`` está definido no ambiente, escuta em
    ``0.0.0.0:$PORT`` sem TLS próprio (delegado ao proxy do Render), confia nos
    cabeçalhos ``X-Forwarded-*`` do proxy e usa um único worker.

    Args:
        argv: Lista opcional de argumentos CLI (usada em testes).
    """
    cfg = HostedConfig.from_env()
    if cfg.hosted:
        cfg.validate()
        print(f"[NotesId] Modo hospedado ativo em 0.0.0.0:{cfg.port} (workers=1, TLS via proxy)")
        uvicorn.run(
            "guitar_string_identifier.web.app:app",
            host="0.0.0.0",
            port=cfg.port,
            reload=False,
            workers=1,
            proxy_headers=cfg.trust_proxy_headers,
            forwarded_allow_ips="*" if cfg.trust_proxy_headers else "127.0.0.1",
        )
        return

    args = parse_server_args(argv)
    scheme = "https" if args.https else "http"
    uvicorn_kwargs: dict[str, Any] = {
        "host": args.host,
        "port": args.port,
        "reload": False,
    }

    san_ips: list[str] = []
    if args.https:
        cert_path, key_path, san_ips = ensure_self_signed_cert(
            cert_dir=args.cert_dir,
            extra_ips=[args.host],
        )
        uvicorn_kwargs["ssl_certfile"] = str(cert_path)
        uvicorn_kwargs["ssl_keyfile"] = str(key_path)
        print(f"[NotesId] HTTPS habilitado com certificado autoassinado em: {args.cert_dir}")

    print(f"[NotesId] Servidor em {scheme}://localhost:{args.port}")
    if args.host == "0.0.0.0":
        lan_ips = [ip for ip in san_ips if ip not in {"127.0.0.1", "::1"}]
        for ip in lan_ips:
            print(f"[NotesId] Acesso na rede local (LAN): {scheme}://{ip}:{args.port}")
        print(
            "[NotesId] AVISO: --host 0.0.0.0 expõe a interface sem autenticação na rede local. "
            "Use apenas em rede confiável e encerre com Ctrl+C ao terminar."
        )

    uvicorn.run("guitar_string_identifier.web.app:app", **uvicorn_kwargs)
