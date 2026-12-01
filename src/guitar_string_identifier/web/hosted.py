"""Configuração, autenticação por senha e limites do modo hospedado (Render).

Quando ``NOTESID_HOSTED=1`` está ativo, o NotesId opera em modo sem estado
para hospedagem pública (ex.: plano gratuito do Render):

- Exige senha compartilhada (``NOTESID_PASSWORD``), recusando iniciar sem ela
  a menos que ``NOTESID_ALLOW_OPEN=1`` seja definido explicitamente.
- Assina e valida cookies de sessão (``HttpOnly``, ``SameSite=Lax``,
  ``Secure`` em HTTPS) com HMAC-SHA256 e comparação em tempo constante.
- Aplica limite de tentativas de login por IP em memória com atraso crescente.
- Impõe limites configuráveis de conexões WebSocket simultâneas, duração máxima
  por conexão, tamanho máximo de mensagem e tamanho máximo de upload.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import os
import secrets
import time
from collections import deque
from dataclasses import dataclass, field

__all__ = [
    "SESSION_COOKIE_NAME",
    "HostedConfig",
    "LoginRateLimiter",
    "WSConnectionLimiter",
    "create_session_token",
    "verify_password",
    "verify_session_token",
]

SESSION_COOKIE_NAME = "notesid_session"

_TRUTHY = {"1", "true", "yes", "on"}


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in _TRUTHY


def _env_int(name: str, default: int, minimum: int = 1) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        val = int(raw.strip())
    except ValueError as exc:
        raise ValueError(
            f"Variável de ambiente {name} deve ser inteira, recebido: {raw!r}"
        ) from exc
    return max(minimum, val)


@dataclass
class HostedConfig:
    """Configurações operacionais e limites de segurança do modo hospedado.

    Attributes:
        hosted: Ativa o modo hospedado (``NOTESID_HOSTED=1``).
        port: Porta TCP injetada pelo provedor (``PORT``, padrão ``8000``).
        password: Senha compartilhada para acesso (``NOTESID_PASSWORD``).
        allow_open: Permite rodar hospedado sem senha apenas se explícito
            (``NOTESID_ALLOW_OPEN=1``).
        secret: Chave HMAC usada para assinar cookies de sessão
            (``NOTESID_SECRET``).
        cookie_secure: Define atributo ``Secure`` no cookie de sessão.
        session_ttl_sec: Tempo de validade do cookie de sessão em segundos.
        max_ws_connections: Máximo de conexões WebSocket simultâneas.
        max_ws_duration_sec: Duração máxima de cada conexão WebSocket (s).
        max_ws_message_bytes: Tamanho máximo de cada frame WebSocket (bytes).
        max_upload_bytes: Tamanho máximo de upload de áudio (bytes).
        max_profile_bytes: Tamanho máximo de um perfil JSON enviado pelo cliente.
        login_max_attempts: Máximo de tentativas de login por janela por IP.
        login_window_sec: Janela de contagem de tentativas de login (s).
        login_backoff_base_sec: Atraso base (s) aplicado em falhas consecutivas.
        trust_proxy_headers: Confia em ``X-Forwarded-*`` do proxy reverso.
    """

    hosted: bool = False
    port: int = 8000
    password: str | None = None
    allow_open: bool = False
    secret: str = field(default_factory=lambda: secrets.token_urlsafe(32))
    cookie_secure: bool = True
    session_ttl_sec: int = 86400
    max_ws_connections: int = 4
    max_ws_duration_sec: int = 900
    max_ws_message_bytes: int = 262_144
    max_upload_bytes: int = 10_485_760
    max_profile_bytes: int = 65_536
    login_max_attempts: int = 5
    login_window_sec: int = 60
    login_backoff_base_sec: float = 0.25
    trust_proxy_headers: bool = False

    @classmethod
    def from_env(cls) -> HostedConfig:
        """Carrega `HostedConfig` a partir das variáveis de ambiente atuais.

        Returns:
            Instância de `HostedConfig` preenchida com padrões seguros.
        """
        hosted = _env_bool("NOTESID_HOSTED", default=False)
        raw_pw = os.getenv("NOTESID_PASSWORD")
        password = raw_pw if raw_pw is not None and raw_pw != "" else None
        raw_secret = os.getenv("NOTESID_SECRET", "").strip()
        secret = raw_secret if raw_secret else secrets.token_urlsafe(32)
        return cls(
            hosted=hosted,
            port=_env_int("PORT", default=8000, minimum=1),
            password=password,
            allow_open=_env_bool("NOTESID_ALLOW_OPEN", default=False),
            secret=secret,
            cookie_secure=_env_bool("NOTESID_COOKIE_SECURE", default=hosted),
            session_ttl_sec=_env_int("NOTESID_SESSION_TTL_SEC", default=86400, minimum=60),
            max_ws_connections=_env_int("NOTESID_MAX_WS_CONNECTIONS", default=4, minimum=1),
            max_ws_duration_sec=_env_int("NOTESID_MAX_WS_DURATION_SEC", default=900, minimum=5),
            max_ws_message_bytes=_env_int(
                "NOTESID_MAX_WS_MESSAGE_BYTES", default=262_144, minimum=1024
            ),
            max_upload_bytes=_env_int(
                "NOTESID_MAX_UPLOAD_BYTES", default=10_485_760, minimum=1024
            ),
            max_profile_bytes=_env_int(
                "NOTESID_MAX_PROFILE_BYTES", default=65_536, minimum=1024
            ),
            login_max_attempts=_env_int("NOTESID_LOGIN_MAX_ATTEMPTS", default=5, minimum=1),
            login_window_sec=_env_int("NOTESID_LOGIN_WINDOW_SEC", default=60, minimum=5),
            trust_proxy_headers=_env_bool("NOTESID_TRUST_PROXY", default=hosted),
        )

    @property
    def auth_enabled(self) -> bool:
        """Retorna ``True`` quando a autenticação por senha deve ser exigida."""
        return self.hosted and not self.allow_open

    def validate(self) -> None:
        """Valida invariantes de segurança antes de subir o servidor.

        Raises:
            RuntimeError: Se ``NOTESID_HOSTED=1`` estiver ativo sem
                ``NOTESID_PASSWORD`` e sem ``NOTESID_ALLOW_OPEN=1``.
        """
        if self.hosted and not self.password and not self.allow_open:
            raise RuntimeError(
                "NOTESID_HOSTED=1 exige a variável de ambiente NOTESID_PASSWORD definida. "
                "Configure NOTESID_PASSWORD no painel do provedor (ou defina "
                "NOTESID_ALLOW_OPEN=1 explicitamente para permitir acesso aberto)."
            )


def verify_password(candidate: str, expected: str) -> bool:
    """Compara senha fornecida e senha esperada em tempo constante.

    Args:
        candidate: Senha digitada pelo usuário.
        expected: Senha configurada em ``NOTESID_PASSWORD``.

    Returns:
        ``True`` se forem idênticas.
    """
    return hmac.compare_digest(candidate.encode("utf-8"), expected.encode("utf-8"))


def create_session_token(secret: str, ttl_sec: int = 86400) -> str:
    """Gera um token de sessão assinado com HMAC-SHA256 e expiração.

    Args:
        secret: Chave secreta usada na assinatura.
        ttl_sec: Tempo de vida do token em segundos.

    Returns:
        String no formato ``<exp>.<nonce>.<assinatura_hex>``.
    """
    exp = int(time.time()) + int(ttl_sec)
    nonce = secrets.token_urlsafe(16)
    payload = f"{exp}.{nonce}"
    sig = hmac.new(secret.encode("utf-8"), payload.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{payload}.{sig}"


def verify_session_token(token: str | None, secret: str) -> bool:
    """Valida a assinatura HMAC e a expiração de um token de sessão.

    Args:
        token: Valor do cookie recebido na requisição.
        secret: Chave secreta configurada no servidor.

    Returns:
        ``True`` se o token for autêntico e não estiver expirado.
    """
    if not token or token.count(".") != 2:
        return False
    exp_str, nonce, sig = token.split(".", 2)
    try:
        exp = int(exp_str)
    except ValueError:
        return False
    if exp < int(time.time()):
        return False
    payload = f"{exp_str}.{nonce}"
    expected_sig = hmac.new(
        secret.encode("utf-8"), payload.encode("utf-8"), hashlib.sha256
    ).hexdigest()
    return hmac.compare_digest(sig, expected_sig)


class LoginRateLimiter:
    """Controla limite de tentativas de login por IP com atraso progressivo."""

    def __init__(
        self,
        max_attempts: int = 5,
        window_sec: int = 60,
        backoff_base_sec: float = 0.25,
    ) -> None:
        self.max_attempts = max(1, max_attempts)
        self.window_sec = max(1, window_sec)
        self.backoff_base_sec = max(0.0, backoff_base_sec)
        self._attempts: dict[str, deque[float]] = {}
        self._consecutive_failures: dict[str, int] = {}

    def _prune(self, ip: str, now: float) -> deque[float]:
        bucket = self._attempts.setdefault(ip, deque())
        cutoff = now - self.window_sec
        while bucket and bucket[0] < cutoff:
            bucket.popleft()
        return bucket

    def is_blocked(self, ip: str) -> tuple[bool, int]:
        """Verifica se um IP atingiu o limite de tentativas na janela atual.

        Args:
            ip: Endereço IP do cliente.

        Returns:
            Tupla ``(bloqueado, retry_after_sec)``.
        """
        now = time.monotonic()
        bucket = self._prune(ip, now)
        if len(bucket) >= self.max_attempts:
            retry_after = max(1, int(self.window_sec - (now - bucket[0])) + 1)
            return True, retry_after
        return False, 0

    def record_failure(self, ip: str) -> float:
        """Registra uma tentativa de login falha e retorna o atraso sugerido (s).

        Args:
            ip: Endereço IP do cliente.

        Returns:
            Tempo em segundos de atraso exponencial para desacelerar força bruta.
        """
        now = time.monotonic()
        bucket = self._prune(ip, now)
        bucket.append(now)
        fails = self._consecutive_failures.get(ip, 0) + 1
        self._consecutive_failures[ip] = fails
        if self.backoff_base_sec <= 0:
            return 0.0
        return min(self.backoff_base_sec * (2 ** (fails - 1)), 4.0)

    def record_success(self, ip: str) -> None:
        """Limpa o histórico de falhas após autenticação bem-sucedida."""
        self._attempts.pop(ip, None)
        self._consecutive_failures.pop(ip, None)


class WSConnectionLimiter:
    """Limita o número de conexões WebSocket simultâneas no servidor."""

    def __init__(self, max_connections: int = 4) -> None:
        self.max_connections = max(1, max_connections)
        self._active = 0
        self._lock = asyncio.Lock()

    @property
    def active_count(self) -> int:
        """Número atual de conexões WebSocket ativas."""
        return self._active

    async def try_acquire(self) -> bool:
        """Tenta reservar um slot de conexão WebSocket.

        Returns:
            ``True`` se o slot foi reservado, ``False`` se o limite foi atingido.
        """
        async with self._lock:
            if self._active >= self.max_connections:
                return False
            self._active += 1
            return True

    async def release(self) -> None:
        """Libera um slot de conexão WebSocket ao encerrar a sessão."""
        async with self._lock:
            self._active = max(0, self._active - 1)
