"""Armazenamento de perfis: disco local (`DiskProfileStore`) e cliente (`ClientProfileStore`).

No modo local padrão, ``DiskProfileStore`` (também exportado como ``ProfileStore``)
lê e grava perfis YAML validados por Pydantic em ``configs/profiles/``.
No modo hospedado (``NOTESID_HOSTED=1``), ``ClientProfileStore`` expõe apenas o
perfil padrão ``egfxset`` em modo somente leitura e bloqueia gravações no disco
do servidor, delegando a persistência de perfis de usuário ao navegador
(``localStorage``).
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import yaml

from guitar_string_identifier.profiles.schema import GuitarProfile

__all__ = [
    "AbstractProfileStore",
    "ClientProfileStore",
    "DiskProfileStore",
    "ProfileStore",
    "validate_client_profile",
]


def validate_client_profile(
    raw: dict[str, Any] | str,
    max_bytes: int = 65_536,
) -> GuitarProfile:
    """Valida um perfil enviado pelo navegador com limite de tamanho e Pydantic.

    Args:
        raw: Dicionário já decodificado ou string JSON do perfil.
        max_bytes: Tamanho máximo permitido em bytes após serialização UTF-8.

    Returns:
        Instância validada de ``GuitarProfile``.

    Raises:
        ValueError: Se o perfil exceder ``max_bytes`` ou for JSON/schema inválido.
    """
    if isinstance(raw, str):
        raw_bytes = raw.encode("utf-8")
        if len(raw_bytes) > max_bytes:
            raise ValueError(
                f"Perfil excede o tamanho máximo permitido ({len(raw_bytes)} > {max_bytes} bytes)."
            )
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"JSON de perfil inválido: {exc}") from exc
    elif isinstance(raw, dict):
        encoded = json.dumps(raw, ensure_ascii=False).encode("utf-8")
        if len(encoded) > max_bytes:
            raise ValueError(
                f"Perfil excede o tamanho máximo permitido ({len(encoded)} > {max_bytes} bytes)."
            )
        data = raw
    else:
        raise ValueError("Perfil deve ser um objeto JSON válido.")

    if not isinstance(data, dict):
        raise ValueError("Perfil deve ser um objeto JSON (mapeamento chave-valor).")

    try:
        return GuitarProfile.model_validate(data)
    except Exception as exc:
        raise ValueError(f"Perfil inválido segundo o schema do NotesId: {exc}") from exc


class AbstractProfileStore(ABC):
    """Interface comum para leitura e persistência de perfis de guitarra."""

    @property
    @abstractmethod
    def is_read_only(self) -> bool:
        """Indica se o armazenamento do servidor é somente leitura."""

    @abstractmethod
    def list_profiles(self) -> list[str]:
        """Retorna os nomes dos perfis disponíveis ordenados alfabeticamente."""

    @abstractmethod
    def exists(self, name: str) -> bool:
        """Retorna ``True`` se o perfil existir neste armazenamento."""

    @abstractmethod
    def load(self, name: str) -> GuitarProfile:
        """Carrega e valida um perfil pelo nome."""

    @abstractmethod
    def save(self, profile: GuitarProfile) -> Path | None:
        """Persiste um ``GuitarProfile`` (ou bloqueia se somente leitura)."""

    @abstractmethod
    def duplicate(self, source_name: str, target_name: str) -> GuitarProfile:
        """Cria uma cópia independente de um perfil existente com novo nome."""

    @abstractmethod
    def rename(self, old_name: str, new_name: str) -> GuitarProfile:
        """Renomeia um perfil existente preservando todas as configurações."""

    @abstractmethod
    def delete(self, name: str) -> None:
        """Remove permanentemente o perfil informado."""


class DiskProfileStore(AbstractProfileStore):
    """Gerencia CRUD de perfis YAML validados por Pydantic em disco local."""

    def __init__(self, profiles_dir: Path | str = "configs/profiles") -> None:
        self.profiles_dir = Path(profiles_dir)
        self.profiles_dir.mkdir(parents=True, exist_ok=True)

    @property
    def is_read_only(self) -> bool:
        """Armazenamento local em disco permite leitura e escrita."""
        return False

    def _profile_path(self, name: str) -> Path:
        safe = name.strip()
        if not safe or "/" in safe or "\\" in safe or ".." in safe:
            raise ValueError(f"Nome de perfil inválido: {name!r}")
        return self.profiles_dir / f"{safe}.yaml"

    def list_profiles(self) -> list[str]:
        """Retorna os nomes dos perfis disponíveis ordenados alfabeticamente."""
        return sorted(p.stem for p in self.profiles_dir.glob("*.yaml"))

    def exists(self, name: str) -> bool:
        """Retorna ``True`` se o arquivo YAML do perfil existir em disco."""
        return self._profile_path(name).exists()

    def load(self, name: str) -> GuitarProfile:
        """Lê e valida um perfil YAML pelo nome.

        Args:
            name: Nome do perfil (sem ``.yaml``).

        Returns:
            Instância validada de ``GuitarProfile``.

        Raises:
            FileNotFoundError: Se o perfil não existir.
        """
        path = self._profile_path(name)
        if not path.exists():
            raise FileNotFoundError(f"Perfil '{name}' não encontrado em {path}.")
        with path.open("r", encoding="utf-8") as fp:
            raw = yaml.safe_load(fp) or {}
        raw.setdefault("name", name)
        return GuitarProfile.model_validate(raw)

    def save(self, profile: GuitarProfile) -> Path:
        """Serializa e grava um ``GuitarProfile`` em ``configs/profiles/<nome>.yaml``."""
        path = self._profile_path(profile.name)
        data = profile.model_dump(mode="python")
        with path.open("w", encoding="utf-8") as fp:
            yaml.safe_dump(data, fp, sort_keys=False, allow_unicode=True)
        return path

    def duplicate(self, source_name: str, target_name: str) -> GuitarProfile:
        """Cria uma cópia independente de um perfil existente com novo nome."""
        if self.exists(target_name):
            raise FileExistsError(f"Perfil '{target_name}' já existe.")
        profile = self.load(source_name)
        cloned = profile.model_copy(update={"name": target_name})
        self.save(cloned)
        return cloned

    def rename(self, old_name: str, new_name: str) -> GuitarProfile:
        """Renomeia um perfil existente em disco preservando todas as configurações."""
        if old_name == new_name:
            return self.load(old_name)
        if self.exists(new_name):
            raise FileExistsError(f"Perfil '{new_name}' já existe.")
        profile = self.load(old_name)
        renamed = profile.model_copy(update={"name": new_name})
        self.save(renamed)
        self._profile_path(old_name).unlink(missing_ok=True)
        return renamed

    def delete(self, name: str) -> None:
        """Remove permanentemente o arquivo YAML do perfil informado."""
        path = self._profile_path(name)
        if not path.exists():
            raise FileNotFoundError(f"Perfil '{name}' não encontrado.")
        path.unlink()


class ClientProfileStore(AbstractProfileStore):
    """Armazenamento somente leitura no servidor para o modo hospedado.

    Carrega o perfil padrão ``egfxset`` em memória uma única vez e bloqueia
    qualquer tentativa de escrita/exclusão no disco do servidor. Perfis de
    usuário são mantidos no ``localStorage`` do navegador e enviados por
    requisição/WebSocket.
    """

    def __init__(self, profiles_dir: Path | str = "configs/profiles") -> None:
        self._default_name = "egfxset"
        self._default_profile = self._load_bundled_default(Path(profiles_dir))

    def _load_bundled_default(self, profiles_dir: Path) -> GuitarProfile:
        default_path = profiles_dir / f"{self._default_name}.yaml"
        if default_path.exists():
            with default_path.open("r", encoding="utf-8") as fp:
                raw = yaml.safe_load(fp) or {}
            raw.setdefault("name", self._default_name)
            return GuitarProfile.model_validate(raw)
        return GuitarProfile(
            name=self._default_name,
            description="Perfil padrão somente leitura (modo hospedado).",
        )

    @property
    def is_read_only(self) -> bool:
        """No modo hospedado o servidor nunca grava perfis em disco."""
        return True

    def list_profiles(self) -> list[str]:
        """Retorna apenas o perfil padrão somente leitura."""
        return [self._default_name]

    def exists(self, name: str) -> bool:
        """Retorna ``True`` apenas para o perfil padrão embutido."""
        return name == self._default_name

    def load(self, name: str) -> GuitarProfile:
        """Retorna uma cópia profunda do perfil padrão ``egfxset``."""
        if name != self._default_name:
            raise FileNotFoundError(
                f"Perfil '{name}' não está no servidor (modo hospedado usa perfis do navegador)."
            )
        return self._default_profile.model_copy(deep=True)

    def _deny_write(self) -> None:
        raise PermissionError(
            "No modo hospedado, o servidor não grava perfis em disco. "
            "Os perfis são salvos localmente no seu navegador."
        )

    def save(self, profile: GuitarProfile) -> Path | None:
        """Bloqueado no modo hospedado."""
        self._deny_write()
        return None

    def duplicate(self, source_name: str, target_name: str) -> GuitarProfile:
        """Bloqueado no modo hospedado."""
        self._deny_write()
        raise PermissionError  # pragma: no cover

    def rename(self, old_name: str, new_name: str) -> GuitarProfile:
        """Bloqueado no modo hospedado."""
        self._deny_write()
        raise PermissionError  # pragma: no cover

    def delete(self, name: str) -> None:
        """Bloqueado no modo hospedado."""
        self._deny_write()


# Alias mantido para compatibilidade retroativa com o código e testes existentes
ProfileStore = DiskProfileStore
