# Imagem leve Python 3.12 para hospedagem do NotesId (Render / Docker)
FROM python:3.12-slim

# Copia o binário oficial do uv (sem curl nem scripts externos)
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# libsndfile1 garante suporte completo do soundfile para WAV/FLAC/OGG em Linux
RUN apt-get update \
    && apt-get install -y --no-install-recommends libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1 \
    NOTESID_HOSTED=1 \
    PORT=10000 \
    PATH="/app/.venv/bin:$PATH"

# Camada de dependências (aproveita cache do Docker quando só src/ muda)
COPY pyproject.toml uv.lock README.md LICENSE ./
RUN uv sync --frozen --no-dev --no-install-project

# Copia somente o código da aplicação e o perfil padrão somente leitura
COPY src ./src
COPY configs/profiles/egfxset.yaml ./configs/profiles/egfxset.yaml

RUN uv sync --frozen --no-dev \
    && useradd --create-home --shell /usr/sbin/nologin appuser \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 10000

CMD ["guitar-string-identifier"]
