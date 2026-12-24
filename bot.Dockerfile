FROM python:3.14-slim

WORKDIR /app
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

ENV PYTHONUNBUFFERED=1
ENV PATH="/app/.venv/bin:$PATH"

COPY ./uv.lock ./pyproject.toml ./README.md ./
RUN uv sync --locked --no-install-project --extra bot

COPY ./src/ /app/src/

WORKDIR /app/src
CMD python3 -m ragbot
