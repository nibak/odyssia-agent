FROM ghcr.io/astral-sh/uv:python3.13-bookworm-slim

WORKDIR /app

ENV UV_LINK_MODE=copy
ENV PYTHONUNBUFFERED=1
ENV AWS_LWA_INVOKE_MODE=response_stream
ENV UV_CACHE_DIR=/tmp/.uv-cache
ENV UV_NO_CACHE=1

COPY requirements.txt /app/requirements.txt

RUN uv pip install --system -r requirements.txt

ADD . /app

# Place executables in the environment at the front of the path
ENV PATH="/app/.venv/bin:$PATH"

EXPOSE 9000

CMD ["python", "-m", "uvicorn", "server:app", "--host", "0.0.0.0", "--port", "9000"]