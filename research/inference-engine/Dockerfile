# Replay-only image for the public demo.
#
# It serves the recorded runs and nothing else, so PyTorch, Lightning and the
# mxlstm package are all absent (see app/mode.py). The runs and the small
# metadata set are mounted at runtime rather than baked in, which keeps the
# image near 200 MB and lets the library be updated without a rebuild.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    RUL_REPLAY_ONLY=1

WORKDIR /app

# fastapi + uvicorn serve it; omegaconf reads the run config; numpy is imported
# by the dataset helpers. Nothing here compiles, so no build tools are needed.
RUN pip install --no-cache-dir \
      "fastapi>=0.115" \
      "uvicorn[standard]>=0.32" \
      "omegaconf>=2.3" \
      "numpy>=1.24"

COPY app/ /app/app/
COPY web/ /app/web/

# app/ and runs/ must stay siblings: replay_store resolves RUNS_DIR as
# parents[1] / "runs".
VOLUME ["/app/runs"]

EXPOSE 8800

CMD ["uvicorn", "app.server:app", "--host", "0.0.0.0", "--port", "8800"]
