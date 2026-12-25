FROM node:22-slim AS ui
WORKDIR /ui
COPY frontend/package*.json ./
RUN npm ci
COPY frontend ./
RUN npm run build

FROM python:3.12-slim
WORKDIR /srv
COPY backend/requirements.txt backend/
RUN pip install --no-cache-dir -r backend/requirements.txt
COPY data data
COPY backend backend
COPY --from=ui /ui/dist frontend/dist
WORKDIR /srv/backend
# Downloads the embedding model and builds the index now, so the server starts ready.
RUN python -m app.ingest
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
