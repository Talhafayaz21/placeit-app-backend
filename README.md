# PlaceIt AI Backend — Module 1: Project Foundation

## What this module is

The skeleton every later module (auth, products, AI pipeline) builds on:
FastAPI app, config, DB session, Redis client, structured logging,
centralized error handling, request logging middleware, a real health
check, Alembic wired to the app's models, Celery app shell, Docker/Compose
for local dev, and a passing test.

## What was actually verified (not just written)

Unlike the AI modules to come, this one has zero GPU dependencies, so it
was fully installed and run in a sandboxed environment during development:

- `pip install -r requirements.txt` — installs cleanly
- Real Postgres 16 + Redis 7 were started (outside Docker, directly) and
  the app connected to both
- `alembic revision --autogenerate` + `alembic upgrade head` ran against
  the live Postgres
- `GET /`, `GET /api/v1/health`, `GET /api/v1/<unknown>` were hit with
  real HTTP requests and returned correct responses — health check
  reported `{"status": "ok", "checks": {"database": "ok", "redis": "ok"}}`
- A real Celery worker process started and connected to Redis
- `pytest` — 3/3 passing
- `ruff check` — clean

## Setup

```bash
cp .env.example .env
# edit .env: set real JWT secrets at minimum

docker compose up --build
```

This starts Postgres, Redis, the API (with migrations run automatically
on startup), and a Celery worker. API available at `http://localhost:8000`,
interactive docs at `http://localhost:8000/docs`.

**Without Docker**, for local iteration:
```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt

# Point DATABASE_URL / REDIS_URL in .env at your own Postgres/Redis
alembic upgrade head
uvicorn app.main:app --reload
```

Run tests: `pytest`. Lint: `ruff check app tests`.

## What's NOT in this module yet

No models beyond the shared `TimestampMixin`/`UUIDPrimaryKeyMixin`, no
auth, no business endpoints, no AI code. Those are Modules 2+. The
`requirements-ai.txt` file exists as a placeholder location for GPU
dependencies (torch, ultralytics, transformers, faiss-gpu, etc.) — it is
NOT installed or imported anywhere yet, and won't be until the AI
modules, since this sandbox has no GPU to develop against.

## Architecture reminder

```
Router → Service → Repository → SQLAlchemy Model
```
Routers depend on `get_db()` for a session and never construct one
themselves. Services hold business logic. Repositories are the only
layer that talks to the ORM. This module only has the health check
following a simplified version of this (it talks to the DB directly
since there's no real entity yet) — Module 2 (Auth) is where the full
pattern first appears with a real `User` model/repository/service.
