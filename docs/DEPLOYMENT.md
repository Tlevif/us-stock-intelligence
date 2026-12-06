# Deployment Guide — US Stock Intelligence

This guide covers running **US Stock Intelligence** locally or on a personal Linux server via Docker Compose.

---

## 1. Prerequisites

- Docker Engine `>= 24.0` and Docker Compose `v2+`
- At least 2 vCPU, 4 GB RAM, and 10 GB free disk space
- Optional API keys (copy `.env.example` to `.env`):
  - `OPENAI_API_KEY`: enables brokerage screenshot Vision parsing (`gpt-4o`) and GPT AI Research synthesis (`gpt-4o-mini`). Without it, manual/CSV portfolio entry and deterministic quantitative research work normally.
  - `POLYGON_API_KEY`, `FMP_API_KEY`, `FINNHUB_API_KEY`: optional commercial data providers; free `yfinance`, `SEC EDGAR`, `FRED`, and `Nasdaq Trader` work out of the box.

---

## 2. Quick Start (Docker Compose)

```bash
cp .env.example .env
# Edit .env with a strong POSTGRES_PASSWORD and your optional API keys
docker compose up -d --build
```

Verify all 4 services (`postgres`, `redis`, `backend`, `frontend`) are healthy:

```bash
docker compose ps
curl -sf http://localhost:8000/api/v1/health
curl -sf http://localhost:8501/_stcore/health
```

Access:
- **Web Terminal (Streamlit)**: `http://<server-ip>:8501`
- **Backend FastAPI Docs (Swagger UI)**: `http://<server-ip>:8000/docs`

---

## 3. Database Migrations & Maintenance

`Dockerfile.backend` automatically executes `alembic upgrade head` and `scripts/bootstrap_db.py` on container startup.

To run manually inside the container:

```bash
docker compose exec backend alembic upgrade head
docker compose exec backend python scripts/sync_universe.py
```

### PostgreSQL Backup & Restore

```bash
# Backup
docker compose exec -T postgres pg_dump -U "$POSTGRES_USER" "$POSTGRES_DB" > backup_$(date +%Y%m%d).sql

# Restore
cat backup_YYYYMMDD.sql | docker compose exec -T postgres psql -U "$POSTGRES_USER" "$POSTGRES_DB"
```

---

## 4. Personal Server Hardening Recommendations

1. **Bind Behind Reverse Proxy + TLS + Auth**: Put Nginx, Caddy, or Tailscale/WireGuard in front of ports `8501` and `8000` so your personal portfolio and balances are never exposed unencrypted on the public internet.
2. **Restrict PostgreSQL/Redis Ports**: In `docker-compose.yml`, database and cache services stay on the internal Docker bridge network by default (`expose` instead of public `ports`).
3. **Never Commit `.env`**: Keep `.env` chmod `600` on the server.
4. **Update SEC EDGAR Contact**: Set `SEC_EDGAR_USER_AGENT` in `.env` to your own app name + email per SEC fair-access guidelines.
