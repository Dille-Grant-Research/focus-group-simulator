# AI Focus Group Simulator

A research tool developed at Minnesota State University Moorhead that uses large language models (LLMs) to simulate realistic qualitative focus group sessions. The system generates synthetic participants with distinct personas, facilitates multi-turn discussions around structured research questions, and captures both verbal dialogue and non-verbal behavioral reactions.

Developed under the **Dille-Grant Research Initiative** by the Department of Computer Science and Information Systems.

This builds on two earlier internal repositories, which are private:
- **Phase-1:** Initial research code, proof of concept, and early prototyping
- **Phase-2:** Refined simulation engine, anti-sycophancy mechanisms, and multi-tier memory architecture

---

## Research Purpose

Traditional focus group research is time-intensive and logistically complex. This system is designed to augment or prototype qualitative research workflows by generating realistic focus group transcripts — useful for piloting research instruments, exploring discussion dynamics, and producing synthetic data for analysis before or alongside real sessions.

The simulator's core contributions are:

- **Anti-sycophancy enforcement** — Participants maintain independent stances. A real-time stance tracking system (`StanceMatrix`) detects and prevents artificial consensus drift.
- **Three-tier memory architecture** — Each participant maintains episodic identity memory, cross-question stance memory, and a rolling working memory window — producing contextually coherent, persona-consistent responses across long discussions.
- **LLM-agnostic inference** — The simulation engine is decoupled from any specific model provider, supporting Ollama and any OpenAI-compatible server (such as MSUM's LM Studio inference host, "cruncher") through a common interface.
- **Structured research output** — Every session produces a full transcript, per-turn non-verbal reactions, a stance matrix, and a `ResearchAssistant` analysis of themes, consensus levels, and notable interaction dynamics.

---

## System Overview

The production system consists of three components:

| Component | Technology | Role |
|-----------|-----------|------|
| **Simulation Engine** | Python / asyncio | Generates focus group sessions |
| **API Backend** | FastAPI + SQLite | Job queue, authentication, result storage |
| **Authentication** | Microsoft Entra (Azure AD) | MSUM SSO — any valid Star ID |

The production frontend hasn't been built yet. Its stack will be chosen with MSUM IT, and it will talk to the backend only through the documented REST API. `frontend/` holds a Next.js mock UI that shows the full flow, for reference and local testing.

---

## For MSUM IT — Quick Start

### What This Repo Contains

- **`backend/`** — The FastAPI backend, simulation engine, and job worker
- **`docs/api/`** — Complete API reference for building against the backend
- **`docker/`** — Single-command Docker deployment
- **`frontend/`** — A minimal reference UI demonstrating the full auth and job flow (for reference only — not production)

### Deployment (3 Steps)

**Prerequisites:** Docker and Docker Compose on a server that can reach the inference server, with an HTTPS reverse proxy in front of port `8000`. Run exactly one instance of the app.

```bash
# 1. Clone the repository
git clone https://github.com/Dille-Grant-Research/focus-group-simulator.git
cd focus-group-simulator

# 2. Configure environment
cp docker/.env.example docker/.env
# Edit docker/.env — fill in the Entra credentials and LLM_* settings
nano docker/.env

# 3. Start the system
docker compose -f docker/docker-compose.yml up -d --build

# Verify it's running
curl http://localhost:8000/health
```

Keep `DEV_AUTH_BYPASS=false` and `API_DOCS_ENABLED=false` in production. Every setting is explained in [`docker/.env.example`](docker/.env.example).

### Authentication Setup

This backend uses **Microsoft Entra OIDC** (Authorization Code flow). Before deployment, MSUM IT must register one redirect URI per environment in the Entra app registration:

For the complete auth flow, token claims, and how the frontend should handle login and 401 responses, see [`docs/api/authentication.md`](docs/api/authentication.md).

### API Documentation

| Document | Contents |
|----------|----------|
| [`docs/api/endpoints.md`](docs/api/endpoints.md) | All endpoints with request/response schemas and examples |
| [`docs/api/authentication.md`](docs/api/authentication.md) | Auth flow, session cookies, 401 handling |
| [`docs/api/error_responses.md`](docs/api/error_responses.md) | All error codes and what the frontend should do for each |
| [`docs/configuration.md`](docs/configuration.md) | `SessionConfig` field reference for building the submission form |
| [`docs/mock-data.md`](docs/mock-data.md) | Example payloads |
| [`docs/cruncher-tunnel.md`](docs/cruncher-tunnel.md) | Reaching the inference server from off campus |

### Key Behavioral Guarantees

- Jobs run one at a time, in order. A job interrupted by a restart is queued again and starts over.
- Results are available for **30 days** after completion, then permanently deleted.
- Users can only access their own jobs — enforced at the database level, not just the route level.
- The API is stateless — the frontend stores no simulation state; everything lives server-side.

---

## Local Development

Requires Python 3.12+ and Node.

```bash
# Backend
cd backend
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python -m pytest -q              # no LLM or .env needed

# Settings: see the comments in the file for local values
cp ../docker/.env.example .env

# Mock UI
cd ../frontend && npm install && cd ..

# Run (keep the virtual environment active)
./scripts/start.sh --dev         # API on :8000
./scripts/start.sh --dev-ui      # API plus mock UI on :3000
./scripts/start.sh --prod        # Docker; reads docker/.env
```

For local work, set `DB_PATH=./focusgroup.db`, `FRONTEND_URL` and `CORS_ORIGINS` to `http://localhost:3000`, and `ENTRA_REDIRECT_URI` to the local URI above. `DEV_AUTH_BYPASS=true` skips sign-in and only works with a localhost redirect URI. To run simulations, point `LLM_BASE_URL` at an inference server; for cruncher, see [the tunnel guide](docs/cruncher-tunnel.md).

One test is skipped by default because it calls a live LLM. Run it from `backend/` with `make test-ai-long`.

---

## Repository Structure

```
focus-group-simulator/
├── backend/
│   ├── src/focus_group/     # Simulation engine (framework-free, native asyncio)
│   ├── api/                 # FastAPI app, routes, middleware, job worker
│   ├── tests/               # Unit, API, and integration tests
│   └── pyproject.toml
├── frontend/                # Next.js mock UI, for reference only
├── docs/
│   ├── api/                 # Endpoint reference, auth guide, error codes
│   ├── configuration.md     # SessionConfig field reference
│   ├── cruncher-tunnel.md   # Off-campus access to the inference server
│   └── mock-data.md         # Example payloads
├── docker/                  # Dockerfile, docker-compose.yml, .env.example
└── scripts/                 # start.sh
```

---

## License

Copyright © 2026 Minnesota State University Moorhead, Department of Computer Science and Information Systems. All rights reserved. See [`LICENSE`](LICENSE) for terms.
