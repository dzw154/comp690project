# Neuroadaptive Assistant — Dashboard (frontend mock-up)

Next.js 15 · React 19 · TypeScript · Tailwind 4 · Recharts. Implements the first frontend
increment from [Dashboard user flow](../docs/dashboard-user-flow.md) against the
[Data model contract](../docs/Data%20Model%20Contract.md) (v0.1).

From the repository root:

```bash
cd frontend
npm ci
npm run dev        # http://localhost:3000
```

Use Node 24.x for development and validation (pinned in `.nvmrc` and `package.json` "engines";
ESLint does not start on Node 20). Use `npm ci` to install the exact locked dependency versions.

Installing Node 24 next to an existing Node:

| OS | Install | Use it |
|---|---|---|
| macOS (Homebrew) | `brew install node@24` | `export PATH="/opt/homebrew/opt/node@24/bin:$PATH"` (add to `~/.zshrc` to keep it) |
| macOS / Linux (nvm) | `nvm install 24` | `nvm use` in `frontend/` (reads `.nvmrc`) |
| Windows | the v24.x installer from nodejs.org (the current LTS may be a newer major), or nvm-windows: `nvm install 24` | `nvm use 24`; in a new terminal `node --version` should print v24 |

After switching Node versions, run `npm ci` again so `node_modules` is rebuilt for it. The mock demo does not need Python, EEG datasets, or a backend.

## Modes
- **Mock demo** (default): runs fully in the browser via `src/lib/mock/engine.ts`, which plays the
  backend role (gating, persistence, cooldowns, action lifecycle) and emits contract-shaped events.
  Fixtures: `mock-walkthrough-3min`, `mock-low-confidence`, `mock-connection-loss`, `mock-action-failure`.
  Resets on full page reload. Replay speed 1×/2×/4× (lifetimes and cooldowns scale with speed).
- **EEG replay**: `src/lib/provider/http.ts` calls the FastAPI `/api/v1` endpoints + SSE stream.
  Start it from the repo root with `.venv/bin/python -m uvicorn backend.main:app --port 8000`
  (see `../backend/README.md`). To configure its URL, copy `.env.example` to
  `.env.local` and set `NEXT_PUBLIC_API_BASE` (default `http://localhost:8000/api/v1`).

## Layout
| Path | Purpose |
| --- | --- |
| `src/lib/contract/` | TypeScript types and display labels mirroring the Data Model Contract |
| `src/lib/provider/` | Shared `DataProvider` interface, mock and HTTP implementations |
| `src/lib/session/useSession.ts` | Session state: dedupe by `seq`, gap/reconnect catch-up, feed, selectors |
| `src/app/` | Routes: `/`, `/sessions/[id]`, `/sessions/[id]/summary` |
| `src/components/session/` | Header/controls, prediction & joint-state cards, timeline, action panel, feed, drawer |

UI components never infer states or apply policy; they render what the provider sends.

## Checks and production build

Run from `frontend/`:

```bash
npm run lint
npm run build
npm start
```

The production build downloads the Geist fonts from Google Fonts and needs network access.
Dependencies, build output, local environment files, and TypeScript caches are ignored by Git.
