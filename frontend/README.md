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

Use Node 24.x for development and validation. Use `npm ci` to install the exact
locked dependency versions. The mock demo does not need Python, EEG datasets, or a backend.

## Modes
- **Mock demo** (default): runs fully in the browser via `src/lib/mock/engine.ts`, which plays the
  backend role (gating, persistence, cooldowns, action lifecycle) and emits contract-shaped events.
  Fixtures: `mock-walkthrough-3min`, `mock-low-confidence`, `mock-connection-loss`, `mock-action-failure`.
  Resets on full page reload. Replay speed 1×/2×/4× (lifetimes and cooldowns scale with speed).
- **EEG replay**: `src/lib/provider/http.ts` calls the FastAPI `/api/v1` endpoints + SSE stream.
  The backend is not included yet. To configure its URL, copy `.env.example` to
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
