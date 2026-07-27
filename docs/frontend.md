# Dashboard

The Milestone 9 dashboard is a React 18 and TypeScript single-page application built with Vite. Node
20.19 or later in the Node 20 line is required (`nvm use`). Nginx serves the production bundle and
proxies `/api/*` to FastAPI. The API remains independently deployable.

Routes cover overview, recommendation inspection, experiments, promotions, models, monitoring,
alerts, shadow deployments, replay, pipelines, system health, architecture, and project boundaries.
Every asynchronous page has loading, empty, and error states. Status labels include text and ARIA
labels rather than relying on color; keyboard focus is visible; mobile navigation is collapsible.

The recommendation explorer shows item identity, category, popularity band, retrieval sources and
ranks, relative ranker score, assignment, all model/configuration versions, promotion economics,
fallback and latency state, plus raw technical provenance. It can submit idempotent linked click,
cart, purchase, promotion-impression, promotion-click, and redemption events.

Run locally:

```sh
cd frontend
npm ci
npm run lint
npm run typecheck
npm test
npm run build
npm run dev
```

Generated `node_modules`, build, coverage, Playwright report, trace, and video paths are ignored.
