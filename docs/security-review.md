# Security review

The release candidate uses environment-based secrets, safe development-only defaults,
checksum-verified artifacts, bounded dashboard reads, request IDs, controlled administrative
transitions, and a restrictive generated-artifact ignore policy. The frontend does not embed
database, MLflow, Prefect, or Redis credentials.

Local Compose credentials are explicitly development-only. Debug mode and API documentation are
enabled for local development and must be disabled or restricted for deployment. Administrative
endpoints do not yet include a production identity provider, fine-grained authorization, CSRF
protection for cookie authentication, a managed WAF, or enterprise rate limiting. CORS defaults to
local dashboard origins. Operators must use a secrets manager, TLS termination, network policies,
backup/restore procedures, and access-control review before any production use.

Release verification checks tracked files for common secret patterns and ensures `.env`, raw data,
model artifacts, frontend dependencies/builds, caches, coverage, and browser traces remain ignored.
This is a portfolio security review, not an enterprise certification.

`npm audit` currently reports two high-severity package findings (`react-router` and its
`react-router-dom` dependency path) for
[GHSA-qwww-vcr4-c8h2](https://github.com/advisories/GHSA-qwww-vcr4-c8h2), a React Router React
Server Components action-endpoint CSRF bypass. The installed packages are
`react-router@7.18.1` and `react-router-dom@7.18.1`; the advisory lists `react-router` versions
before 8.3.0 as affected.

The affected code path is not reachable in NudgeIQ: it is a static Vite single-page application
using `BrowserRouter`, with no React Server Components, SSR, route actions, or server actions.
Backend administrative mutations still use explicit FastAPI endpoints and server-side transition
validation. The currently published `react-router@8.3.0` also requires Node 22 and React 19, while
`react-router-dom@8.3.0` is not published, so there is no bounded compatible patch for this Node
20/React 18 release candidate. Downgrading was also rejected because older 7.x versions expose
additional fixed advisories. The upgrade path is to move the SPA to a compatible React 19/Node 22
router stack when the DOM package is available, then rerun the complete frontend and browser suite.
Until then, any introduction of SSR, RSC, or router server actions is prohibited and requires a new
security review.
