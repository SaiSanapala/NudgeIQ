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

`npm audit` currently reports two high-severity React Router advisories in React Server Components
action handling. This dashboard is a client-only Vite SPA and does not enable React Router RSC,
server actions, or SSR, so the vulnerable paths are not exposed by this application. The finding is
still documented and should be reevaluated when a patched compatible release is available.
