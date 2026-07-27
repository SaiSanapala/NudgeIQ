# Release candidate checklist

- [ ] Node 20 and Python 3.12 are active.
- [ ] `make verify-release` passes.
- [ ] Alembic upgrade, downgrade, and re-upgrade pass.
- [ ] Docker API, PostgreSQL, Redis, Prefect, MLflow, and frontend are healthy.
- [ ] Deterministic demo setup and verification pass twice.
- [ ] Playwright passes without significant console errors.
- [ ] Screenshots reflect the current seeded build.
- [ ] Dependency and secret reviews are recorded.
- [ ] Generated artifacts are untracked.
- [ ] Claims distinguish synthetic, replay, offline, and local evidence.
- [ ] No release tag is created until the final Milestone 9 audit.
