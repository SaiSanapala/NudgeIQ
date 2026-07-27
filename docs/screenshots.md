# Screenshot workflow

Screenshots are captured only from the seeded Docker demo:

```sh
docker compose up -d --build
make demo-setup
cd frontend
npm run screenshots
```

Capture overview, recommendation explorer, experiment detail, feature drift, alert detail, shadow
comparison, replay detail, and architecture at a 1440×900 viewport. Optimize PNGs before placing
them in `docs/images/`; do not commit Playwright traces, videos, or raw oversized captures.

The images are local synthetic/replay evidence and must not be labeled as production traffic.
