# Deploying api.py

Two ways to run the service; both serve the same `api:app`.

## Option A: systemd (current production setup)

`deploy/myheartrisk-api.service` runs `uvicorn` directly out of the `mimic`
mamba env. Install with:

```bash
sudo cp deploy/myheartrisk-api.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now myheartrisk-api
```

## Option B: Docker

```bash
docker build -t myheartrisk-api .
docker run -p 8000:8000 \
  -e ALLOWED_ORIGINS=https://myheartrisk.app \
  -e API_KEY=<shared secret> \
  myheartrisk-api
```

The image bakes in whatever `check_point/` contains at build time; rebuild
to pick up a new checkpoint, or bind-mount a different `check_point/` +
set `FLOW_CHECKPOINT` to override.

## Environment variables (both options)

| Variable | Default | Effect |
|---|---|---|
| `FLOW_CHECKPOINT` | `check_point/myrun_flow_es_flow_model_best.pth.tar` | Which checkpoint to serve. |
| `ALLOWED_ORIGINS` | *(empty = deny all)* | Comma-separated webapp origins allowed to call the API from a browser (CORS). |
| `API_KEY` | *(unset = auth disabled)* | Shared secret required in the `X-API-Key` header for `/predict` and `/model-info`. `/health` always stays open for load-balancer probes. |
| `MAX_UPLOAD_BYTES` | `209715200` (200 MB) | Reject `/predict` uploads larger than this (413). |
| `MAX_FRAMES` | `2000` | Truncate decoded video/DICOM frames at this count, so an oversized file can't be decoded fully into memory. |

## Not handled by `api.py` itself

- **TLS/HTTPS** — terminate it at a reverse proxy (nginx/Caddy) in front of
  either option above; `api.py` speaks plain HTTP.
- **Full audit/compliance logging** — `api.py` logs one structured line per
  `/predict` call (client IP, filename, frame count, score, no raw file/pixel
  content) via the stdlib `logging` module to stdout/systemd journal. Routing
  that to a durable compliance log store is a deployment-environment
  decision, not something built into the app.
