# Model Serving (FastAPI + Docker)

Ships the trained next-bar direction model (`src/ml`) as an HTTP service. This is
about **deployment**, not modeling — the model is unchanged; it's wrapped behind
an API and containerized so it can run anywhere.

## Endpoints

| Method | Path | Purpose |
|--------|------|---------|
| `GET` | `/health` | Liveness/readiness probe |
| `GET` | `/model` | Loaded-model metadata (name, features, train size) |
| `POST` | `/predict` | `{"prices": [...]}` → `{"signal", "prob_up", ...}` |

`POST /predict` expects at least 60 recent close prices (oldest → newest); it
builds the same causal features used in backtesting and returns the model's call
for the **next** bar.

```jsonc
// request
{ "prices": [412.1, 410.8, 413.5, /* ... >= 60 values ... */ ] }
// response
{ "signal": 1, "prob_up": 0.57, "model": "ml_logistic", "horizon": 1, "n_prices": 160 }
```

## Run locally

```bash
pip install -r requirements.txt -r requirements-serve.txt

# Option A: train an artifact on real data, then serve it
python scripts/train_model.py --model ml_gradient_boost --symbol SPY --period 10y --out model.joblib
MODEL_PATH=model.joblib uvicorn src.serving.app:app --reload

# Option B: just run — the app trains a default model on a synthetic series at startup
uvicorn src.serving.app:app
```

## Run with Docker

```bash
docker build -t finlib-serve forecast
docker run --rm -p 8000:8000 finlib-serve

curl localhost:8000/health
curl localhost:8000/model
```

The image bakes a default model (trained offline on a deterministic synthetic
series) so it starts with no network access. Point `MODEL_PATH` at a mounted
artifact to serve a model trained on real data instead.

## Design notes

- **No lookahead at serve time** — features use only the prices in the request,
  all backward-looking; the model is never refit on the request.
- **torch-free** — the service uses the scikit-learn models, so the image stays
  small and fast to start.
- **Self-contained & tested** — `tests/test_serving.py` exercises every endpoint
  in-process via FastAPI's `TestClient`; CI builds the image and probes it.
