## API checks (Part E task 1)

Command: `python tests/api_checks.py` (exit status 0)

```
PASS: GET /, /health and /info return 200
PASS: POST /predict/eta, /predict/cancel-risk and /support/ask return 200 for valid input
PASS: invalid bodies (items = 0, weather = snow) return 422
PASS: API equals offline pipeline on 5 test rows (max ETA difference 0.00e+00, max cancel-probability difference 1.11e-16; limit 1e-9)
PASS: injection attempt to /support/ask is refused: I can't help with that request.
PASS: an out-of-scope question gets the exact refusal text
PASS: both saved pipelines start with build_features
ALL API CHECKS PASSED
```

## Release gates (Part E task 3)

Passing run: `python mlops/pipeline_gates.py` (exit status 0)

```
data gate: PASS
   - feature count is 19 as expected
   - no missing values after the pipeline's imputation
   - target `cancelled` is binary
   - no constant feature
   - minority-class share 0.065 is at least 0.05
model gate: PASS
   - ETA RMSE 4.91 is 66.7% below baseline 14.75 (needs 30%)
   - predicted probabilities contain no NaN
   - cancel-risk PR-AUC 0.331 is at least twice the positive rate (0.131)
output gate: PASS
   - cancel-risk labels are only 0 or 1
   - all ETA predictions are positive
RELEASE GATES: PASSED
```

Deliberately failing run (a copy of the training data in which distance_km is constant): `python mlops/pipeline_gates.py --train-path <copy>` (exit status 1)

```
data gate: FAIL
   - feature count is 19 as expected
   - no missing values after the pipeline's imputation
   - target `cancelled` is binary
   - constant feature(s): distance_km, distance_band
   - minority-class share 0.065 is at least 0.05
model gate: PASS
   - ETA RMSE 4.91 is 66.7% below baseline 14.75 (needs 30%)
   - predicted probabilities contain no NaN
   - cancel-risk PR-AUC 0.331 is at least twice the positive rate (0.131)
output gate: PASS
   - cancel-risk labels are only 0 or 1
   - all ETA predictions are positive
RELEASE GATES: FAILED
```

The 5 percent minority-class threshold is configurable (`--min-minority`) because cancellation is a naturally rare event: a fixed high floor would reject a healthy dataset, so the floor only guards against broken or empty data.

## Latency and structured logs (Part E task 4)

200 simulated requests (100 to `/predict/eta`, 100 to `/predict/cancel-risk`) through the FastAPI test client.

| requests | errors | P50 (ms) | P95 (ms) | P99 (ms) | share flagged, last 100 cancel-risk predictions |
|---|---|---|---|---|---|
| 200 | 0 | 8.685 | 17.545 | 35.207 | 0.240 |

The P99 matters more than the average because it is the experience of the slowest 1 in 100 requests: an average can look fine while those unlucky customers hit time-outs.

20 sample lines of `logs/predictions.jsonl` (each line has only timestamp, model version, endpoint, prediction, confidence and latency; never the request body or personal data):

```
{"timestamp": "2026-12-19T23:30:41.744086+00:00", "model_version": "eta-621d45a3", "endpoint": "/predict/eta", "prediction": 49.44, "confidence": null, "latency_ms": 65.94}
{"timestamp": "2026-12-19T23:30:41.975395+00:00", "model_version": "eta-621d45a3", "endpoint": "/predict/eta", "prediction": 36.15, "confidence": null, "latency_ms": 10.468}
{"timestamp": "2026-12-19T23:30:42.129825+00:00", "model_version": "eta-621d45a3", "endpoint": "/predict/eta", "prediction": 58.96, "confidence": null, "latency_ms": 8.227}
{"timestamp": "2026-12-19T23:30:42.282465+00:00", "model_version": "eta-621d45a3", "endpoint": "/predict/eta", "prediction": 42.83, "confidence": null, "latency_ms": 7.881}
{"timestamp": "2026-12-19T23:30:42.459131+00:00", "model_version": "eta-621d45a3", "endpoint": "/predict/eta", "prediction": 49.69, "confidence": null, "latency_ms": 10.152}
{"timestamp": "2026-12-19T23:30:42.628669+00:00", "model_version": "eta-621d45a3", "endpoint": "/predict/eta", "prediction": 69.43, "confidence": null, "latency_ms": 11.406}
{"timestamp": "2026-12-19T23:30:42.794680+00:00", "model_version": "eta-621d45a3", "endpoint": "/predict/eta", "prediction": 43.18, "confidence": null, "latency_ms": 13.552}
{"timestamp": "2026-12-19T23:30:42.927923+00:00", "model_version": "eta-621d45a3", "endpoint": "/predict/eta", "prediction": 46.85, "confidence": null, "latency_ms": 10.688}
{"timestamp": "2026-12-19T23:30:43.093563+00:00", "model_version": "eta-621d45a3", "endpoint": "/predict/eta", "prediction": 90.78, "confidence": null, "latency_ms": 6.503}
{"timestamp": "2026-12-19T23:30:43.195717+00:00", "model_version": "eta-621d45a3", "endpoint": "/predict/eta", "prediction": 48.88, "confidence": null, "latency_ms": 6.472}
{"timestamp": "2026-12-19T23:30:43.294692+00:00", "model_version": "eta-621d45a3", "endpoint": "/predict/eta", "prediction": 30.65, "confidence": null, "latency_ms": 6.8}
{"timestamp": "2026-12-19T23:30:43.425425+00:00", "model_version": "eta-621d45a3", "endpoint": "/predict/eta", "prediction": 46.38, "confidence": null, "latency_ms": 10.842}
{"timestamp": "2026-12-19T23:30:43.684407+00:00", "model_version": "eta-621d45a3", "endpoint": "/predict/eta", "prediction": 52.36, "confidence": null, "latency_ms": 7.282}
{"timestamp": "2026-12-19T23:30:43.833028+00:00", "model_version": "eta-621d45a3", "endpoint": "/predict/eta", "prediction": 43.11, "confidence": null, "latency_ms": 19.227}
{"timestamp": "2026-12-19T23:30:43.986212+00:00", "model_version": "eta-621d45a3", "endpoint": "/predict/eta", "prediction": 25.09, "confidence": null, "latency_ms": 7.526}
{"timestamp": "2026-12-19T23:30:44.113977+00:00", "model_version": "eta-621d45a3", "endpoint": "/predict/eta", "prediction": 50.3, "confidence": null, "latency_ms": 12.263}
{"timestamp": "2026-12-19T23:30:44.314838+00:00", "model_version": "eta-621d45a3", "endpoint": "/predict/eta", "prediction": 61.71, "confidence": null, "latency_ms": 10.59}
{"timestamp": "2026-12-19T23:30:44.435308+00:00", "model_version": "eta-621d45a3", "endpoint": "/predict/eta", "prediction": 55.46, "confidence": null, "latency_ms": 6.597}
{"timestamp": "2026-12-19T23:30:44.537250+00:00", "model_version": "eta-621d45a3", "endpoint": "/predict/eta", "prediction": 54.71, "confidence": null, "latency_ms": 7.151}
{"timestamp": "2026-12-19T23:30:44.659444+00:00", "model_version": "eta-621d45a3", "endpoint": "/predict/eta", "prediction": 44.18, "confidence": null, "latency_ms": 6.7}
```

## Docker (Part E task 2)

Docker could not be installed on this machine, so the image build could not be executed. The `Dockerfile` (slim Python base, working directory, requirements installed before the code is copied, Uvicorn on port 8000 with host 0.0.0.0) and `.dockerignore` are committed and graded by reading. The same API was run locally with Uvicorn (`uvicorn app.main:app --port 8000`) and exercised through the test client in `tests/api_checks.py` (see above).
