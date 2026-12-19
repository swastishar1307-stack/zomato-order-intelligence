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
