# FastAPI review: a two-minute walkthrough

Python 3.11 or later is required. The API runs locally. A hosted deployment, API key, or retraining is not needed to demonstrate the supplied model.

## 1. Install and start

Open a terminal in the repository root, where `api.py` is located:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

On Windows, use `py -m venv .venv` and `.venv\Scripts\activate`. If the environment is already installed and active, only the final command is needed.

Wait for `Application startup complete`. Keep this terminal open.

## 2. Open the interactive API page

Visit **http://127.0.0.1:8000/docs** in a browser on the same computer.

1. Expand **POST /predict**.
2. Click **Try it out**.
3. Replace the request body with an example below.
4. Click **Execute** and inspect the response code and JSON body.

## 3. Check a legitimate SMS

Request:

```json
{"message": "Are we meeting at 6?"}
```

Expected response with the supplied artifact: **HTTP 200**.

```json
{
  "label": "ham",
  "probabilities": {
    "ham": 0.997616,
    "spam": 0.002384
  }
}
```

## 4. Check a promotional spam SMS

Request:

```json
{"message": "Congratulations, claim your free prize now"}
```

Expected response with the supplied artifact: **HTTP 200**.

```json
{
  "label": "spam",
  "probabilities": {
    "ham": 0.000393,
    "spam": 0.999607
  }
}
```

These are demonstration messages, not additional test-set measurements. Probabilities are model estimates and have not been validated as calibrated risk scores.

## 5. Check input validation

Submit each body separately:

| Request body | Expected response |
|---|---|
| `{"message": " "}` | HTTP 422: blank input rejected |
| `{"message": 42}` | HTTP 422: wrong type rejected |
| `{"message": null}` | HTTP 422: null rejected |
| `{}` | HTTP 422: required field missing |

For whitespace-only text, the response includes `message must contain non-whitespace text`. Other invalid inputs are validated by the request schema; exact validation details can vary by dependency version.

## Optional: verify without using a browser

In a second terminal:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"message":"Are we meeting at 6?"}'
```

This shell example uses macOS/Linux syntax. On Windows, the interactive documentation page is the simplest option.

The automated verification also exercises HTTP request handling:

```bash
python -m pip install -r requirements-test.txt
python verify.py
```

Its API check uses HTTPX's ASGI transport to exercise the application in process; it does not require a running server or an available network port.

## Stop or troubleshoot

- **Stop:** press Ctrl+C in the server terminal.
- **Port 8000 already in use:** start with `--port 8001` and open `http://127.0.0.1:8001/docs`.
- **Module not found:** activate the environment and install `requirements.txt` using the same Python interpreter.
- **Model missing:** keep `model.joblib` beside `api.py` and `predict.py`, or run `python train.py` to regenerate it.
- **Version mismatch:** use the versions recorded in `environment.json`, or retrain with the installed compatible dependencies.

The endpoint loads the saved preprocessing/classifier pipeline. A prediction transforms the new message and scores it; it does not fit TF-IDF or retrain the classifier.
