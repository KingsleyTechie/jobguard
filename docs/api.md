# REST API

Start the server:

```bat
pip install "jobguard[api] @ git+https://github.com/KingsleyTechie/jobguard"
jobguard serve --port 8000
```

Interactive documentation is at <http://localhost:8000/docs>. The model is loaded
on the first request (downloaded from the Hub the very first time).

## `GET /health`

```json
{"status": "ok", "model_loaded": false, "version": "1.0.0"}
```

## `GET /model`

```json
{"labels": ["Fake", "Invalid", "Real"], "device": "cpu", "max_length": 256,
 "parameters": 66955779, "base_model": "distilbert-base-uncased"}
```

## `POST /predict`

Send either free `text` or the structured fields (any subset of `title`,
`company_profile`, `company`, `description`, `requirements`, `benefits`). Fields
are joined in that training order.

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" \
  -d "{\"text\": \"URGENT! Pay a small processing fee to receive your starter kit.\"}"
```

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" \
  -d "{\"title\": \"Data Analyst\", \"description\": \"SQL and Python ...\"}"
```

Response:

```json
{
  "label": "Fake",
  "confidence": 0.9991,
  "probabilities": {"Fake": 0.9991, "Invalid": 0.0004, "Real": 0.0005},
  "red_flags": {"upfront_payment": ["processing fee", "starter kit"]}
}
```

`red_flags` lists lexicon phrases found in the text. They explain, they do not
decide: the label comes from the model alone.

## `POST /predict/batch`

```json
{"texts": ["first posting ...", "second posting ..."]}
```

Returns a list of prediction objects in the same order. 1 to 64 texts per call.

## Errors

| Code | Meaning |
|---|---|
| 422 | No non empty `text` or field, or an empty / oversized batch |
| 500 | Model could not be loaded (check `JOBGUARD_MODEL` and network access) |

## Python client

```python
import httpx

r = httpx.post("http://localhost:8000/predict", json={"text": "Hiring now!!"})
print(r.json()["label"])
```
