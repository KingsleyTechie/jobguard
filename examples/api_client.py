"""Call a running JobGuard API (start it with: jobguard serve)."""

import httpx

URL = "http://localhost:8000"

print(httpx.get(f"{URL}/health").json())
r = httpx.post(f"{URL}/predict", json={
    "title": "Customer Service Representative",
    "description": "Answer customer calls and emails. Full training provided.",
    "benefits": "Paid leave, health insurance",
})
print(r.json())
r = httpx.post(f"{URL}/predict/batch", json={"texts": ["Hiring now!!", "Pay the registration fee to start."]})
for p in r.json():
    print(p["label"], p["confidence"])
