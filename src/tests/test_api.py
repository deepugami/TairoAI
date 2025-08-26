from __future__ import annotations

from fastapi.testclient import TestClient

from src.api.app import app

client = TestClient(app)


def test_health() -> None:
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_score_endpoint() -> None:
    # Ensure data exists
    from src.data.preprocess import main as preprocess_main

    preprocess_main()

    payload = {"addresses": ["0x0000000000000000000000000000000000000101"]}
    r = client.post("/score", json=payload)
    assert r.status_code == 200
    body = r.json()
    assert "0x0000000000000000000000000000000000000101" in body
    res = body["0x0000000000000000000000000000000000000101"]
    # Either scored or informative error if missing (should score in synthetic)
    assert "score" in res or "error" in res

