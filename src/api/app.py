from __future__ import annotations

from pathlib import Path
from typing import List, Dict, Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .scoring import score_addresses

app = FastAPI(title="Tairo AI — Sybil Detector API", version="0.1.0")


class ScoreRequest(BaseModel):
    addresses: List[str]


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.post("/score")
def score(req: ScoreRequest) -> Dict[str, Any]:
    if not req.addresses:
        raise HTTPException(status_code=400, detail="addresses list must not be empty")
    results = score_addresses(req.addresses)
    return results


# Serve static dashboard
static_dir = Path("src") / "dashboard" / "static"
if static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(static_dir), html=True), name="static")


@app.get("/", response_class=HTMLResponse)
def root() -> str:
    return f"""
    <html>
      <head><title>Tairo AI — Sybil Detector</title></head>
      <body>
        <h3>Sybil Detector API</h3>
        <p>Try <a href="/docs">/docs</a> or open the <a href="/static/index.html">Dashboard</a>.</p>
      </body>
    </html>
    """

