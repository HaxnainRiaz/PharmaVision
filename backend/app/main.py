"""FastAPI application entrypoint for Edge Vision."""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from backend.app.api.router import router as api_router
from backend.app.cameras.manager import camera_manager
from backend.app.core.config import BASE_DIR, ensure_directories, settings
from backend.app.core.hardware import get_system_snapshot
from backend.app.core.logging_config import setup_logging
from backend.app.db.database import init_db
from backend.app.vision.inference import shared_engine

setup_logging()
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    ensure_directories()
    init_db()
    # Attempt lazy warmup of baseline model without failing startup if weights aren't present yet
    loaded = shared_engine.ensure_loaded()
    logger.info("Edge Vision starting (profile=%s, model_loaded=%s)", settings.active_profile_name, loaded)
    yield
    camera_manager.stop_all()
    logger.info("Edge Vision stopped cleanly.")


app = FastAPI(
    title="Edge Vision — Retail Intelligence & Loss Prevention",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(api_router)


@app.websocket("/ws/telemetry")
async def ws_telemetry(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            await websocket.send_json({
                "hardware": get_system_snapshot(),
                "inference": shared_engine.status(),
                "cameras": camera_manager.get_all_telemetry(),
            })
            await asyncio.sleep(2.0)
    except WebSocketDisconnect:
        pass
    except Exception:
        pass


@app.get("/mobile-pair/{token}", response_class=HTMLResponse)
def mobile_pair_page(token: str) -> str:
    """Lightweight mobile browser page for QR pairing with snapshot/camera fallback."""
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Edge Vision — Mobile Camera Pairing</title>
<style>
body {{ font-family: system-ui, sans-serif; background:#0f172a; color:#e2e8f0; margin:0; padding:20px; text-align:center; }}
.card {{ max-width:420px; margin:0 auto; background:#1e293b; border-radius:12px; padding:20px; }}
button, input[type=file] {{ width:100%; padding:12px; margin-top:12px; border-radius:8px; border:0; background:#0284c7; color:#fff; font-size:16px; }}
.status {{ margin-top:12px; font-size:14px; color:#94a3b8; }}
video {{ width:100%; border-radius:8px; margin-top:12px; background:#000; }}
</style>
</head>
<body>
<div class="card">
  <h2>Edge Vision Mobile Camera</h2>
  <p style="font-size:13px;color:#94a3b8;">Pair token: <code>{token[:10]}...</code></p>
  <video id="v" autoplay playsinline muted></video>
  <button id="startBtn">Start Live Camera (HTTPS required)</button>
  <p style="font-size:12px;color:#94a3b8;margin-top:14px;">On plain HTTP LAN connections, browsers block live WebRTC. Use the capture upload fallback below:</p>
  <input id="fileInput" type="file" accept="image/*" capture="environment">
  <div class="status" id="st">Ready</div>
</div>
<script>
const token = "{token}";
const st = document.getElementById('st');
const v = document.getElementById('v');
async function sendBlob(blob) {{
  const fd = new FormData();
  fd.append('file', blob, 'frame.jpg');
  const r = await fetch(`/api/pairing/${{token}}/frame`, {{ method:'POST', body: fd }});
  const j = await r.json();
  if (!r.ok) {{ st.textContent = j.detail || 'Upload error'; return; }}
  st.textContent = `Sent OK • Tracks: ${{(j.tracks||[]).length}} • Latency: ${{j.latency_ms||0}}ms`;
}}
document.getElementById('fileInput').addEventListener('change', (e) => {{
  const f = e.target.files[0];
  if (f) sendBlob(f);
}});
document.getElementById('startBtn').addEventListener('click', async () => {{
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {{
    st.textContent = 'Live camera blocked on HTTP. Use the capture button below.';
    return;
  }}
  try {{
    const stream = await navigator.mediaDevices.getUserMedia({{ video: {{ facingMode: 'environment' }} }});
    v.srcObject = stream;
    const c = document.createElement('canvas');
    setInterval(() => {{
      if (v.videoWidth > 0) {{
        c.width = 640; c.height = Math.round(v.videoHeight * (640 / v.videoWidth));
        c.getContext('2d').drawImage(v, 0, 0, c.width, c.height);
        c.toBlob((b) => {{ if (b) sendBlob(b); }}, 'image/jpeg', 0.72);
      }}
    }}, 1200);
  }} catch (err) {{ st.textContent = 'Camera error: ' + err.message; }}
}});
</script>
</body></html>"""


# Serve built React SPA when present
FRONTEND_DIST: Path = BASE_DIR / "frontend" / "dist"
if FRONTEND_DIST.exists():
    assets_dir = FRONTEND_DIST / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str):
        if full_path.startswith("api/") or full_path.startswith("ws/"):
            return HTMLResponse("Not found", status_code=404)
        candidate = FRONTEND_DIST / full_path
        if full_path and candidate.is_file():
            return FileResponse(str(candidate))
        return FileResponse(str(FRONTEND_DIST / "index.html"))
