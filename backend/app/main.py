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


@app.websocket("/ws/detections/{camera_id}")
async def ws_camera_detections(websocket: WebSocket, camera_id: str):
    """Decoupled normalized bounding-box metadata stream (no Base64/JPEG frame transport)."""
    await websocket.accept()
    try:
        while True:
            worker = camera_manager.get_worker(camera_id)
            if worker:
                await websocket.send_json(worker.get_latest_detections_meta())
            else:
                await websocket.send_json({"camera_id": camera_id, "timestamp": 0, "boxes": []})
            await asyncio.sleep(0.25)
    except WebSocketDisconnect:
        pass
    except Exception:
        pass


@app.get("/mobile-pair/{token}", response_class=HTMLResponse)
def mobile_pair_page(token: str) -> str:
    """Secure mobile browser camera page with front/rear toggle, resolution picker, and status indicators."""
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Edge Vision Camera</title>
<style>
body {{ font-family: system-ui, sans-serif; background:#0b1120; color:#e5e7eb; margin:0; padding:16px; }}
.card {{ max-width:440px; margin:0 auto; background:#111827; border:1px solid #1f2937; border-radius:12px; padding:18px; }}
h2 {{ margin:0 0 6px; font-size:18px; }}
.pill {{ display:inline-block; padding:4px 10px; border-radius:999px; font-size:12px; background:#1e293b; color:#94a3b8; margin-bottom:10px; }}
.pill.ok {{ background:rgba(34,197,94,0.18); color:#86efac; }}
.pill.err {{ background:rgba(239,68,68,0.2); color:#fca5a5; }}
.row {{ display:flex; gap:8px; margin-top:10px; }}
button, select, input[type=file] {{ flex:1; padding:10px; border-radius:8px; border:1px solid #334155; background:#1e293b; color:#fff; font-size:14px; }}
button.primary {{ background:#0284c7; border:0; font-weight:600; }}
button.stop {{ background:#b91c1c; border:0; }}
video {{ width:100%; border-radius:8px; margin-top:12px; background:#000; object-fit:contain; max-height:55vh; }}
.status {{ margin-top:10px; font-size:13px; color:#94a3b8; }}
</style>
</head>
<body>
<div class="card">
  <h2>Edge Vision Camera</h2>
  <div id="pill" class="pill">Waiting</div>
  <div class="row">
    <select id="facing"><option value="environment">Rear Camera</option><option value="user">Front Camera</option></select>
    <select id="res"><option value="640x480">640×480</option><option value="1280x720">1280×720</option></select>
  </div>
  <div class="row">
    <button id="startBtn" class="primary">Start Camera</button>
    <button id="stopBtn" class="stop">Stop</button>
  </div>
  <video id="v" autoplay playsinline muted></video>
  <div class="status" id="st">Ready — tap Start Camera to stream over HTTPS.</div>
  <div style="margin-top:12px;font-size:12px;color:#64748b;">Fallback snapshot upload (if camera API is restricted):</div>
  <input id="fileInput" type="file" accept="image/*" capture="environment" style="width:100%;margin-top:6px;">
</div>
<script>
const token = "{token}";
const st = document.getElementById('st');
const pill = document.getElementById('pill');
const v = document.getElementById('v');
let stream = null;
let timer = null;
let inFlight = false;

function setStatus(label, cls, msg) {{
  pill.textContent = label;
  pill.className = 'pill ' + (cls || '');
  if (msg) st.textContent = msg;
}}

async function sendBlob(blob) {{
  if (inFlight) return;
  inFlight = true;
  try {{
    const fd = new FormData();
    fd.append('file', blob, 'frame.jpg');
    const r = await fetch(`/api/pairing/${{token}}/frame`, {{ method:'POST', body: fd }});
    const j = await r.json();
    if (!r.ok) {{ setStatus('Error', 'err', j.detail || 'Upload error'); return; }}
    setStatus('Analyzing', 'ok', `Streaming OK • Tracks: ${{(j.tracks||[]).length}} • AI: ${{j.latency_ms||0}}ms`);
  }} catch (e) {{
    setStatus('Disconnected', 'err', 'Network error: ' + e.message);
  }} finally {{
    inFlight = false;
  }}
}}

function stopCam() {{
  if (timer) {{ clearInterval(timer); timer = null; }}
  if (stream) {{ stream.getTracks().forEach(t => t.stop()); stream = null; }}
  v.srcObject = null;
  setStatus('Disconnected', '', 'Camera stopped.');
}}

document.getElementById('stopBtn').addEventListener('click', stopCam);
document.getElementById('fileInput').addEventListener('change', (e) => {{
  const f = e.target.files[0];
  if (f) sendBlob(f);
}});
document.getElementById('startBtn').addEventListener('click', async () => {{
  stopCam();
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {{
    setStatus('Error', 'err', 'Browser blocked camera. Ensure you opened the HTTPS QR link and tapped Proceed.');
    return;
  }}
  const [rw, rh] = document.getElementById('res').value.split('x').map(Number);
  const facing = document.getElementById('facing').value;
  try {{
    stream = await navigator.mediaDevices.getUserMedia({{
      video: {{ facingMode: {{ ideal: facing }}, width: {{ ideal: rw }}, height: {{ ideal: rh }} }},
      audio: false
    }});
    v.srcObject = stream;
    setStatus('Streaming', 'ok', 'Camera connected. Sending frames for analysis...');
    const c = document.createElement('canvas');
    timer = setInterval(() => {{
      if (v.videoWidth > 0) {{
        const maxW = 640;
        const sc = Math.min(1, maxW / v.videoWidth);
        c.width = Math.round(v.videoWidth * sc);
        c.height = Math.round(v.videoHeight * sc);
        c.getContext('2d').drawImage(v, 0, 0, c.width, c.height);
        c.toBlob((b) => {{ if (b) sendBlob(b); }}, 'image/jpeg', 0.72);
      }}
    }}, 800);
  }} catch (err) {{
    setStatus('Error', 'err', 'Camera error: ' + err.message);
  }}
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
