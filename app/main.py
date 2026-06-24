from __future__ import annotations

import asyncio
import base64
import os
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from starlette.middleware.sessions import SessionMiddleware

from .detector import PPEDetector

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

ADMIN_USERNAME = os.getenv("ADMIN_USERNAME", "admin")
ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", "admin123")
SECRET_KEY = os.getenv("SECRET_KEY", "change-this-secret-key")

UPLOAD_DIR = BASE_DIR / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)

app = FastAPI(title="KitchenWala PPE Monitoring")
app.add_middleware(SessionMiddleware, secret_key=SECRET_KEY, same_site="lax")
app.mount("/static", StaticFiles(directory=BASE_DIR / "app" / "static"), name="static")
app.mount("/evidence", StaticFiles(directory=BASE_DIR / "evidence"), name="evidence")
templates = Jinja2Templates(directory=BASE_DIR / "app" / "templates")

detector = PPEDetector(BASE_DIR)
state = {
    "video_path": None,
    "stop_video": False,
}


class FramePayload(BaseModel):
    image: str


def is_authed(request: Request) -> bool:
    return bool(request.session.get("authenticated"))


def decode_data_uri(data_uri: str) -> np.ndarray:
    if "," in data_uri:
        data_uri = data_uri.split(",", 1)[1]
    data = base64.b64decode(data_uri)
    arr = np.frombuffer(data, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("Invalid frame image")
    return frame


@app.get("/", response_class=HTMLResponse)
async def login_page(request: Request):
    if is_authed(request):
        return RedirectResponse("/dashboard", status_code=303)
    return templates.TemplateResponse("login.html", {"request": request, "error": None})


@app.post("/login")
async def login(request: Request, username: str = Form(...), password: str = Form(...)):
    if username == ADMIN_USERNAME and password == ADMIN_PASSWORD:
        request.session["authenticated"] = True
        return RedirectResponse("/dashboard", status_code=303)
    return templates.TemplateResponse("login.html", {"request": request, "error": "Invalid username or password."}, status_code=401)


@app.get("/logout")
async def logout(request: Request):
    request.session.clear()
    return RedirectResponse("/", status_code=303)


@app.get("/dashboard", response_class=HTMLResponse)
async def dashboard(request: Request):
    if not is_authed(request):
        return RedirectResponse("/", status_code=303)
    return templates.TemplateResponse("dashboard.html", {"request": request})


@app.get("/api/status")
async def api_status():
    return {"model_loaded": detector.loaded, "model_errors": detector.model_errors, "stats": detector.last_stats}


@app.post("/api/reset")
async def api_reset():
    detector.reset_session()
    state["stop_video"] = True
    return {"ok": True}


@app.post("/api/image")
async def analyze_image(file: UploadFile = File(...)):
    content = await file.read()
    arr = np.frombuffer(content, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        return JSONResponse({"ok": False, "error": "Could not read uploaded image."}, status_code=400)
    result = detector.process_frame(frame, camera="CAM 1", save_evidence=True, single_image=True)
    return {"ok": True, "image": result["image"], "stats": result["stats"], "logs": result["logs"], "violations": result["violations"]}


@app.post("/api/frame")
async def analyze_frame(payload: FramePayload):
    frame = decode_data_uri(payload.image)
    result = detector.process_frame(frame, camera="CAM 1", save_evidence=True, single_image=False)
    return {"ok": True, "image": result["image"], "stats": result["stats"], "logs": result["logs"], "violations": result["violations"]}


@app.post("/api/video/upload")
async def upload_video(file: UploadFile = File(...)):
    detector.reset_session()
    state["stop_video"] = False
    suffix = Path(file.filename or "uploaded_video.mp4").suffix or ".mp4"
    path = UPLOAD_DIR / f"current_video{suffix}"
    with path.open("wb") as f:
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
    state["video_path"] = str(path)
    return {"ok": True, "filename": path.name}


@app.post("/api/video/stop")
async def stop_video():
    state["stop_video"] = True
    return {"ok": True}


def mjpeg_generator(video_path: str):
    """Stream uploaded video with frame skipping for lower latency.

    PROCESS_EVERY_N_FRAMES=5 means the app processes one frame, then skips
    the next four raw frames. This greatly reduces YOLO workload while still
    keeping the displayed feed inside the webpage and responsive.
    """
    cap = cv2.VideoCapture(video_path)
    process_every_n_frames = max(1, int(os.getenv("PROCESS_EVERY_N_FRAMES", "5")))
    jpeg_quality = int(os.getenv("STREAM_JPEG_QUALITY", "70"))
    frame_count = 0

    try:
        while cap.isOpened() and not state.get("stop_video"):
            ok, frame = cap.read()
            if not ok:
                break

            frame_count += 1

            # Skip raw frames before inference to reduce lag.
            if process_every_n_frames > 1 and frame_count % process_every_n_frames != 1:
                continue

            result = detector.process_frame(
                frame,
                camera="CAM 1",
                save_evidence=True,
                single_image=False,
            )
            annotated = result["annotated_frame"]

            ok, buffer = cv2.imencode(
                ".jpg",
                annotated,
                [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality],
            )
            if not ok:
                continue

            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n"
                + buffer.tobytes()
                + b"\r\n"
            )

            # Small yield to keep the server responsive without forcing a slow FPS.
            cv2.waitKey(1)
    finally:
        cap.release()
        state["stop_video"] = False


@app.get("/api/video/stream")
async def video_stream():
    path = state.get("video_path")
    if not path or not Path(path).exists():
        return JSONResponse({"ok": False, "error": "No video uploaded."}, status_code=400)
    return StreamingResponse(mjpeg_generator(path), media_type="multipart/x-mixed-replace; boundary=frame")


@app.get("/api/logs")
async def api_logs():
    return {"ok": True, "logs": detector.logs[:100], "stats": detector.last_stats}


@app.get("/api/download_csv")
async def download_csv():
    csv_path = BASE_DIR / "evidence" / "violation_log.csv"
    detector.export_csv(csv_path)
    return FileResponse(csv_path, media_type="text/csv", filename="kitchenwala_violation_log.csv")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=False)
