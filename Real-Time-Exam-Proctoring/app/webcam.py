"""Bridge between the browser webcam (streamlit-webrtc) and the proctoring WebSocket.

Frames arrive in the Streamlit server through WebRTC. A background thread sends the
most recent frame to the API a few times per second and keeps the latest analysis,
which the video callback draws on the preview and the exam page shows as status.
"""
from __future__ import annotations

import json
import threading
import time
from collections import deque

import av
import numpy as np
from streamlit_webrtc import VideoProcessorBase
from websockets.exceptions import ConnectionClosed
from websockets.sync.client import connect

from src.utils.drawing import draw_analysis, scale_analysis
from src.utils.image import encode_base64_jpeg, resize_max_side

FATAL_CLOSE_CODES = {4401: "Your sign-in expired. Sign in again.", 4403: "Monitoring is not allowed for this session.",
                     4409: "The exam is no longer in progress."}


class ProctorStream:
    def __init__(self, ws_url: str, fps: float = 2.0):
        self.ws_url = ws_url
        self.interval = 1.0 / max(fps, 0.2)
        self._frame: np.ndarray | None = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self.latest_analysis: dict | None = None
        self.status: dict = {"level": "CONNECTING", "messages": ["Connecting to the monitoring service…"]}
        self.events: deque[dict] = deque(maxlen=20)
        self.session_ended: str | None = None
        self.error: str | None = None
        self.last_result_at: float | None = None
        self._thread = threading.Thread(target=self._run, name="proctor-stream", daemon=True)
        self._thread.start()

    # Called from the WebRTC video thread.
    def submit(self, frame_bgr: np.ndarray) -> None:
        with self._lock:
            self._frame = frame_bgr

    def _take(self) -> np.ndarray | None:
        with self._lock:
            frame, self._frame = self._frame, None
        return frame

    @property
    def connected(self) -> bool:
        return self.last_result_at is not None and time.monotonic() - self.last_result_at < 10

    def stop(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        backoff = 1.0
        while not self._stop.is_set():
            try:
                with connect(self.ws_url, max_size=8 * 1024 * 1024, open_timeout=15, close_timeout=2) as ws:
                    hello = json.loads(ws.recv(timeout=120))  # first connection may wait for models to load
                    if hello.get("type") == "error":
                        self.error = hello.get("detail", "Monitoring could not start.")
                        return
                    self.error, backoff = None, 1.0
                    self.status = {"level": "OK", "messages": []}
                    self._loop(ws)
                    return
            except ConnectionClosed as exc:
                code = exc.rcvd.code if exc.rcvd else None
                if code in FATAL_CLOSE_CODES:
                    self.error = FATAL_CLOSE_CODES[code]
                    return
                self.status = {"level": "OFFLINE", "messages": ["Reconnecting to the monitoring service…"]}
            except Exception as exc:  # network errors: retry with backoff
                self.status = {"level": "OFFLINE", "messages": [f"Monitoring connection lost ({type(exc).__name__})."]}
            self._stop.wait(backoff)
            backoff = min(backoff * 2, 10.0)

    def _loop(self, ws) -> None:
        while not self._stop.is_set():
            started = time.monotonic()
            frame = self._take()
            if frame is None:
                self._stop.wait(0.1)
                continue
            payload = encode_base64_jpeg(resize_max_side(frame, 640), quality=70)
            ws.send(json.dumps({"type": "frame", "image": payload}))
            message = json.loads(ws.recv(timeout=60))
            kind = message.get("type")
            if kind == "analysis":
                self.latest_analysis = message["analysis"]
                self.status = message["status"]
                self.events.extend(message.get("events", []))
                self.last_result_at = time.monotonic()
            elif kind == "session_ended":
                self.session_ended = message.get("status", "SUBMITTED")
                return
            elif kind == "error":
                self.status = {"level": "WARNING", "messages": [message.get("detail", "Frame rejected.")]}
            self._stop.wait(max(0.0, self.interval - (time.monotonic() - started)))


class ProctorVideoProcessor(VideoProcessorBase):
    def __init__(self, stream: ProctorStream | None):
        self.stream = stream

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        image = frame.to_ndarray(format="bgr24")
        if self.stream is not None:
            self.stream.submit(image)
            analysis = self.stream.latest_analysis
            if analysis and self.stream.connected:
                image = draw_analysis(image, scale_analysis(analysis, image.shape[1]))
        return av.VideoFrame.from_ndarray(image, format="bgr24")


RTC_CONFIGURATION = {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
MEDIA_CONSTRAINTS = {"video": {"width": {"ideal": 640}, "height": {"ideal": 480}, "frameRate": {"ideal": 15}},
                     "audio": False}
