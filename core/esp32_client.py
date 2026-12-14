"""
Klien HTTP & UDP untuk ESP32-CAM dengan firmware universal 'ShoeSense-CAM'.
Menyediakan discovery otomatis (UDP port 4210 + cek 192.168.4.1 & shoesense-cam.local),
pengambilan foto JPEG via GET /capture, pengecekan /status, kontrol LED /led?state=on|off,
serta wrapper ESP32PollingCapture untuk mode kamera real-time.
"""
from __future__ import annotations

import io
import json
import socket
import threading
import time
import urllib.error
import urllib.request
from typing import Any

import cv2
import numpy as np
from PIL import Image

DEFAULT_ESP32_URL = "http://192.168.4.1"
DISCOVERY_UDP_PORT = 4210
DISCOVERY_MESSAGE = b"SHOESENSE_DISCOVER"


def normalize_esp32_url(url: str) -> str:
    """Menormalisasi URL dasar ESP32-CAM (memastikan skema http:// dan tanpa trailing slash)."""
    clean = (url or "").strip().rstrip("/")
    if not clean:
        return DEFAULT_ESP32_URL
    if not clean.startswith(("http://", "https://")):
        clean = f"http://{clean}"
    return clean


def get_esp32_status(base_url: str, timeout: float = 2.0) -> dict[str, Any] | None:
    """Memanggil GET {base_url}/status untuk membaca status & info kamera ESP32."""
    url = f"{normalize_esp32_url(base_url)}/status"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            data = json.loads(raw)
            if isinstance(data, dict):
                return data
    except Exception:
        return None
    return None


def discover_esp32(timeout: float = 1.5) -> dict[str, Any] | None:
    """Mencari ESP32-CAM ShoeSense secara otomatis via UDP broadcast 4210, 192.168.4.1, dan mDNS."""
    # 1. Coba UDP Broadcast ke port 4210
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        sock.settimeout(timeout)
        sock.sendto(DISCOVERY_MESSAGE, ("255.255.255.255", DISCOVERY_UDP_PORT))
        data, addr = sock.recvfrom(1024)
        sock.close()
        info = json.loads(data.decode("utf-8", errors="replace"))
        ip = info.get("ip") or addr[0]
        return {"url": f"http://{ip}", "status": info, "method": "UDP-4210"}
    except Exception:
        pass

    # 2. Cek URL default AP (192.168.4.1) & mDNS (shoesense-cam.local)
    for candidate in (DEFAULT_ESP32_URL, "http://shoesense-cam.local"):
        status = get_esp32_status(candidate, timeout=timeout)
        if status is not None:
            return {"url": candidate, "status": status, "method": "HTTP-Probe"}

    return None


def capture_esp32_image(base_url: str, timeout: float = 5.0) -> tuple[Image.Image, np.ndarray]:
    """Mengambil JPEG terbaru dari GET {base_url}/capture lewat backend Python.

    Mengembalikan tuple (PIL.Image RGB, numpy.ndarray BGR).
    """
    url = f"{normalize_esp32_url(base_url)}/capture"
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        raw_bytes = resp.read()

    pil_img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    bgr_img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr_img is None:
        bgr_img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    return pil_img, bgr_img


def set_esp32_led(base_url: str, state_on: bool, timeout: float = 2.0) -> bool:
    """Mengirim perintah GET {base_url}/led?state=on|off ke ESP32-CAM."""
    state_str = "on" if state_on else "off"
    url = f"{normalize_esp32_url(base_url)}/led?state={state_str}"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            resp.read()
        return True
    except Exception:
        return False


class ESP32PollingCapture:
    """Wrapper kamera yang melakukan polling GET /capture di background thread."""

    def __init__(self, base_url: str = DEFAULT_ESP32_URL, interval_sec: float = 0.25) -> None:
        self.base_url = normalize_esp32_url(base_url)
        self.interval_sec = float(interval_sec)
        self.lock = threading.Lock()
        self.ret = False
        self.frame: np.ndarray | None = None
        self.running = False
        self.opened = False

        # Verifikasi koneksi awal via /status atau /capture
        if get_esp32_status(self.base_url, timeout=2.0) is not None:
            self.opened = True
        else:
            try:
                _, bgr = capture_esp32_image(self.base_url, timeout=3.0)
                self.ret = True
                self.frame = bgr
                self.opened = True
            except Exception:
                self.opened = False

        if self.opened:
            self.running = True
            self.thread = threading.Thread(target=self._poll_loop, daemon=True)
            self.thread.start()

    def isOpened(self) -> bool:
        return self.opened and self.running

    def _poll_loop(self) -> None:
        while self.running:
            t0 = time.time()
            try:
                _, bgr = capture_esp32_image(self.base_url, timeout=3.0)
                with self.lock:
                    self.ret = True
                    self.frame = bgr
            except Exception:
                time.sleep(0.2)
            elapsed = time.time() - t0
            if elapsed < self.interval_sec:
                time.sleep(self.interval_sec - elapsed)

    def read(self) -> tuple[bool, np.ndarray | None]:
        with self.lock:
            if self.frame is None:
                return False, None
            return self.ret, self.frame.copy()

    def release(self) -> None:
        self.running = False
        self.opened = False
