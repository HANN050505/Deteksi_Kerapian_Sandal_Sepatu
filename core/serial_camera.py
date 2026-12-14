"""
Modul penangkap stream kamera dari ESP32-CAM melalui kabel USB Serial (COM port).
Mendukung framing biner [0xAA 0x55 0xAA 0x55][uint32 length][JPEG] maupun
pencarian marker JPEG mentah (0xFFD8 ... 0xFFD9) secara non-blocking di thread terpisah.
"""
from __future__ import annotations

import struct
import threading
import time

import cv2
import numpy as np

try:
    import serial
    import serial.tools.list_ports
    SERIAL_AVAILABLE = True
except ImportError:
    serial = None  # type: ignore[assignment]
    SERIAL_AVAILABLE = False

FRAME_MAGIC = b"\xAA\x55\xAA\x55"
JPEG_SOI = b"\xFF\xD8"
JPEG_EOI = b"\xFF\xD9"
MAX_JPEG_BYTES = 2 * 1024 * 1024  # Batas aman 2 MB per frame


def list_serial_ports() -> list[dict[str, str]]:
    """Mengembalikan daftar port serial (COM) yang sedang terhubung."""
    if not SERIAL_AVAILABLE:
        return []
    ports = []
    for p in serial.tools.list_ports.comports():
        ports.append({
            "device": p.device,
            "description": p.description or p.device,
        })
    return sorted(ports, key=lambda x: x["device"])


def is_serial_source(src: object) -> bool:
    """Memeriksa apakah sumber video berupa port serial (COMx / /dev/ttyUSBx)."""
    if not isinstance(src, str):
        return False
    s = src.strip().upper()
    return s.startswith("COM") or s.startswith("/DEV/TTY")


def extract_jpeg_from_buffer(buf: bytearray) -> bytes | None:
    """Mengekstrak satu frame JPEG utuh dari buffer serial (in-place consume).

    Mendukung format header [MAGIC 4B][LEN 4B LE][JPEG] dan fallback raw SOI..EOI.
    """
    # 1. Cek format header magic + length
    magic_idx = buf.find(FRAME_MAGIC)
    if magic_idx != -1:
        if magic_idx > 0:
            del buf[:magic_idx]
        if len(buf) < 8:
            return None
        frame_len = struct.unpack("<I", buf[4:8])[0]
        if frame_len == 0 or frame_len > MAX_JPEG_BYTES:
            # Header korup, geser 4 byte dan cari ulang
            del buf[:4]
            return None
        total_len = 8 + frame_len
        if len(buf) < total_len:
            return None
        jpg_bytes = bytes(buf[8:total_len])
        del buf[:total_len]
        return jpg_bytes

    # 2. Fallback: cari raw JPEG SOI..EOI (hanya jika tidak ada magic di buffer)
    soi = buf.find(JPEG_SOI)
    if soi == -1:
        # Sisakan max 7 byte terakhir agar magic/SOI yang terpotong tidak hilang
        if len(buf) > 7:
            del buf[:-7]
        return None
    if soi > 0:
        del buf[:soi]
    eoi = buf.find(JPEG_EOI, 2)
    if eoi == -1:
        if len(buf) > MAX_JPEG_BYTES:
            buf.clear()
        return None
    jpg_bytes = bytes(buf[: eoi + 2])
    del buf[: eoi + 2]
    return jpg_bytes


class SerialCameraCapture:
    """Pembaca frame kamera ESP32-CAM via USB Serial dengan antarmuka mirip cv2.VideoCapture."""

    def __init__(self, port: str, baudrate: int = 921600, timeout: float = 0.25) -> None:
        self.port = port.strip()
        self.baudrate = int(baudrate)
        self.ser = None
        self.running = False
        self.lock = threading.Lock()
        self.ret = False
        self.frame: np.ndarray | None = None
        self._buffer = bytearray()

        if not SERIAL_AVAILABLE:
            return

        try:
            self.ser = serial.Serial(self.port, self.baudrate, timeout=timeout)
            # Hindari reset berulang saat DTR/RTS di-toggle
            self.ser.dtr = False
            self.ser.rts = False
            self.ser.reset_input_buffer()
            self.running = True
            self.thread = threading.Thread(target=self._read_loop, daemon=True)
            self.thread.start()
        except Exception:
            if self.ser is not None and self.ser.is_open:
                self.ser.close()
            self.ser = None

    def isOpened(self) -> bool:
        return self.ser is not None and self.ser.is_open and self.running

    def _read_loop(self) -> None:
        while self.running and self.ser is not None and self.ser.is_open:
            try:
                waiting = self.ser.in_waiting
                chunk = self.ser.read(max(1, min(waiting, 16384)))
                if not chunk:
                    time.sleep(0.005)
                    continue
                self._buffer.extend(chunk)

                # Ambil semua frame lengkap yang tersedia, simpan frame paling baru
                latest_jpg: bytes | None = None
                while True:
                    jpg = extract_jpeg_from_buffer(self._buffer)
                    if jpg is None:
                        break
                    latest_jpg = jpg

                if latest_jpg is not None:
                    arr = np.frombuffer(latest_jpg, dtype=np.uint8)
                    decoded = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                    if decoded is not None:
                        with self.lock:
                            self.ret = True
                            self.frame = decoded
            except Exception:
                time.sleep(0.02)

    def read(self) -> tuple[bool, np.ndarray | None]:
        with self.lock:
            if self.frame is None:
                return False, None
            return self.ret, self.frame.copy()

    def release(self) -> None:
        self.running = False
        if self.ser is not None:
            try:
                if self.ser.is_open:
                    self.ser.close()
            except Exception:
                pass
            self.ser = None
