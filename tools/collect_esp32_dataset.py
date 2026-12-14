"""
Script pengumpul sampel foto dari ESP32-CAM (OV3660 640x480) via GET /capture
untuk memperkaya dataset atau fine-tuning model terhadap karakteristik kamera ESP32.

Contoh pemakaian:
    python tools/collect_esp32_dataset.py --kelas BERANTAKAN --jumlah 25
    python tools/collect_esp32_dataset.py --kelas RAPI --jumlah 25 --url http://192.168.4.1
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from core.esp32_client import DEFAULT_ESP32_URL, capture_esp32_image, get_esp32_status


def collect_samples(base_url: str, kelas: str, jumlah: int, out_dir: Path, delay_sec: float) -> None:
    kelas_upper = kelas.strip().upper()
    if kelas_upper not in ("BERANTAKAN", "RAPI", "KOSONG"):
        raise ValueError("Kelas harus salah satu dari: BERANTAKAN, RAPI, KOSONG")

    status = get_esp32_status(base_url, timeout=3.0)
    if status is None:
        print(f"[PERINGATAN] /status di {base_url} tidak merespons, mencoba langsung /capture...")
    else:
        print(f"[INFO] Terhubung ke ESP32-CAM: {status}")

    target_dir = out_dir / kelas_upper
    target_dir.mkdir(parents=True, exist_ok=True)
    ts_prefix = time.strftime("%Y%m%d_%H%M%S")

    saved = 0
    for idx in range(1, jumlah + 1):
        try:
            pil_img, _ = capture_esp32_image(base_url, timeout=5.0)
            fname = target_dir / f"esp32_{kelas_upper.lower()}_{ts_prefix}_{idx:03d}.jpg"
            pil_img.save(fname, format="JPEG", quality=92)
            saved += 1
            print(f"[{saved}/{jumlah}] Tersimpan: {fname}")
        except Exception as exc:
            print(f"[{idx}/{jumlah}] Gagal capture: {exc}")
        if idx < jumlah:
            time.sleep(delay_sec)

    print(f"\nSelesai: {saved}/{jumlah} foto tersimpan di {target_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Kolektor Sampel Foto ESP32-CAM OV3660")
    parser.add_argument("--url", default=DEFAULT_ESP32_URL, help="URL ESP32-CAM (default http://192.168.4.1)")
    parser.add_argument("--kelas", required=True, choices=["BERANTAKAN", "RAPI", "KOSONG"], help="Label kelas target")
    parser.add_argument("--jumlah", type=int, default=25, help="Jumlah foto yang diambil (default 25)")
    parser.add_argument("--out-dir", default=str(BASE_DIR / "dataset" / "train"), help="Folder output dataset")
    parser.add_argument("--delay", type=float, default=0.8, help="Jeda antar capture dalam detik")
    args = parser.parse_args()

    collect_samples(args.url, args.kelas, args.jumlah, Path(args.out_dir), args.delay)
