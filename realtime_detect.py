"""
Aplikasi deteksi kerapian sandal/sepatu secara real-time via webcam atau video stream.
Menggunakan arsitektur Event-Driven Motion Settlement Watcher, threaded asynchronous inference,
temporal voting filter, dan penanganan state mesin lengkap bebas latency freeze.
"""
from __future__ import annotations

import argparse
from collections import deque
import os
from pathlib import Path
import queue
import threading
import time
from typing import Any

import cv2
import numpy as np
import pygame

from core import (
    CONFIDENCE_THRESHOLD,
    DEFAULT_AUDIO_PATH,
    DEFAULT_ESP32_URL,
    DEFAULT_MODEL_PATH,
    DetectorState,
    ENSEMBLE_ENABLED,
    ESP32PollingCapture,
    FLOOR_ROI_TOP_RATIO,
    MOTION_COOLDOWN_SECONDS,
    MOTION_SCORE_THRESHOLD,
    MOTION_SETTLE_SECONDS,
    PERIODIC_EVAL_SECONDS,
    PERIODIC_RECHECK_SECONDS,
    TEMPORAL_VOTING_MIN_HITS,
    TEMPORAL_VOTING_WINDOW,
    USE_LETTERBOX_PREPROCESSING,
    MotionSettlementWatcher,
    SerialCameraCapture,
    draw_camera_hud,
    get_esp32_status,
    is_serial_source,
    load_model,
    predict_ensemble,
    predict_single,
    set_esp32_led,
)

os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "hide"


class RealtimeShoeDetector:
    """Detektor kerapian sandal/sepatu real-time dengan threaded async inference."""

    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        audio_path: str | Path = DEFAULT_AUDIO_PATH,
        roi_top_ratio: float = FLOOR_ROI_TOP_RATIO,
        confidence_threshold: float = CONFIDENCE_THRESHOLD,
        enable_ensemble: bool = ENSEMBLE_ENABLED,
        temporal_window: int = TEMPORAL_VOTING_WINDOW,
        temporal_min_hits: int = TEMPORAL_VOTING_MIN_HITS,
        periodic_eval_sec: float = PERIODIC_EVAL_SECONDS,
        use_letterbox: bool = USE_LETTERBOX_PREPROCESSING,
    ) -> None:
        """Inisialisasi detektor real-time, model YOLO, audio mixer, dan antrean inferensi terpisah."""
        self.model_path = Path(model_path)
        self.audio_path = Path(audio_path)
        self.roi_top_ratio = float(roi_top_ratio)
        self.confidence_threshold = float(confidence_threshold)
        self.enable_ensemble = bool(enable_ensemble)
        self.temporal_window = int(temporal_window)
        self.temporal_min_hits = int(temporal_min_hits)
        self.periodic_eval_sec = float(periodic_eval_sec)
        self.use_letterbox = bool(use_letterbox)

        print(f"Memuat model YOLOv8 dari: {self.model_path}")
        self.model = load_model(self.model_path)

        # Inisialisasi Audio Mixer
        self.audio_enabled = False
        if self.audio_path.exists():
            try:
                if not pygame.mixer.get_init():
                    pygame.mixer.init()
                self.audio_enabled = True
                print(f"Modul Audio Aktif: {self.audio_path}")
            except Exception as e:
                print(f"Gagal inisialisasi audio: {e}")
        else:
            print(f"File audio tidak ditemukan di: {self.audio_path}")

        self.is_playing_audio = False
        self.muted = False
        self.show_roi = True
        self.esp32_url: str | None = None
        self.watcher = MotionSettlementWatcher(
            settle_sec=MOTION_SETTLE_SECONDS,
            motion_thresh=MOTION_SCORE_THRESHOLD,
            cooldown_sec=MOTION_COOLDOWN_SECONDS,
            roi_top_ratio=self.roi_top_ratio,
        )

        # Buffer temporal voting keputusan (antrean N evaluasi terakhir)
        self.voting_buffer: deque[str] = deque(maxlen=self.temporal_window)

        # Threaded Asynchronous Inference Queue
        # Memisahkan eksekusi model dari loop video agar feed kamera tidak mengalami freeze/stutter
        self.inference_queue: queue.Queue[tuple[np.ndarray, str]] = queue.Queue(maxsize=1)
        self.latest_result: dict[str, Any] | None = None
        self.result_lock = threading.Lock()
        self.is_evaluating = False

        self.worker_thread = threading.Thread(target=self._inference_worker, daemon=True)
        self.worker_thread.start()

    def play_warning_audio(self) -> None:
        """Memutar berkas audio peringatan secara non-blocking di latar belakang."""
        if self.muted or not self.audio_enabled or self.is_playing_audio:
            return

        def _play() -> None:
            self.is_playing_audio = True
            try:
                if not pygame.mixer.get_init():
                    pygame.mixer.init()
                pygame.mixer.music.load(str(self.audio_path))
                pygame.mixer.music.play()
                while pygame.mixer.music.get_busy():
                    time.sleep(0.1)
            except Exception as e:
                print(f"Error pemutaran audio: {e}")
            finally:
                self.is_playing_audio = False

        threading.Thread(target=_play, daemon=True).start()

    def _inference_worker(self) -> None:
        """Pekerja latar belakang (background thread) untuk menjalankan inferensi YOLO."""
        while True:
            try:
                frame_to_eval, trigger_source = self.inference_queue.get()
                self.is_evaluating = True

                t_start = time.time()
                if self.enable_ensemble:
                    pred = predict_ensemble(
                        self.model,
                        frame_to_eval,
                        roi_top_ratio=self.roi_top_ratio,
                        confidence_threshold=self.confidence_threshold,
                        use_letterbox=self.use_letterbox,
                    )
                else:
                    pred = predict_single(
                        self.model,
                        frame_to_eval,
                        confidence_threshold=self.confidence_threshold,
                        use_letterbox=self.use_letterbox,
                    )
                eval_latency_ms = (time.time() - t_start) * 1000.0

                label = pred["label"]
                conf = pred["confidence"]

                # Simpan ke riwayat voting temporal
                self.voting_buffer.append(label)
                berantakan_hits = self.voting_buffer.count("BERANTAKAN")

                pred["eval_latency_ms"] = eval_latency_ms
                pred["trigger_source"] = trigger_source
                pred["berantakan_hits"] = berantakan_hits

                with self.result_lock:
                    self.latest_result = pred

                print(
                    f"[{time.strftime('%H:%M:%S')}] Evaluasi ({trigger_source}): {label} ({conf*100:.1f}%) "
                    f"| Latensi: {eval_latency_ms:.1f}ms | Voting: {berantakan_hits}/{len(self.voting_buffer)} Hits"
                )

                # Evaluasi syarat pemutaran audio:
                # 1. Label bukan 'RAGU' (confidence >= threshold)
                # 2. Minimal K dari N evaluasi berurutan bernilai 'BERANTAKAN'
                if label == "BERANTAKAN" and berantakan_hits >= self.temporal_min_hits:
                    print(
                        f"[{time.strftime('%H:%M:%S')}] Peringatan Terverifikasi ({berantakan_hits}/"
                        f"{self.temporal_window}): Memutar audio!"
                    )
                    self.play_warning_audio()
                    if self.esp32_url:
                        set_esp32_led(self.esp32_url, True)
                elif self.esp32_url and label != "BERANTAKAN":
                    set_esp32_led(self.esp32_url, False)

                self.is_evaluating = False
                self.inference_queue.task_done()
            except Exception as e:
                print(f"Error pada thread inferensi: {e}")
                self.is_evaluating = False

    def request_evaluation(self, frame: np.ndarray, source_tag: str = "EVENT") -> bool:
        """Mengirim frame untuk dievaluasi oleh thread latar belakang tanpa blocking."""
        if self.inference_queue.full():
            return False
        try:
            self.inference_queue.put_nowait((frame.copy(), source_tag))
            return True
        except queue.Full:
            return False

    def run(self, source: str | int = 0, baudrate: int = 921600, esp32_http: bool = False) -> None:
        """Menjalankan loop penangkapan frame video stream dan evaluasi aktivitas."""
        if isinstance(source, str) and source.isdigit():
            source = int(source)

        use_esp32_http = esp32_http or (
            isinstance(source, str)
            and source.startswith(("http://", "https://"))
            and (get_esp32_status(source, timeout=1.0) is not None or source.rstrip("/").endswith("/capture"))
        )

        if use_esp32_http:
            clean_url = str(source).rstrip("/")
            if clean_url.endswith("/capture"):
                clean_url = clean_url[:-8]
            self.esp32_url = clean_url
            cap = ESP32PollingCapture(clean_url, interval_sec=0.25)
        elif is_serial_source(source):
            cap = SerialCameraCapture(str(source), baudrate=baudrate)
        else:
            cap = cv2.VideoCapture(source, cv2.CAP_DSHOW if isinstance(source, int) else cv2.CAP_ANY)
            if not cap.isOpened():
                cap = cv2.VideoCapture(source)

        if not cap.isOpened():
            print(f"Error: Tidak dapat membuka sumber video '{source}'")
            return

        print("\n=== SISTEM DETEKSI SANDAL / SEPATU REAL-TIME (FASE 2) ===")
        print(f"Mode: Threaded Async | Ensemble: {'AKTIF' if self.enable_ensemble else 'NONAKTIF'}")
        print(f"Threshold Keyakinan: {self.confidence_threshold*100:.0f}% | Temporal Voting: {self.temporal_min_hits}/{self.temporal_window}")
        print("Kontrol Jendela Kamera: [S] Snapshot Manual | [M] Mute/Unmute | [R] Toggle ROI | [Q] Keluar\n")

        window_name = "Smart Shoe Monitor - Lab TI (Real-Time)"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, 960, 540)

        prev_time = time.time()
        fps = 0.0
        last_eval_time = time.time()

        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                if is_serial_source(source) or use_esp32_http:
                    time.sleep(0.02)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                    continue
                print("Video stream berakhir atau kamera terputus.")
                break

            current_time = time.time()
            fps = 0.9 * fps + 0.1 * (1.0 / max(current_time - prev_time, 1e-5))
            prev_time = current_time

            if frame.shape[1] > 800:
                scale = 800.0 / frame.shape[1]
                frame = cv2.resize(frame, (800, int(frame.shape[0] * scale)), interpolation=cv2.INTER_LINEAR)

            # Inisialisasi variabel status dan banner di awal loop (menjamin bebas NameError)
            banner_color: tuple[int, int, int] = (180, 180, 40)
            status_text: str = "STANDBY | MEMANTAU AREA"
            sub_text: str = "Menunggu aktivitas..."
            progress_val: float | None = None

            # Ambil hasil evaluasi terakhir jika tersedia
            with self.result_lock:
                latest = self.latest_result

            latest_label = latest["label"] if latest else "STANDBY"
            latest_conf = latest["confidence"] if latest else 0.0
            hits_count = latest.get("berantakan_hits", 0) if latest else 0

            # Update Event Watcher (Fase 2: Catat gerakan saat cooldown & dukung semua state)
            state_str, triggered, m_score = self.watcher.update(frame)

            # Penanganan seluruh state secara lengkap melalui Enum
            if state_str == DetectorState.STANDBY.value:
                banner_color = (180, 180, 40)
                status_text = "STANDBY | MEMANTAU AREA"
                sub_text = f"Gerakan: {m_score*100:.1f}% | Menunggu orang meletakkan sandal"
                progress_val = min(1.0, m_score / max(self.watcher.motion_thresh * 2.0, 1e-4))

                # Evaluasi periodik saat STANDBY agar kondisi berantakan sejak awal tetap terdeteksi
                if current_time - last_eval_time >= self.periodic_eval_sec:
                    last_eval_time = current_time
                    self.request_evaluation(frame, source_tag="PERIODIC_STANDBY")

            elif state_str == DetectorState.PERSON_MOVING.value:
                banner_color = (0, 165, 255)
                status_text = "AKTIVITAS TERDETEKSI"
                sub_text = f"Gerakan: {m_score*100:.1f}% | Menunggu orang selesai..."
                progress_val = min(1.0, m_score / 0.15)

            elif state_str == DetectorState.SETTLING.value:
                banner_color = (0, 140, 255)
                elapsed_s = current_time - self.watcher.last_motion_time
                rem_s = max(0.0, self.watcher.settle_sec - elapsed_s)
                status_text = f"MENUNGGU STABIL ({rem_s:.1f}s)"
                sub_text = "Menunggu kondisi tenang sebelum evaluasi AI..."
                progress_val = min(1.0, elapsed_s / max(self.watcher.settle_sec, 1e-4))

            elif state_str == DetectorState.TRIGGER_SNAPSHOT.value or triggered:
                banner_color = (200, 60, 200)
                status_text = "SNAPSHOT | EVALUASI AI"
                sub_text = "Mengevaluasi kerapian di background thread..."
                progress_val = 1.0
                last_eval_time = current_time
                self.request_evaluation(frame, source_tag="MOTION_SETTLED")

            elif state_str == DetectorState.COOLDOWN.value:
                elapsed_cd = current_time - self.watcher.last_trigger_time
                rem_cd = int(max(0.0, self.watcher.cooldown_sec - elapsed_cd))
                banner_color = (120, 125, 135)
                status_text = f"COOLDOWN ({rem_cd}s)"
                sub_text = f"Terakhir: {latest_label} ({latest_conf*100:.1f}%) | Voting: {hits_count}/{self.temporal_window}"
                progress_val = max(0.0, 1.0 - (elapsed_cd / max(self.watcher.cooldown_sec, 1e-4)))

                # Re-check periodik saat cooldown jika sebelumnya terdeteksi berantakan
                if latest_label == "BERANTAKAN" and (current_time - last_eval_time >= PERIODIC_RECHECK_SECONDS):
                    last_eval_time = current_time
                    self.request_evaluation(frame, source_tag="PERIODIC_RECHECK")

            bottom_text = None
            bottom_color = (60, 65, 75)
            if latest:
                lbl = latest["label"]
                cnf = latest["confidence"] * 100
                bottom_color = (
                    (0, 0, 210)
                    if lbl == "BERANTAKAN"
                    else ((0, 175, 60) if lbl == "RAPI" else ((0, 145, 225) if lbl == "RAGU" else (200, 130, 20)))
                )
                bottom_text = f"AI: {lbl} ({cnf:.1f}%) | Voting: {hits_count}/{self.temporal_window}"
            else:
                bottom_text = "AI: MENUNGGU EVALUASI"

            annotated = draw_camera_hud(
                frame,
                status_title=status_text,
                status_sub=sub_text,
                accent_color=banner_color,
                fps=fps,
                progress=progress_val,
                roi_top_ratio=self.roi_top_ratio,
                show_roi=self.show_roi,
                muted=self.muted,
                bottom_left_text=bottom_text,
                bottom_left_color=bottom_color,
                bottom_right_hints="[S] Snap  [M] Mute  [R] ROI  [Q] Keluar",
            )

            cv2.imshow(window_name, annotated)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("s"):
                print("Snapshot manual dipicu...")
                last_eval_time = current_time
                self.request_evaluation(frame, source_tag="MANUAL_SNAPSHOT")
            elif key == ord("m"):
                self.muted = not self.muted
                print(f"Audio {'DIMATIKAN (MUTE)' if self.muted else 'DIAKTIFKAN'}.")
            elif key == ord("r"):
                self.show_roi = not self.show_roi
                print(f"Zona ROI {'DITAMPILKAN' if self.show_roi else 'DISEMBUNYIKAN'}.")

        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Deteksi Kerapian Sandal Real-Time Event-Driven (Fase 2)")
    parser.add_argument("--source", default=0, help="Sumber kamera: index webcam (0/1), URL ESP32 (http://192.168.4.1), atau URL stream")
    parser.add_argument("--esp32", action="store_true", help="Gunakan ESP32-CAM ShoeSense default (http://192.168.4.1)")
    parser.add_argument("--baud", type=int, default=921600, help="Baud rate jika menggunakan ESP32-CAM USB Serial")
    parser.add_argument("--model", default=str(DEFAULT_MODEL_PATH), help="Path bobot model YOLO")
    parser.add_argument("--audio", default=str(DEFAULT_AUDIO_PATH), help="Path file suara peringatan")
    parser.add_argument("--confidence-thresh", type=float, default=CONFIDENCE_THRESHOLD, help="Ambang batas keyakinan minimum (default 0.70)")
    parser.add_argument("--no-ensemble", action="store_true", help="Nonaktifkan ensemble, gunakan model tunggal")
    parser.add_argument("--temporal-k", type=int, default=TEMPORAL_VOTING_MIN_HITS, help="Minimal hits voting temporal")
    parser.add_argument("--temporal-n", type=int, default=TEMPORAL_VOTING_WINDOW, help="Ukuran jendela voting temporal")
    parser.add_argument("--periodic-eval", type=float, default=PERIODIC_EVAL_SECONDS, help="Interval evaluasi periodik saat standby (detik)")
    args = parser.parse_args()

    detector = RealtimeShoeDetector(
        model_path=args.model,
        audio_path=args.audio,
        confidence_threshold=args.confidence_thresh,
        enable_ensemble=not args.no_ensemble,
        temporal_window=args.temporal_n,
        temporal_min_hits=args.temporal_k,
        periodic_eval_sec=args.periodic_eval,
    )
    src_val = DEFAULT_ESP32_URL if (args.esp32 and args.source == 0) else args.source
    detector.run(source=src_val, baudrate=args.baud, esp32_http=args.esp32)
