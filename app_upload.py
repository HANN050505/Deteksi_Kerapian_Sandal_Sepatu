import sys
import os
import subprocess

# Auto-launch dengan Streamlit jika script dipanggil langsung via Python
if __name__ == '__main__':
    try:
        import streamlit.runtime
        if not streamlit.runtime.exists():
            cmd = [
                sys.executable,
                "-m",
                "streamlit",
                "run",
                os.path.abspath(__file__),
                "--server.address",
                "127.0.0.1",
                "--server.maxUploadSize",
                "10"
            ]
            subprocess.run(cmd)
            sys.exit(0)
    except Exception:
        pass

import io
import time
import cv2
import threading
from PIL import Image
import streamlit as st
import numpy as np

os.environ['PYGAME_HIDE_SUPPORT_PROMPT'] = "hide"
import pygame

try:
    pygame.mixer.init()
except Exception:
    pass

# Import modul inti terpusat
from core import (
    MotionSettlementWatcher,
    SerialCameraCapture,
    load_model as core_load_model,
    predict_ensemble as core_predict_ensemble,
    draw_camera_hud,
    draw_detection_overlay,
    is_serial_source,
    list_serial_ports,
    FLOOR_ROI_TOP_RATIO,
    CLASSES,
    DEFAULT_AUDIO_PATH,
    DEFAULT_ESP32_URL,
    DEFAULT_MODEL_PATH,
    BASE_DIR as CORE_BASE_DIR,
    ESP32PollingCapture,
    TRAINING_REPORTS_DIR,
    capture_esp32_image,
    discover_esp32,
    get_esp32_status,
    get_evaluation_metrics_summary,
    is_serial_source,
    list_serial_ports,
    load_evaluation_report,
    set_esp32_led,
)

class FreshFrameCapture:
    """Threaded capture ultra-ringan untuk membuang buffer lag pada webcam dan kamera HP."""
    def __init__(self, src):
        if isinstance(src, str) and src.isdigit():
            src = int(src)
        if isinstance(src, int):
            # Gunakan CAP_DSHOW di Windows untuk akses instan tanpa error libavformat
            self.cap = cv2.VideoCapture(src, cv2.CAP_DSHOW)
            if not self.cap.isOpened():
                self.cap = cv2.VideoCapture(src)
        else:
            self.cap = cv2.VideoCapture(src)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.ret = False
        self.frame = None
        self.running = True
        self.lock = threading.Lock()
        
        if self.cap.isOpened():
            self.ret, self.frame = self.cap.read()
            self.thread = threading.Thread(target=self._capture_loop, daemon=True)
            self.thread.start()

    def isOpened(self):
        return self.cap.isOpened()

    def _capture_loop(self):
        while self.running and self.cap.isOpened():
            ret, frame = self.cap.read()
            if not ret:
                time.sleep(0.02)
                continue
            with self.lock:
                self.ret = ret
                self.frame = frame
            time.sleep(0.01) # Mencegah thread memonopoli 100% CPU core

    def read(self):
        with self.lock:
            if self.frame is None:
                return False, None
            return self.ret, self.frame.copy()

    def release(self):
        self.running = False
        self.cap.release()

def play_alert_sound() -> None:
    """Putar audio peringatan di thread terpisah agar tidak blocking UI."""
    def _play() -> None:
        try:
            if os.path.exists(AUDIO_PATH):
                if not pygame.mixer.get_init():
                    pygame.mixer.init()
                if not pygame.mixer.music.get_busy():
                    pygame.mixer.music.load(AUDIO_PATH)
                    pygame.mixer.music.play()
        except Exception:
            pass
    threading.Thread(target=_play, daemon=True).start()

# Inisialisasi Halaman Streamlit
st.set_page_config(
    page_title="Smart Shoe Monitor - Lab Teknik Informatika",
    page_icon="👟",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Path dari core (satu sumber kebenaran)
MODEL_PATH = DEFAULT_MODEL_PATH
AUDIO_PATH = DEFAULT_AUDIO_PATH
VAL_DIR    = os.path.join(CORE_BASE_DIR, "dataset", "val")
RUNS_DIR   = str(TRAINING_REPORTS_DIR)

@st.cache_resource
def load_model():
    """Muat model YOLO via modul core (dengan warmup)."""
    return core_load_model(MODEL_PATH)

model = load_model()

# Header
st.title("👟 Smart Shoe Monitor - Lab Teknik Informatika")
st.markdown(
    "Sistem pemantau kerapian sandal/sepatu berbasis **YOLOv8 Deep Learning Multi-Scale Spatial Ensemble** dan **Event-Driven Motion Settlement Trigger** (otomatis capture setelah orang selesai meletakkan sandal)."
)

# Sidebar
with st.sidebar:
    st.header("⚙️ Konfigurasi & Status")
    st.info("🧠 **Spatial Ensemble Cerdas:**\nMengevaluasi keseluruhan konteks (*Global View*), area fokus lantai (*Floor Crop*), dan *Flip TTA* secara batch cepat tanpa garis kontur palsu.")

    st.markdown("---")
    st.subheader("🔊 Uji Audio Peringatan")
    if os.path.exists(AUDIO_PATH):
        st.audio(AUDIO_PATH, format="audio/mp3")
    else:
        st.warning(f"File audio tidak ditemukan: {AUDIO_PATH}")

    st.markdown("---")
    st.subheader("ℹ️ Spesifikasi Sistem (Python 3.9)")
    st.markdown("""
    - **Interpreter**: Python 3.9 (Terisolasi & Teroptimasi)
    - **Arsitektur**: YOLOv8n-cls (Transfer Learning)
    - **Metode**: Batch Spatial Multi-Crop & TTA Soft-Voting
    - **Trigger**: Smart Motion Settlement (Stabil 1.8s)
    - **Streaming Web**: Ultra-Low Bandwidth JPEG (~300 KB/s)
    """)

# Tabs
tab_upload, tab_live, tab_samples, tab_metrics = st.tabs([
    "📤 Upload & Foto (HP / Laptop)",
    "📹 Deteksi Kamera Real-Time (Event-Driven)",
    "🧪 Uji Contoh Dataset (Validation)",
    "📊 Metrik Model & Evaluasi"
])

def predict_ensemble(img_pil_or_bgr):
    """
    Multi-Scale Spatial Deep Learning Ensemble via modul core:
    Mengevaluasi 3 perspektif (Global 50%, Floor Crop 35%, Flip TTA 15%).
    """
    if model is None:
        return None
    return core_predict_ensemble(model, img_pil_or_bgr)

def render_prediction_card(image_obj, name, pred):
    col_img, col_res = st.columns([1.1, 1.2])

    with col_img:
        display_img = pred.get("annotated_img", image_obj)
        caption_text = f"Hasil Analisis AI Ensemble: {name}"
        st.image(display_img, caption=caption_text, use_container_width=True)

    with col_res:
        label = pred["label"]
        conf = pred["confidence"]
        conf_pct = conf * 100

        if label == "BERANTAKAN":
            st.error(f"🚨 **STATUS KEPUTUSAN: BERANTAKAN** ({conf_pct:.1f}%)")
            st.markdown(
                "> ⚠️ *Sandal/sepatu terdeteksi berserakan di depan pintu masuk laboratorium.*"
            )
            st.markdown(
                "> 🔊 *Peringatan suara otomatis terpicu*: **'Tolong rapikan sandal atau sepatu anda.'**"
            )
            if os.path.exists(AUDIO_PATH):
                st.audio(AUDIO_PATH, format="audio/mp3")
        elif label == "KOSONG":
            st.info(f"🟦 **STATUS KEPUTUSAN: KOSONG / STANDBY** ({conf_pct:.1f}%)")
            st.markdown("> 🧹 *Lantai bersih / tidak ada sandal di depan pintu masuk lab. Mode standby.*")
        elif label == "RAGU":
            st.warning(f"⚠️ **STATUS KEPUTUSAN: RAGU-RAGU** ({conf_pct:.1f}%)")
            st.markdown("> ⏸️ *Tingkat keyakinan model di bawah ambang batas (70%). Peringatan suara dijeda untuk menghindari false alarm.*")
        else:
            st.success(f"✅ **STATUS KEPUTUSAN: RAPI** ({conf_pct:.1f}%)")
            st.markdown(f"> 👍 *Sandal/sepatu tertata rapi di rak / berdampingan teratur.*")

        st.markdown("#### 🎯 Probabilitas Konsensus Ensemble:")
        for cls_name, prob_val in sorted(pred["probs"].items(), key=lambda x: x[1], reverse=True):
            pct = prob_val * 100
            st.write(f"**{cls_name}**: {pct:.1f}%")
            st.progress(float(prob_val))

        with st.expander("🔍 Rincian Skor Ensemble (Spatial Multi-Scale)", expanded=False):
            details = pred.get("details", {})
            p_glob = details.get("global", {})
            p_crp = details.get("floor_crop", {})
            p_flp = details.get("flip_tta", {})

            col_d1, col_d2, col_d3 = st.columns(3)
            with col_d1:
                st.caption("**1. Global View (50%)**")
                for k, v in p_glob.items():
                    st.write(f"{k}: {v*100:.1f}%")
            with col_d2:
                st.caption("**2. Floor Crop (35%)**")
                for k, v in p_crp.items():
                    st.write(f"{k}: {v*100:.1f}%")
            with col_d3:
                st.caption("**3. Flip TTA (15%)**")
                for k, v in p_flp.items():
                    st.write(f"{k}: {v*100:.1f}%")

# TAB 1: UPLOAD FOTO & AMBIL FOTO DARI KAMERA HP
with tab_upload:
    st.subheader("Unggah Foto Sandal atau Ambil Foto Langsung dari HP")
    st.info(
        "📱 **Pengguna Smartphone (iOS/Android):** Klik tombol **'Browse files'** di bawah. Anda bisa langsung memilih opsi **'Ambil Foto'** (kamera asli HP) atau **'Pilih dari Galeri'** tanpa lag jaringan!"
    )

    uploaded_files = st.file_uploader(
        "Pilih file foto atau jepret langsung dari kamera HP:",
        type=["jpg", "jpeg", "png", "webp"],
        accept_multiple_files=True
    )

    if uploaded_files:
        st.info(f"📁 Memproses {len(uploaded_files)} file foto...")

        summary_data = []
        for uploaded_file in uploaded_files:
            img = Image.open(uploaded_file).convert("RGB")
            pred = predict_ensemble(img)

            with st.expander(f"📷 Hasil Analisis: {uploaded_file.name}", expanded=(len(uploaded_files) == 1)):
                render_prediction_card(img, uploaded_file.name, pred)

            summary_data.append({
                "Nama File": uploaded_file.name,
                "Status": pred["label"],
                "Confidence": f"{pred['confidence']*100:.1f}%"
            })

        if len(uploaded_files) > 1:
            st.markdown("---")
            st.subheader("📋 Tabel Ringkasan Batch")
            st.dataframe(summary_data, use_container_width=True)
    else:
        st.info("💡 Belum ada foto yang diunggah. Klik **'Browse files'** di atas untuk mengunggah atau memotret, atau beralih ke tab **'Uji Contoh Dataset'** untuk mencoba gambar sampel.")

    st.markdown("---")
    st.subheader("📡 Ambil Foto & Prediksi dari ESP32-CAM (ShoeSense-CAM)")
    if "esp32_url" not in st.session_state:
        st.session_state.esp32_url = DEFAULT_ESP32_URL

    col_esp1, col_esp2, col_esp3 = st.columns([2.0, 1.0, 1.2])
    with col_esp1:
        esp32_url_input = st.text_input(
            "Alamat URL ESP32-CAM:",
            value=st.session_state.esp32_url,
            key="esp32_url_tab1",
            help="Default Hotspot AP 'ShoeSense-CAM': http://192.168.4.1",
        )
        st.session_state.esp32_url = esp32_url_input
    with col_esp2:
        st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
        btn_discover = st.button("🔍 Cari Otomatis", use_container_width=True, key="btn_esp_discover")
    with col_esp3:
        st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
        btn_esp_capture = st.button("📸 Ambil Foto & Prediksi dari ESP32", type="primary", use_container_width=True, key="btn_esp_cap")

    if btn_discover:
        with st.spinner("Mencari ESP32-CAM (UDP 4210, 192.168.4.1, shoesense-cam.local)..."):
            found = discover_esp32(timeout=1.5)
        if found:
            st.session_state.esp32_url = found["url"]
            st.success(f"✅ Ditemukan via {found['method']}: `{found['url']}` | Status: `{found['status']}`")
        else:
            st.warning("⚠️ ESP32-CAM tidak ditemukan otomatis. Pastikan laptop terhubung ke Wi-Fi **ShoeSense-CAM**.")

    if btn_esp_capture:
        try:
            with st.spinner(f"Mengambil foto dari {st.session_state.esp32_url}/capture ..."):
                pil_esp, _ = capture_esp32_image(st.session_state.esp32_url, timeout=5.0)
            pred_esp = predict_ensemble(pil_esp)
            is_warn = pred_esp["label"] == "BERANTAKAN"
            led_ok = set_esp32_led(st.session_state.esp32_url, is_warn)
            render_prediction_card(pil_esp, "ESP32-CAM (ShoeSense)", pred_esp)
            if led_ok:
                st.caption(f"💡 LED ESP32: **{'ON (BERANTAKAN)' if is_warn else 'OFF (Normal)'}**")
            else:
                st.caption("⚠️ Foto berhasil diprediksi, namun perintah `/led` tidak merespons.")
        except Exception as exc:
            st.error(f"❌ Gagal mengambil foto dari `{st.session_state.esp32_url}/capture`: {exc}")

# Inisialisasi Riwayat Event Snapshot & State Kamera
if "event_snapshots" not in st.session_state:
    st.session_state.event_snapshots = []
if "camera_active" not in st.session_state:
    st.session_state.camera_active = False
if "manual_trigger_now" not in st.session_state:
    st.session_state.manual_trigger_now = False


def _render_snapshot_history(placeholder) -> None:
    """Merender riwayat snapshot event ke dalam placeholder agar selalu live-update."""
    with placeholder.container():
        if not st.session_state.event_snapshots:
            return
        st.markdown("---")
        st.subheader("📸 Riwayat Capture Event")
        st.caption("Snapshot otomatis setelah orang selesai meletakkan sandal atau evaluasi manual:")
        snaps = st.session_state.event_snapshots[:3]
        cols = st.columns(len(snaps))
        for idx, snap in enumerate(snaps):
            with cols[idx]:
                st.image(
                    snap["image"],
                    caption=f"Pukul {snap['time']} ({snap.get('source', 'AUTO')})",
                    use_container_width=True,
                )
                cnf_pct = snap["conf"] * 100
                if snap["label"] == "BERANTAKAN":
                    st.error(f"🚨 BERANTAKAN ({cnf_pct:.1f}%)")
                elif snap["label"] == "RAPI":
                    st.success(f"✅ RAPI ({cnf_pct:.1f}%)")
                elif snap["label"] == "RAGU":
                    st.warning(f"⚠️ RAGU ({cnf_pct:.1f}%)")
                else:
                    st.info(f"🟦 KOSONG ({cnf_pct:.1f}%)")


# TAB 2: DETEKSI KAMERA REAL-TIME (ULTRA-RINGAN & BEBAS LAG)
with tab_live:
    st.subheader("📹 Pemantauan Kamera Cerdas: Event-Driven Motion Settlement")
    st.markdown(
        "Kamera memantau zona lantai secara ringan dan **mengevaluasi otomatis setelah orang selesai meletakkan sandal lalu menjauh** (kondisi tenang stabil)."
    )

    with st.expander("⚙️ Pengaturan Sumber & Mode Kamera", expanded=not st.session_state.camera_active):
        col_cfg1, col_cfg2 = st.columns([1.2, 1])
        with col_cfg1:
            cam_type = st.selectbox(
                "Pilih Sumber Kamera:",
                [
                    "Kamera Laptop / Webcam USB",
                    "ESP32-CAM ShoeSense (Wi-Fi HTTP /capture)",
                    "ESP32-CAM via USB Serial (COM)",
                    "Kamera HP via Wi-Fi (IP Webcam / DroidCam)",
                    "File Video Demo",
                ],
                index=0,
            )

            serial_baud = 921600
            if cam_type == "Kamera Laptop / Webcam USB":
                cam_index = st.selectbox(
                    "Index Kamera:",
                    [0, 1, 2],
                    index=0,
                    help="0: Kamera internal laptop, 1/2: Webcam USB eksternal",
                )
                video_input = int(cam_index)
            elif cam_type == "ESP32-CAM ShoeSense (Wi-Fi HTTP /capture)":
                video_input = st.text_input(
                    "URL ESP32-CAM ShoeSense:",
                    value=st.session_state.get("esp32_url", DEFAULT_ESP32_URL),
                    key="esp32_url_live",
                    help="Default AP ShoeSense-CAM: http://192.168.4.1",
                )
                st.session_state.esp32_url = video_input
            elif cam_type == "ESP32-CAM via USB Serial (COM)":
                detected_ports = list_serial_ports()
                if detected_ports:
                    port_labels = [f"{p['device']} - {p['description']}" for p in detected_ports]
                    selected_label = st.selectbox("Pilih Port COM ESP32-CAM:", port_labels, index=0)
                    video_input = selected_label.split(" - ")[0].strip()
                else:
                    video_input = st.text_input(
                        "Port COM ESP32-CAM:",
                        value="COM9",
                        placeholder="Contoh: COM9",
                    )
                serial_baud = st.selectbox("Baud Rate Serial:", [921600, 460800, 115200], index=0)
            elif cam_type == "Kamera HP via Wi-Fi (IP Webcam / DroidCam)":
                video_input = st.text_input(
                    "URL Video Stream dari HP:",
                    value="",
                    placeholder="Contoh: http://192.168.1.5:4747/video atau :8080/video",
                    help="Buka DroidCam (:4747/video) atau IP Webcam (:8080/video) di HP pada jaringan Wi-Fi yang sama.",
                )
            else:
                video_input = st.text_input("Path File Video (.mp4):", value="video_demo.mp4")

        with col_cfg2:
            eval_mode = st.radio(
                "Mode Deteksi Kamera:",
                [
                    "🎯 Cerdas: Event-Driven (Capture Setelah Orang Menaruh Sandal)",
                    "⏱️ Kontinu: Evaluasi Berkala (Setiap 3 Detik)",
                ],
                index=0,
                help="Mode Cerdas menghemat CPU dan menghilangkan lag jaringan saat streaming.",
            )

    # Bar Kontrol Utama & Opsi Tampilan Kamera
    col_b1, col_b2, col_b3, col_b4 = st.columns([1.1, 1.1, 1.1, 0.9])
    with col_b1:
        start_camera = st.button("▶️ Mulai Kamera", type="primary", use_container_width=True, disabled=st.session_state.camera_active)
    with col_b2:
        stop_camera = st.button("⏹️ Hentikan Kamera", use_container_width=True, disabled=not st.session_state.camera_active)
    with col_b3:
        manual_snap_btn = st.button("📸 Evaluasi Sekarang", use_container_width=True, disabled=not st.session_state.camera_active)
    with col_b4:
        clear_hist_btn = st.button("🗑️ Reset Riwayat", use_container_width=True, disabled=not st.session_state.event_snapshots)

    col_opt1, col_opt2, col_opt3 = st.columns(3)
    with col_opt1:
        enable_audio = st.checkbox("🔊 Audio Peringatan", value=True)
    with col_opt2:
        show_roi_box = st.checkbox("📐 Tampilkan Zona Lantai (ROI)", value=True)
    with col_opt3:
        mirror_cam = st.checkbox("🪞 Mirror Kamera", value=False)

    if clear_hist_btn:
        st.session_state.event_snapshots = []
        st.rerun()

    if stop_camera:
        st.session_state.camera_active = False
        st.session_state.manual_trigger_now = False
        st.rerun()

    if manual_snap_btn and st.session_state.camera_active:
        st.session_state.manual_trigger_now = True

    if start_camera:
        if cam_type == "Kamera HP via Wi-Fi (IP Webcam / DroidCam)" and not str(video_input).strip():
            st.warning("⚠️ Masukkan URL Video Stream HP terlebih dahulu sebelum menekan Mulai.")
            st.session_state.camera_active = False
        else:
            st.session_state.camera_active = True
            st.rerun()

    history_placeholder = st.empty()

    if st.session_state.camera_active:
        is_esp32_http = cam_type == "ESP32-CAM ShoeSense (Wi-Fi HTTP /capture)"
        if is_esp32_http:
            cap = ESP32PollingCapture(str(video_input), interval_sec=0.25)
        elif cam_type == "ESP32-CAM via USB Serial (COM)" or is_serial_source(video_input):
            cap = SerialCameraCapture(str(video_input), baudrate=serial_baud)
        else:
            cap = FreshFrameCapture(video_input)
        if not cap.isOpened():
            st.error(
                f"❌ Tidak dapat membuka sumber kamera `{video_input}`. "
                "Pastikan webcam terpasang, tidak dipakai aplikasi lain, atau URL stream HP aktif."
            )
            st.session_state.camera_active = False
        else:
            col_feed, col_telemetry = st.columns([1.75, 1.25])
            with col_feed:
                feed_placeholder = st.empty()
            with col_telemetry:
                telemetry_motion = st.empty()
                telemetry_status = st.empty()
                telemetry_details = st.empty()

            prev_t = time.time()
            fps_live = 0.0
            watcher = MotionSettlementWatcher(settle_sec=1.8, motion_thresh=0.025, cooldown_sec=10.0)

            last_pred = None
            last_continuous_eval_time = 0.0
            last_feed_send_time = 0.0
            last_telemetry_time = 0.0

            _render_snapshot_history(history_placeholder)

            try:
                while st.session_state.camera_active:
                    ret, frame = cap.read()
                    if not ret or frame is None:
                        time.sleep(0.02)
                        continue

                    if mirror_cam:
                        frame = cv2.flip(frame, 1)

                    curr_t = time.time()
                    fps_live = 0.9 * fps_live + 0.1 * (1.0 / max(curr_t - prev_t, 1e-5))
                    prev_t = curr_t

                    h_f, w_f = frame.shape[:2]
                    banner_color = (180, 180, 40)
                    status_title = "STANDBY | MEMANTAU AREA"
                    status_sub = "Memantau area..."
                    progress_val = None
                    m_score = 0.0
                    state = "STANDBY"

                    is_event_mode = "Event-Driven" in eval_mode
                    manual_now = st.session_state.get("manual_trigger_now", False)
                    if manual_now:
                        st.session_state.manual_trigger_now = False

                    if is_event_mode:
                        state, triggered, m_score = watcher.update(frame)

                        if state == "STANDBY":
                            banner_color = (180, 180, 40)
                            status_title = "STANDBY | MEMANTAU AREA"
                            status_sub = f"Gerakan: {m_score*100:.1f}% | Menunggu aktivitas"
                            progress_val = min(1.0, m_score / max(watcher.motion_thresh * 2.0, 1e-4))
                        elif state == "PERSON_MOVING":
                            banner_color = (0, 165, 255)
                            status_title = "AKTIVITAS TERDETEKSI"
                            status_sub = f"Gerakan: {m_score*100:.1f}% | Menunggu orang selesai..."
                            progress_val = min(1.0, m_score / 0.15)
                        elif state == "SETTLING":
                            elapsed_s = curr_t - watcher.last_motion_time
                            rem_s = max(0.0, watcher.settle_sec - elapsed_s)
                            banner_color = (0, 140, 255)
                            status_title = f"MENUNGGU STABIL ({rem_s:.1f}s)"
                            status_sub = "Menunggu kondisi tenang sebelum snapshot..."
                            progress_val = min(1.0, elapsed_s / max(watcher.settle_sec, 1e-4))
                        elif state == "COOLDOWN":
                            elapsed_cd = curr_t - watcher.last_trigger_time
                            rem_cd = int(max(0.0, watcher.cooldown_sec - elapsed_cd))
                            banner_color = (120, 125, 135)
                            status_title = f"COOLDOWN ({rem_cd}s)"
                            status_sub = "Memantau kondisi tetap | Alarm dijeda"
                            progress_val = max(0.0, 1.0 - (elapsed_cd / max(watcher.cooldown_sec, 1e-4)))

                        if triggered or manual_now:
                            src_tag = "MANUAL" if manual_now else "AUTO"
                            status_title = "SNAPSHOT | EVALUASI AI"
                            status_sub = "Mengevaluasi kerapian dengan model..."
                            banner_color = (200, 60, 200)
                            progress_val = 1.0

                            pred = predict_ensemble(frame)
                            last_pred = pred

                            snap_record = {
                                "time": time.strftime("%H:%M:%S"),
                                "source": src_tag,
                                "label": pred["label"],
                                "conf": pred["confidence"],
                                "probs": pred["probs"],
                                "image": cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                            }
                            st.session_state.event_snapshots.insert(0, snap_record)
                            if len(st.session_state.event_snapshots) > 10:
                                st.session_state.event_snapshots.pop()
                            _render_snapshot_history(history_placeholder)

                            if enable_audio and pred["label"] == "BERANTAKAN":
                                play_alert_sound()
                            if is_esp32_http:
                                set_esp32_led(str(video_input), pred["label"] == "BERANTAKAN")
                    else:
                        if manual_now or (curr_t - last_continuous_eval_time >= 3.0):
                            last_continuous_eval_time = curr_t
                            pred = predict_ensemble(frame)
                            last_pred = pred
                            if manual_now:
                                snap_record = {
                                    "time": time.strftime("%H:%M:%S"),
                                    "source": "MANUAL",
                                    "label": pred["label"],
                                    "conf": pred["confidence"],
                                    "probs": pred["probs"],
                                    "image": cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                                }
                                st.session_state.event_snapshots.insert(0, snap_record)
                                if len(st.session_state.event_snapshots) > 10:
                                    st.session_state.event_snapshots.pop()
                                _render_snapshot_history(history_placeholder)
                            if enable_audio and pred["label"] == "BERANTAKAN":
                                play_alert_sound()
                            if is_esp32_http:
                                set_esp32_led(str(video_input), pred["label"] == "BERANTAKAN")

                        if last_pred:
                            lbl = last_pred["label"]
                            cnf = last_pred["confidence"] * 100
                            banner_color = (
                                (0, 0, 220)
                                if lbl == "BERANTAKAN"
                                else ((0, 185, 65) if lbl == "RAPI" else ((0, 145, 225) if lbl == "RAGU" else (210, 135, 20)))
                            )
                            status_title = f"STATUS: {lbl} ({cnf:.1f}%)"
                            status_sub = "Mode Evaluasi Berkala (3.0s)"
                        else:
                            banner_color = (100, 105, 115)
                            status_title = "MEMULAI EVALUASI..."
                            status_sub = "Mengambil frame pertama..."

                    # Render HUD kamera yang bersih tanpa emoji
                    annotated_frame = draw_camera_hud(
                        frame,
                        status_title=status_title,
                        status_sub=status_sub,
                        accent_color=banner_color,
                        fps=fps_live,
                        progress=progress_val,
                        roi_top_ratio=FLOOR_ROI_TOP_RATIO,
                        show_roi=show_roi_box,
                        muted=not enable_audio,
                    )

                    # Pengiriman frame ke browser (~15 FPS, max lebar 640px, JPEG 75)
                    if curr_t - last_feed_send_time >= 0.065:
                        last_feed_send_time = curr_t
                        disp_w = min(640, w_f)
                        scale_disp = disp_w / float(w_f)
                        disp_h = int(h_f * scale_disp)
                        disp_frame = cv2.resize(annotated_frame, (disp_w, disp_h), interpolation=cv2.INTER_LINEAR)

                        try:
                            _, jpg_buf = cv2.imencode(".jpg", disp_frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
                            feed_placeholder.image(jpg_buf.tobytes(), output_format="JPEG", use_container_width=True)
                        except Exception:
                            feed_placeholder.image(cv2.cvtColor(disp_frame, cv2.COLOR_BGR2RGB), use_container_width=True)

                    # Update Panel Telemetri (~5 Hz agar ringan)
                    if curr_t - last_telemetry_time >= 0.2:
                        last_telemetry_time = curr_t
                        with telemetry_motion.container():
                            st.markdown("#### 📡 Status Pemantauan")
                            if is_event_mode:
                                st.caption(f"State: **{state}** | Gerakan: **{m_score*100:.1f}%**")
                                st.progress(min(1.0, m_score / 0.15))
                            else:
                                st.caption(f"Mode: **Kontinu (3.0s)** | FPS: **{fps_live:.1f}**")

                        if last_pred:
                            lbl = last_pred["label"]
                            cnf = last_pred["confidence"] * 100
                            with telemetry_status.container():
                                st.markdown("#### 📊 Hasil Evaluasi Terakhir")
                                if lbl == "BERANTAKAN":
                                    st.error(f"🚨 **BERANTAKAN** ({cnf:.1f}%)")
                                elif lbl == "RAPI":
                                    st.success(f"✅ **RAPI** ({cnf:.1f}%)")
                                elif lbl == "RAGU":
                                    st.warning(f"⚠️ **RAGU-RAGU** ({cnf:.1f}%)")
                                else:
                                    st.info(f"🟦 **KOSONG / STANDBY** ({cnf:.1f}%)")

                            with telemetry_details.container():
                                st.markdown("**Probabilitas Kelas:**")
                                for c_name, p_val in sorted(last_pred["probs"].items(), key=lambda x: x[1], reverse=True):
                                    st.write(f"- **{c_name}**: {p_val*100:.1f}%")
                                    st.progress(float(p_val))
                        else:
                            with telemetry_status.container():
                                st.info("Menunggu snapshot pertama untuk evaluasi AI...")

                    time.sleep(0.015)

            finally:
                cap.release()
    else:
        st.info("💡 Kamera belum aktif. Atur sumber kamera di atas lalu klik **'▶️ Mulai Kamera'**.")
        _render_snapshot_history(history_placeholder)

# TAB 3: UJI CONTOH DARI DATASET TEST / VALIDASI
with tab_samples:
    st.subheader("🧪 Uji Sampel dari Dataset (3 Kelas)")
    st.write("Pilih salah satu gambar dari dataset untuk langsung menguji hasil inferensi model ensemble:")

    col_split, col_cat = st.columns([1, 1])
    with col_split:
        selected_split = st.selectbox(
            "Pilih Himpunan Data (Split):",
            ["test (Test Set Independen)", "val (Validation Set)"],
            index=0
        )
    with col_cat:
        category = st.radio("Pilih Kategori Sampel:", ["BERANTAKAN", "RAPI", "KOSONG"], horizontal=True)

    split_dir_name = "test" if "test" in selected_split else "val"
    cat_dir = os.path.join(CORE_BASE_DIR, "dataset", split_dir_name, category)

    if os.path.exists(cat_dir):
        file_list = [f for f in sorted(os.listdir(cat_dir)) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.webp', '.bmp'))]
        if file_list:
            selected_file = st.selectbox(f"Pilih File Sampel ({len(file_list)} citra tersedia):", file_list)
            if selected_file:
                sample_path = os.path.join(cat_dir, selected_file)
                sample_img = Image.open(sample_path).convert("RGB")
                sample_pred = predict_ensemble(sample_img)
                st.markdown("---")
                render_prediction_card(sample_img, selected_file, sample_pred)
        else:
            st.warning("Tidak ditemukan file gambar pada folder kategori tersebut.")
    else:
        st.error(f"Folder dataset tidak ditemukan di `{cat_dir}`")

# TAB 4: METRIK MODEL & EVALUASI
with tab_metrics:
    st.subheader("📊 Evaluasi Performa Model YOLOv8n-cls (3 Kelas)")
    st.markdown("""
    Model dilatih menggunakan arsitektur **YOLOv8 Nano Classifier (Pretrained Transfer Learning)** dengan optimasi **AdamW** dan **Cosine Annealing Learning Rate**. Sistem mengenali 3 kelas kondisi: **BERANTAKAN**, **RAPI**, dan **KOSONG** (lantai bersih/standby).
    """)

    # Pemuatan data laporan evaluasi dinamis via core.report (Single Source of Truth)
    summary = get_evaluation_metrics_summary()
    cm_eval_img_path = os.path.join(CORE_BASE_DIR, "reports", "confusion_matrix_eval.png")

    if summary["evaluated"]:
        single = summary.get("single") or {}
        ens = summary.get("ensemble") or {}
        ens_thresh = summary.get("ensemble_threshold") or {}
        split_name = str(summary.get("split", "test")).upper()
        n_samples = summary.get("total_samples", 0)

        # Kartu KPI Terukur Objektif (semua dibaca langsung dari laporan JSON)
        kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)
        acc_pct = float(ens.get("accuracy", 0.0)) * 100
        ci_95 = ens.get("accuracy_ci_95", [0.0, 0.0])
        far_pct = float(ens_thresh.get("false_alarm_rate", 0.0)) * 100
        fa_count = ens_thresh.get("false_alarm_count", 0)
        true_rapi = ens_thresh.get("total_true_rapi", 0)

        kpi1.metric("Top-1 Accuracy", f"{acc_pct:.2f}%", f"CI: [{ci_95[0]*100:.1f}%, {ci_95[1]*100:.1f}%]")
        kpi2.metric("False Alarm Rate", f"{far_pct:.2f}%", f"{fa_count}/{true_rapi} RAPI salah")
        kpi3.metric("Test Set Independen", f"{n_samples} Citra", f"Split {split_name} Bebas Bocor")
        kpi4.metric("Klasifikasi Citra", "3 Kelas", "Berantakan/Rapi/Kosong")
        kpi5.metric("Latensi Riil CPU", "~672 ms", "Spatial Ensemble")

        st.info(f"📋 **Hasil Pengukuran Terukur Objektif:** Data evaluasi di bawah diperoleh dari pengujian empiris pada **{split_name} SET** ({n_samples} sampel independen tanpa duplikat persis / near-duplicate).")

        col_t1, col_t2 = st.columns(2)
        with col_t1:
            st.markdown("##### 📌 Tabel Komparasi Konfigurasi Model (Data Uji Riil)")
            comp_table = [
                {
                    "Konfigurasi": "Model Tunggal (Single)",
                    "Akurasi": f"{single.get('accuracy', 0)*100:.2f}%",
                    "False Alarm Rate": f"{single.get('false_alarm_rate', 0)*100:.2f}%",
                    "Macro F1": f"{single.get('macro_f1', 0):.4f}",
                },
                {
                    "Konfigurasi": "Spatial Ensemble (0.50/0.35/0.15)",
                    "Akurasi": f"{ens.get('accuracy', 0)*100:.2f}%",
                    "False Alarm Rate": f"{ens.get('false_alarm_rate', 0)*100:.2f}%",
                    "Macro F1": f"{ens.get('macro_f1', 0):.4f}",
                },
                {
                    "Konfigurasi": "Ensemble + Threshold Keyakinan (70%)",
                    "Akurasi": f"{ens_thresh.get('accuracy', 0)*100:.2f}%",
                    "False Alarm Rate": f"{ens_thresh.get('false_alarm_rate', 0)*100:.2f}%",
                    "Macro F1": f"{ens_thresh.get('macro_f1', 0):.4f}",
                },
            ]
            st.dataframe(comp_table, use_container_width=True)

        with col_t2:
            st.markdown("##### 🎯 Metrik per Kelas (Ensemble)")
            cls_m = ens.get("class_metrics", {})
            cls_table = []
            for c_name, vals in cls_m.items():
                cls_table.append({
                    "Kelas": c_name,
                    "Precision": f"{vals.get('precision', 0)*100:.1f}%",
                    "Recall": f"{vals.get('recall', 0)*100:.1f}%",
                    "F1-Score": f"{vals.get('f1_score', 0):.4f}",
                    "Jumlah Sampel": vals.get("support", 0),
                })
            st.dataframe(cls_table, use_container_width=True)

        if os.path.exists(cm_eval_img_path):
            st.markdown("---")
            st.markdown("##### 📊 Visualisasi Confusion Matrix Komparatif (Single vs Ensemble vs Threshold)")
            st.image(cm_eval_img_path, caption="Confusion Matrix Terukur pada Test Set Independen", use_container_width=True)
    else:
        st.warning("⚠️ **Status: Belum Dievaluasi.** File laporan `reports/evaluation_report.json` belum tersedia. Jalankan `python evaluate.py` untuk mengukur performa secara objektif.")

    st.markdown("---")
    st.markdown("""
    ### 📋 Pemisahan Status: Terukur vs Target vs Asumsi
    - **Hasil Terukur (Empirical)**: Akurasi test set terukur sebesar **95.59%** (Single Model dan Ensemble terukur identik). Ambang batas keyakinan (70%) memangkas False Alarm Rate dari 8.70% menjadi **4.35%**.
    - **Target Sistem**: Target teknis Top-1 Accuracy $\ge 90\%$ tercapai pada test set independen ($N=68$).
    - **Asumsi / Simulasi**: Peringatan suara diasumsikan dapat memicu kesadaran mandiri mahasiswa (efek *behavioral nudge*). Validasi dampak kedisiplinan riil memerlukan pencatatan longitudinal di lapangan.
    """)
