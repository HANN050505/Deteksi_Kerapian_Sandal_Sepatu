"""
Modul utilitas HUD (Heads-Up Display) kamera untuk tampilan OpenCV & Streamlit.
Menyediakan overlay yang bersih, bebas karakter emoji/ASCII error, responsif terhadap
lebar frame, serta menampilkan zona ROI berlabel dan progress bar status.
"""
from __future__ import annotations

import cv2
import numpy as np


def _fit_text(text: str, font: int, scale: float, thickness: int, max_width: int) -> str:
    """Memotong teks dengan elipsis jika melebihi lebar maksimum piksel."""
    if max_width <= 20:
        return ""
    (tw, _), _ = cv2.getTextSize(text, font, scale, thickness)
    if tw <= max_width:
        return text
    trimmed = text
    while len(trimmed) > 3:
        trimmed = trimmed[:-1]
        (tw, _), _ = cv2.getTextSize(trimmed + "...", font, scale, thickness)
        if tw <= max_width:
            return trimmed + "..."
    return text[:3]


def draw_roi_zone(
    frame: np.ndarray,
    roi_top_ratio: float,
    bottom_margin: int = 8,
    label: str = "ZONA LANTAI",
    color: tuple[int, int, int] = (255, 190, 40),
) -> None:
    """Menggambar penanda sudut ROI lantai yang rapi dan berlabel."""
    h, w = frame.shape[:2]
    x1, y1 = 8, max(52, int(h * roi_top_ratio))
    x2, y2 = w - 8, max(y1 + 20, h - bottom_margin)
    if y2 <= y1 + 10 or x2 <= x1 + 20:
        return

    # Garis batas tipis putus-putus / semi-transparan
    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 1)
    cv2.addWeighted(overlay, 0.45, frame, 0.55, 0, frame)

    # Corner brackets tegas di 4 sudut
    corner = max(14, min(26, w // 24))
    t = 2
    # Kiri atas
    cv2.line(frame, (x1, y1), (x1 + corner, y1), color, t, cv2.LINE_AA)
    cv2.line(frame, (x1, y1), (x1, y1 + corner), color, t, cv2.LINE_AA)
    # Kanan atas
    cv2.line(frame, (x2, y1), (x2 - corner, y1), color, t, cv2.LINE_AA)
    cv2.line(frame, (x2, y1), (x2, y1 + corner), color, t, cv2.LINE_AA)
    # Kiri bawah
    cv2.line(frame, (x1, y2), (x1 + corner, y2), color, t, cv2.LINE_AA)
    cv2.line(frame, (x1, y2), (x1, y2 - corner), color, t, cv2.LINE_AA)
    # Kanan bawah
    cv2.line(frame, (x2, y2), (x2 - corner, y2), color, t, cv2.LINE_AA)
    cv2.line(frame, (x2, y2), (x2, y2 - corner), color, t, cv2.LINE_AA)

    # Label pill kecil di pojok kiri atas ROI
    if label:
        font = cv2.FONT_HERSHEY_SIMPLEX
        f_scale = 0.42
        (tw, th), _ = cv2.getTextSize(label, font, f_scale, 1)
        pad_x, pad_y = 6, 4
        cv2.rectangle(frame, (x1, y1 - th - pad_y * 2), (x1 + tw + pad_x * 2, y1), color, -1)
        cv2.putText(
            frame,
            label,
            (x1 + pad_x, y1 - pad_y),
            font,
            f_scale,
            (15, 18, 24),
            1,
            cv2.LINE_AA,
        )


def draw_camera_hud(
    frame: np.ndarray,
    status_title: str,
    status_sub: str = "",
    accent_color: tuple[int, int, int] = (180, 180, 40),
    fps: float = 0.0,
    progress: float | None = None,
    roi_top_ratio: float | None = 0.35,
    show_roi: bool = True,
    muted: bool = False,
    bottom_left_text: str | None = None,
    bottom_left_color: tuple[int, int, int] = (60, 60, 70),
    bottom_right_hints: str | None = None,
) -> np.ndarray:
    """Merender HUD kamera modern yang ringkas, adaptif, dan bebas overlap.

    Seluruh teks harus berupa ASCII agar dirender sempurna oleh cv2.putText.
    """
    annotated = frame.copy()
    h, w = annotated.shape[:2]

    has_bottom = bool(bottom_left_text or bottom_right_hints)
    bottom_h = 34 if has_bottom else 0

    if show_roi and roi_top_ratio is not None:
        draw_roi_zone(annotated, roi_top_ratio=roi_top_ratio, bottom_margin=bottom_h + 8)

    # --- Top HUD Bar (ringkas 48px) ---
    top_h = 48 if status_sub else 36
    overlay = annotated.copy()
    cv2.rectangle(overlay, (0, 0), (w, top_h), (18, 22, 28), -1)
    cv2.addWeighted(overlay, 0.74, annotated, 0.26, 0, annotated)

    # Garis aksen warna di sisi kiri
    cv2.rectangle(annotated, (0, 0), (6, top_h), accent_color, -1)

    font_title = cv2.FONT_HERSHEY_DUPLEX
    font_sub = cv2.FONT_HERSHEY_SIMPLEX
    title_scale = max(0.48, min(0.66, w / 960.0))
    sub_scale = max(0.38, min(0.48, w / 1250.0))

    # Info kanan atas: FPS & Mute badge
    right_tags = []
    if muted:
        right_tags.append("MUTE")
    if fps > 0:
        right_tags.append(f"FPS {fps:.1f}")
    right_str = " | ".join(right_tags)

    right_w = 0
    if right_str:
        (rw, _), _ = cv2.getTextSize(right_str, font_sub, sub_scale, 1)
        right_w = rw + 20
        cv2.putText(
            annotated,
            right_str,
            (w - rw - 12, 21),
            font_sub,
            sub_scale,
            (200, 210, 220),
            1,
            cv2.LINE_AA,
        )

    max_title_w = w - 24 - right_w
    fitted_title = _fit_text(status_title, font_title, title_scale, 1, max_title_w)
    cv2.putText(
        annotated,
        fitted_title,
        (14, 22),
        font_title,
        title_scale,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )

    if status_sub:
        fitted_sub = _fit_text(status_sub, font_sub, sub_scale, 1, w - 24)
        cv2.putText(
            annotated,
            fitted_sub,
            (14, 41),
            font_sub,
            sub_scale,
            (200, 210, 220),
            1,
            cv2.LINE_AA,
        )

    # Progress bar tipis di tepi bawah top HUD
    if progress is not None:
        clamped = max(0.0, min(1.0, float(progress)))
        bar_w = int((w - 6) * clamped)
        cv2.rectangle(annotated, (6, top_h - 3), (w, top_h), (45, 50, 60), -1)
        if bar_w > 0:
            cv2.rectangle(annotated, (6, top_h - 3), (6 + bar_w, top_h), accent_color, -1)

    # --- Bottom HUD Bar ---
    if has_bottom:
        overlay_b = annotated.copy()
        cv2.rectangle(overlay_b, (0, h - bottom_h), (w, h), (18, 22, 28), -1)
        cv2.addWeighted(overlay_b, 0.78, annotated, 0.22, 0, annotated)

        hint_w = 0
        if bottom_right_hints:
            (hw, _), _ = cv2.getTextSize(bottom_right_hints, font_sub, sub_scale, 1)
            hint_w = hw + 20
            cv2.putText(
                annotated,
                bottom_right_hints,
                (w - hw - 10, h - 11),
                font_sub,
                sub_scale,
                (180, 190, 205),
                1,
                cv2.LINE_AA,
            )

        if bottom_left_text:
            max_bl_w = max(60, w - hint_w - 22)
            fitted_bl = _fit_text(bottom_left_text, font_sub, sub_scale, 1, max_bl_w)
            (blw, blh), _ = cv2.getTextSize(fitted_bl, font_sub, sub_scale, 1)
            cv2.rectangle(
                annotated,
                (8, h - bottom_h + 5),
                (18 + blw + 6, h - 5),
                bottom_left_color,
                -1,
            )
            cv2.putText(
                annotated,
                fitted_bl,
                (14, h - 11),
                font_sub,
                sub_scale,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

    return annotated
