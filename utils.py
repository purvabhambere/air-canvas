import cv2
import numpy as np


def draw_hud(
    frame: np.ndarray,
    mode_label: str,
    color_bgr: tuple,
    brush_size: int,
    fps: float,
    toolbar_height: int,
) -> np.ndarray:
    """
    Overlays a small HUD (mode, color swatch, brush size, FPS) in the
    bottom-left corner of the frame.
    """
    h, w = frame.shape[:2]
    hud_x, hud_y = 12, h - 80

    # Semi-transparent background pill
    overlay = frame.copy()
    cv2.rectangle(overlay, (hud_x - 4, hud_y - 6), (hud_x + 260, hud_y + 70), (30, 30, 30), -1, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    # Mode text
    cv2.putText(frame, f"Mode: {mode_label}", (hud_x, hud_y + 16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1, cv2.LINE_AA)

    # Color swatch
    cv2.rectangle(frame, (hud_x, hud_y + 26), (hud_x + 22, hud_y + 48), color_bgr, -1)
    cv2.rectangle(frame, (hud_x, hud_y + 26), (hud_x + 22, hud_y + 48), (200, 200, 200), 1)
    cv2.putText(frame, f"Brush: {brush_size}px", (hud_x + 28, hud_y + 44),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)

    # FPS
    fps_color = (80, 220, 80) if fps >= 25 else (80, 80, 220)
    cv2.putText(frame, f"FPS: {fps:.1f}", (hud_x, hud_y + 66),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, fps_color, 1, cv2.LINE_AA)

    return frame


def draw_cursor(frame: np.ndarray, point: tuple, color_bgr: tuple, size: int):
    """Draws a hollow circle cursor at the fingertip."""
    if point:
        cv2.circle(frame, point, size + 4, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.circle(frame, point, size, color_bgr, 2, cv2.LINE_AA)


def put_notification(frame: np.ndarray, text: str, duration_frames: int, counter: int):
    """
    Shows a centered notification banner for `duration_frames` frames.
    Pass the current counter; it counts down to zero.
    Returns counter - 1.
    """
    if counter > 0:
        h, w = frame.shape[:2]
        overlay = frame.copy()
        cv2.rectangle(overlay, (w // 2 - 140, h // 2 - 24), (w // 2 + 140, h // 2 + 24),
                      (30, 30, 30), -1, cv2.LINE_AA)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        cv2.putText(frame, text, (w // 2 - 120, h // 2 + 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (240, 240, 240), 1, cv2.LINE_AA)
        return counter - 1
    return 0