"""
AI Air Canvas — entry point
Run: python main.py

Gestures:
  ☝  Index finger only     → Draw
  ✌  Index + middle        → Erase
  🖐  Open palm             → Select color from toolbar
  🤙  Pinky only            → Clear canvas
  Q / ESC                  → Quit
  S                        → Save PNG to ./output/
  +  / -                   → Increase / decrease brush size
"""

import cv2
import time

from hand_detector import HandDetector
from gesture_engine import GestureEngine, GestureMode
from canvas_manager import CanvasManager
from color_palette  import ColorPalette
from utils          import draw_hud, draw_cursor, put_notification


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Cannot open webcam. Check permissions in System Settings → Privacy → Camera.")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    detector = HandDetector(max_hands=1, detection_confidence=0.75, tracking_confidence=0.75)
    engine   = GestureEngine()
    canvas   = CanvasManager(W, H)
    palette  = ColorPalette()

    prev_time      = time.time()
    notif_text     = ""
    notif_counter  = 0
    NOTIF_DURATION = 45   # frames

    print("Air Canvas started. Press Q or ESC to quit, S to save.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Frame grab failed — check webcam connection.")
            break

        # Mirror for natural drawing experience
        frame = cv2.flip(frame, 1)

        # ── Hand detection ──────────────────────────────────────────────
        frame = detector.process(frame)
        finger_states = detector.get_finger_states()
        mode = engine.update(finger_states)

        index_tip = detector.get_landmark(8)   # index fingertip
        middle_tip = detector.get_landmark(12)

        # ── Gesture logic ───────────────────────────────────────────────
        if mode == GestureMode.DRAWING:
            # Lift pen when entering toolbar zone
            if index_tip and index_tip[1] < palette.toolbar_height:
                canvas.reset_stroke()
            else:
                canvas.draw_stroke(index_tip)

        elif mode == GestureMode.ERASING:
            midpoint = None
            if index_tip and middle_tip:
                midpoint = ((index_tip[0] + middle_tip[0]) // 2,
                            (index_tip[1] + middle_tip[1]) // 2)
            canvas.erase(midpoint)

        elif mode == GestureMode.SELECTING:
            selected = palette.check_selection(index_tip)
            if selected:
                canvas.set_color(selected)
                notif_text = f"Color: {palette.color_names[palette.selected_idx]}"
                notif_counter = NOTIF_DURATION

        elif mode == GestureMode.CLEAR:
            if engine.mode_changed():
                canvas.clear()
                notif_text = "Canvas cleared"
                notif_counter = NOTIF_DURATION

        else:
            canvas.reset_stroke()

        # ── Rendering ───────────────────────────────────────────────────
        output = canvas.blend_onto(frame)
        palette.draw(output)

        color_bgr = canvas.brush_color[:3]
        draw_cursor(output, index_tip, color_bgr, canvas.brush_size)

        fps = 1.0 / max(time.time() - prev_time, 1e-6)
        prev_time = time.time()

        draw_hud(output, mode.name, color_bgr, canvas.brush_size, fps, palette.toolbar_height)
        notif_counter = put_notification(output, notif_text, NOTIF_DURATION, notif_counter)

        cv2.imshow("AI Air Canvas  [Q/ESC = quit | S = save | +/- = brush size]", output)

        # ── Key handling ────────────────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), 27):   # Q or ESC
            break
        elif key == ord('s'):
            path = canvas.save("output")
            notif_text = f"Saved: {path}"
            notif_counter = NOTIF_DURATION
            print(f"Saved to {path}")
        elif key == ord('+') or key == ord('='):
            canvas.set_brush_size(canvas.brush_size + 2)
        elif key == ord('-'):
            canvas.set_brush_size(canvas.brush_size - 2)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()