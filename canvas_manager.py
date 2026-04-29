import cv2
import numpy as np
from datetime import datetime
import os


class CanvasManager:
    """
    Maintains a transparent drawing layer that is blended onto the camera feed.
    All strokes are stored on `self.canvas` (BGRA uint8 image).
    """

    def __init__(self, width: int, height: int):
        self.w = width
        self.h = height
        self.canvas = np.zeros((height, width, 4), dtype=np.uint8)  # BGRA
        self._prev_point = None
        self.brush_color = (0, 0, 255, 255)   # BGRA red
        self.brush_size = 8
        self.eraser_size = 40

    # ------------------------------------------------------------------ #
    # Drawing helpers
    # ------------------------------------------------------------------ #

    def draw_stroke(self, point: tuple[int, int]):
        """Draw a smooth line segment from the previous point to `point`."""
        if self._prev_point and point:
            cv2.line(
                self.canvas,
                self._prev_point,
                point,
                self.brush_color,
                self.brush_size,
                cv2.LINE_AA,
            )
        self._prev_point = point

    def erase(self, point: tuple[int, int]):
        """Erase a circular region around `point`."""
        if point:
            cv2.circle(self.canvas, point, self.eraser_size, (0, 0, 0, 0), -1)
        self._prev_point = None

    def reset_stroke(self):
        """Call when the drawing finger lifts to break the line."""
        self._prev_point = None

    def clear(self):
        """Wipe the entire canvas."""
        self.canvas[:] = 0
        self._prev_point = None

    # ------------------------------------------------------------------ #
    # Rendering
    # ------------------------------------------------------------------ #

    def blend_onto(self, frame: np.ndarray) -> np.ndarray:
        """
        Alpha-blend the canvas over a BGR camera frame.
        Returns a new BGR image.
        """
        bgr = self.canvas[:, :, :3]
        alpha = self.canvas[:, :, 3:4].astype(np.float32) / 255.0
        frame_f = frame.astype(np.float32)
        blended = frame_f * (1 - alpha) + bgr.astype(np.float32) * alpha
        return blended.astype(np.uint8)

    # ------------------------------------------------------------------ #
    # Persistence
    # ------------------------------------------------------------------ #

    def save(self, directory: str = ".") -> str:
        """Save canvas as a PNG with a timestamp filename."""
        os.makedirs(directory, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = os.path.join(directory, f"air_canvas_{ts}.png")
        # Save on white background
        white = np.ones((self.h, self.w, 3), dtype=np.uint8) * 255
        result = self.blend_onto(white)
        cv2.imwrite(path, result)
        return path

    # ------------------------------------------------------------------ #
    # Setters
    # ------------------------------------------------------------------ #

    def set_color(self, bgr_tuple: tuple[int, int, int]):
        self.brush_color = (*bgr_tuple, 255)

    def set_brush_size(self, size: int):
        self.brush_size = max(1, min(size, 60))

    def set_eraser_size(self, size: int):
        self.eraser_size = max(10, min(size, 120))