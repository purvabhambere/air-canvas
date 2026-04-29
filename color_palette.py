import cv2
import numpy as np


# BGR color values for the palette
COLORS = {
    "Red":    (0,   0,   220),
    "Green":  (0,   180, 0),
    "Blue":   (220, 60,  0),
    "Yellow": (0,   220, 220),
    "White":  (240, 240, 240),
    "Purple": (180, 0,   180),
    "Orange": (0,   140, 255),
    "Cyan":   (220, 200, 0),
}

SWATCH_W  = 60
SWATCH_H  = 40
PADDING   = 6
BAR_Y     = 10   # top offset


class ColorPalette:
    """
    Draws a horizontal color toolbar at the top of the frame.
    Detects when the index fingertip hovers over a swatch.
    """

    def __init__(self):
        self.color_names = list(COLORS.keys())
        self.color_values = list(COLORS.values())
        self.selected_idx = 0
        self._rects: list[tuple[int, int, int, int]] = []  # (x1, y1, x2, y2)
        self._build_rects()

    def _build_rects(self):
        self._rects.clear()
        x = PADDING
        for _ in self.color_names:
            self._rects.append((x, BAR_Y, x + SWATCH_W, BAR_Y + SWATCH_H))
            x += SWATCH_W + PADDING

    def draw(self, frame: np.ndarray) -> np.ndarray:
        overlay = frame.copy()
        for i, (x1, y1, x2, y2) in enumerate(self._rects):
            color = self.color_values[i]
            cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
            if i == self.selected_idx:
                cv2.rectangle(overlay, (x1 - 2, y1 - 2), (x2 + 2, y2 + 2), (255, 255, 255), 2)
            label = self.color_names[i]
            cv2.putText(
                overlay, label, (x1 + 4, y2 - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (20, 20, 20), 1, cv2.LINE_AA,
            )
        # Blend toolbar slightly
        frame[:] = cv2.addWeighted(overlay, 0.85, frame, 0.15, 0)
        return frame

    def check_selection(self, point: tuple[int, int]) -> int | None:
        """
        Returns the color BGR tuple if `point` is inside a swatch, else None.
        Updates selected_idx accordingly.
        """
        if point is None:
            return None
        px, py = point
        for i, (x1, y1, x2, y2) in enumerate(self._rects):
            if x1 <= px <= x2 and y1 <= py <= y2:
                self.selected_idx = i
                return self.color_values[i]
        return None

    @property
    def selected_color(self):
        return self.color_values[self.selected_idx]

    @property
    def toolbar_height(self):
        return BAR_Y + SWATCH_H + PADDING