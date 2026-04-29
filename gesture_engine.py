from enum import Enum, auto


class GestureMode(Enum):
    IDLE      = auto()   # No hand or fist
    DRAWING   = auto()   # Index finger only
    ERASING   = auto()   # Index + middle (peace sign)
    SELECTING = auto()   # All five fingers (open palm)
    CLEAR     = auto()   # Pinky only (momentary)


class GestureEngine:
    """
    Converts MediaPipe finger states into high-level drawing modes.

    Finger state list: [thumb, index, middle, ring, pinky]
    """

    def __init__(self):
        self.mode = GestureMode.IDLE
        self._prev_mode = GestureMode.IDLE

    def update(self, finger_states: list[bool]) -> GestureMode:
        thumb, index, middle, ring, pinky = finger_states

        if not any(finger_states):
            mode = GestureMode.IDLE
        elif index and not middle and not ring and not pinky:
            mode = GestureMode.DRAWING
        elif index and middle and not ring and not pinky:
            mode = GestureMode.ERASING
        elif thumb and index and middle and ring and pinky:
            mode = GestureMode.SELECTING
        elif pinky and not index and not middle and not ring:
            mode = GestureMode.CLEAR
        else:
            mode = GestureMode.IDLE

        self._prev_mode = self.mode
        self.mode = mode
        return self.mode

    def mode_changed(self) -> bool:
        return self.mode != self._prev_mode