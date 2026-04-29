import mediapipe as mp
import cv2

class HandDetector:
    """
    Wraps MediaPipe Hands for detecting and tracking hand landmarks.
    Optimized for single-hand air canvas use.
    """

    TIP_IDS = [4, 8, 12, 16, 20]  # thumb, index, middle, ring, pinky tips

    def __init__(self, max_hands=1, detection_confidence=0.75, tracking_confidence=0.75):
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=max_hands,
            min_detection_confidence=detection_confidence,
            min_tracking_confidence=tracking_confidence,
        )
        self.mp_draw = mp.solutions.drawing_utils
        self.draw_spec = self.mp_draw.DrawingSpec(thickness=1, circle_radius=2)
        self.landmarks = []  # list of (x, y) in pixel coords
        self.results = None

    def process(self, frame):
        """
        Detect hands in an RGB frame and store landmark pixel coords.
        Returns the annotated frame.
        """
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        self.results = self.hands.process(rgb)
        rgb.flags.writeable = True

        h, w = frame.shape[:2]
        self.landmarks = []

        if self.results.multi_hand_landmarks:
            for hand_lms in self.results.multi_hand_landmarks:
                self.mp_draw.draw_landmarks(
                    frame,
                    hand_lms,
                    self.mp_hands.HAND_CONNECTIONS,
                    self.draw_spec,
                    self.draw_spec,
                )
                for lm in hand_lms.landmark:
                    self.landmarks.append((int(lm.x * w), int(lm.y * h)))
        return frame

    def get_finger_states(self):
        """
        Returns a list of 5 booleans: True = finger is up.
        Index 0 = thumb, 1 = index, ..., 4 = pinky.
        """
        if not self.landmarks:
            return [False] * 5

        states = []
        # Thumb: compare tip x to IP joint x (mirrored camera)
        states.append(self.landmarks[4][0] < self.landmarks[3][0])
        # Other fingers: tip y above PIP joint y
        for tip in self.TIP_IDS[1:]:
            states.append(self.landmarks[tip][1] < self.landmarks[tip - 2][1])
        return states

    def get_landmark(self, idx):
        """Returns (x, y) for a specific landmark index, or None."""
        if self.landmarks and idx < len(self.landmarks):
            return self.landmarks[idx]
        return None

    def hand_detected(self):
        return bool(self.landmarks)