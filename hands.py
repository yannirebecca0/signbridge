"""Shared: hand landmark detection + feature normalization."""
import time, cv2, numpy as np, mediapipe as mp
from mediapipe.tasks.python import vision, BaseOptions

class HandTracker:
    def __init__(self, model="hand_landmarker.task"):
        opts = vision.HandLandmarkerOptions(base_options=BaseOptions(model_asset_path=model),
                                            running_mode=vision.RunningMode.VIDEO, num_hands=1)
        self.det = vision.HandLandmarker.create_from_options(opts)
        self.t0 = time.time()

    def find(self, frame_bgr):
        """Return list of 21 (x,y,z) landmarks or None."""
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        r = self.det.detect_for_video(img, int((time.time() - self.t0) * 1000))
        return [(p.x, p.y, p.z) for p in r.hand_landmarks[0]] if r.hand_landmarks else None

def features(lm):
    """Wrist-relative, scale-normalized 63-dim vector."""
    a = np.array(lm, dtype=np.float32)
    a -= a[0]
    a /= (np.linalg.norm(a[9]) or 1.0)  # wrist -> middle-finger base = hand size
    return a.flatten()

def draw(frame, lm):
    h, w = frame.shape[:2]
    for x, y, _ in lm:
        cv2.circle(frame, (int(x * w), int(y * h)), 3, (0, 255, 0), -1)
