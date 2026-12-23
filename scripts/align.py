import cv2
import numpy as np

ARCFACE_DST = np.array([
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041],
], dtype=np.float32)


def align_face_5pt(img_bgr: np.ndarray, landmarks: np.ndarray, out_size: int = 112) -> np.ndarray:
    """Align a face to 112x112 BGR using 5 landmarks."""
    src = np.asarray(landmarks, dtype=np.float32).reshape(5, 2)
    dst = ARCFACE_DST * (out_size / 112.0)
    M, _ = cv2.estimateAffinePartial2D(src, dst, method=cv2.LMEDS)
    if M is None:
        M = cv2.getAffineTransform(src[:3], dst[:3])
    return cv2.warpAffine(img_bgr, M, (out_size, out_size), borderValue=0.0)


def blur_score(img_bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def black_border_ratio(aligned_bgr: np.ndarray) -> float:
    """Fraction of near-black pixels (catches warped out-of-frame/half-black crops)."""
    gray = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2GRAY)
    return float((gray <= 3).mean())


def estimate_yaw_ratio(landmarks: np.ndarray) -> float:
    """Rough frontalness metric from 5 landmarks:
    0.0 = perfectly frontal, >0.85 = extreme side profile (one eye & nose collapsed).
    """
    lm = np.asarray(landmarks, dtype=np.float32).reshape(5, 2)
    le, re, nose = lm[0], lm[1], lm[2]
    eye_dist = float(np.linalg.norm(re - le))
    if eye_dist < 1e-3:
        return 10.0
    eye_mid = (le + re) * 0.5
    # Project nose offset onto the eye axis
    axis = (re - le) / eye_dist
    proj = float(np.dot(nose - eye_mid, axis))
    return abs(proj) / (eye_dist * 0.5)


def check_face_quality(
    det_score: float,
    box,
    landmarks: np.ndarray,
    aligned_bgr: np.ndarray,
    strict_video: bool = False,
):
    """Returns (ok: bool, reason: str)."""
    x, y, w, h = box
    min_score = 0.65 if strict_video else 0.50
    min_size = 42 if strict_video else 28
    min_blur = 20.0 if strict_video else 8.0
    max_black = 0.22 if strict_video else 0.35
    max_yaw = 0.85 if strict_video else 1.45

    if det_score < min_score:
        return False, f'low_det({det_score:.2f})'
    if min(w, h) < min_size:
        return False, f'small({int(min(w,h))}px)'
    br = black_border_ratio(aligned_bgr)
    if br > max_black:
        return False, f'oob_black({br:.2f})'
    yr = estimate_yaw_ratio(landmarks)
    if yr > max_yaw:
        return False, f'extreme_profile(yaw={yr:.2f})'
    bs = blur_score(aligned_bgr)
    if bs < min_blur:
        return False, f'blur({bs:.1f})'
    return True, 'ok'


class YuNetDetector:
    """Tiny ~228KB OpenCV YuNet detector with adaptive multi-scale inference."""

    def __init__(self, model_path: str, score_thresh: float = 0.50, nms_thresh: float = 0.3, top_k: int = 50):
        self.model_path = model_path
        self.detector = cv2.FaceDetectorYN.create(
            model_path, '', (320, 320), score_thresh, nms_thresh, top_k
        )

    def _detect_at(self, img_bgr: np.ndarray, max_side: int):
        h, w = img_bgr.shape[:2]
        scale = 1.0
        if max_side > 0 and max(h, w) > max_side:
            scale = max_side / float(max(h, w))
            im = cv2.resize(img_bgr, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
        else:
            im = img_bgr
        ih, iw = im.shape[:2]
        self.detector.setInputSize((iw, ih))
        _, faces = self.detector.detect(im)
        if faces is None or len(faces) == 0:
            return []
        inv = 1.0 / scale
        results = []
        for f in faces:
            box = (f[:4] * inv).astype(np.float32)
            lmk = (f[4:14].reshape(5, 2) * inv).astype(np.float32)
            score = float(f[14])
            results.append({'box': box, 'landmarks': lmk, 'score': score})
        results.sort(key=lambda d: d['box'][2] * d['box'][3], reverse=True)
        return results

    def detect(self, img_bgr: np.ndarray, max_side: int = 640):
        results = self._detect_at(img_bgr, max_side=max_side)
        if not results and max(img_bgr.shape[:2]) > max_side:
            results = self._detect_at(img_bgr, max_side=0)
        return results
