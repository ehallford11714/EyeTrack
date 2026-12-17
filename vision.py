"""Local OpenCV capture and two interchangeable eye feature extractors."""
from dataclasses import dataclass
import math
import cv2
import numpy as np


@dataclass
class Eye:
    status: str
    u: float | None = None
    v: float | None = None
    # Normalized face center and inter-canthus span for the motion guard.
    cx: float | None = None
    cy: float | None = None
    width: float | None = None
    face: list | None = None
    optic: dict | None = None


class FaceTracker:
    capture_face = False
    capture_optics = False
    def __init__(self):
        try:
            import mediapipe as mp
            mesh = mp.solutions.face_mesh.FaceMesh
        except (ImportError, AttributeError) as exc:
            raise RuntimeError("Face mode needs the versions in requirements.txt. "
                               "Use the project environment or run setup first.") from exc
        self.mesh = mesh(max_num_faces=1, refine_landmarks=True,
                         min_detection_confidence=0.6, min_tracking_confidence=0.6)

    def close(self):
        self.mesh.close()

    @staticmethod
    def features(points, w, h):
        # Orient each eye from image left to image right. Project onto the
        # corner axis and its perpendicular so screen roll has less effect.
        ratios = []
        for a, b, top, bottom, iris in [(33, 133, 159, 145, 468),
                                       (362, 263, 386, 374, 473)]:
            d = points[b] - points[a]
            length = np.linalg.norm(d)
            if length < 14:
                return Eye("too_far")
            tangent = d / length
            normal = np.array([-tangent[1], tangent[0]])
            opening = (points[bottom] - points[top]) @ normal / length
            if opening < 0.125:
                return Eye("closed_or_occluded")
            offset = (points[iris] - (points[a] + points[b]) / 2) / length
            u, v = offset @ tangent, offset @ normal
            if abs(u) > 0.42 or abs(v) > 0.32:
                return Eye("bad_landmarks")
            ratios.append((u, v))
        if np.linalg.norm(np.subtract(*ratios)) > 0.22:
            return Eye("eyes_disagree")
        u, v = np.mean(ratios, axis=0)
        center = (points[33] + points[263]) / 2
        return Eye("ok", float(u), float(v), float(center[0]/w), float(center[1]/h),
                   float(np.linalg.norm(points[263]-points[33])/w))

    def read(self, frame):
        h, w = frame.shape[:2]
        result = self.mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if not result.multi_face_landmarks:
            return Eye("no_face")
        face = result.multi_face_landmarks[0].landmark
        if len(face) < 478:
            return Eye("no_iris")
        points=np.array([(p.x*w, p.y*h) for p in face])
        eye=self.features(points,w,h)
        if self.capture_optics:
            from optics import observe
            try:
                eye.optic=observe(frame,points)
            except (cv2.error,ValueError,IndexError,FloatingPointError):
                eye.optic=None
        if self.capture_face and eye.status=="ok":
            from facial import measure
            eye.face=measure(points)
        return eye


class PupilTracker:
    """For a fixed, tightly cropped, high-contrast, dark-pupil eye camera only."""
    def close(self):
        pass

    def read(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        lo, mid = np.percentile(gray, [1, 50])
        if mid - lo < 32:
            return Eye("low_contrast")
        mask = cv2.threshold(gray, lo + 0.33 * (mid - lo), 255, cv2.THRESH_BINARY_INV)[1]
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        candidates = []
        for contour in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            area = cv2.contourArea(contour)
            if not 0.006 < area/(h*w) < 0.19:
                continue
            x, y, bw, bh = cv2.boundingRect(contour)
            if x < 2 or y < 2 or x+bw >= w-2 or y+bh >= h-2:
                continue
            circ = 4*math.pi*area / max(1, cv2.arcLength(contour, True)**2)
            if circ < 0.60 or min(bw, bh)/max(bw, bh) < 0.56:
                continue
            m = cv2.moments(contour)
            candidates.append((area*circ, m["m10"]/area/w, m["m01"]/area/h))
        if not candidates:
            return Eye("no_pupil")
        candidates.sort(reverse=True)
        if len(candidates) > 1 and candidates[1][0] > 0.6*candidates[0][0]:
            return Eye("ambiguous_pupil")
        return Eye("ok", *candidates[0][1:])


def tracker(mode):
    return FaceTracker() if mode == "face" else PupilTracker()


def video_frames(path, times=None, fps_override=None):
    """Yield decoded images and elapsed milliseconds. Refuse misaligned sidecars."""
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError(f"Cannot open video {path}")
        fps = fps_override or cap.get(cv2.CAP_PROP_FPS)
        if times is None and not (0 < fps <= 5000):
            raise ValueError("Invalid video frame rate. Specify --fps.")
        i, last, start = 0, -1, None
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if times is not None:
                if i >= len(times):
                    raise ValueError("Video has more frames than the timing file.")
                t = float(times[i])
            else:
                pts = float(cap.get(cv2.CAP_PROP_POS_MSEC))
                if start is None:
                    start = pts
                t = pts - start
                if fps_override or not math.isfinite(t) or t <= last:
                    t = max(1000*i/fps, last + 1000/fps)
            if not math.isfinite(t) or t < 0 or t <= last:
                raise ValueError("Frame times must be finite, nonnegative and increasing.")
            yield t, frame
            i += 1
            last = t
        if not i:
            raise ValueError("No frames decoded.")
        if times is not None and i != len(times):
            raise ValueError(f"Expected {len(times)} frames but decoded {i}.")
    finally:
        cap.release()
