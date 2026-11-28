"""Interactive webcam session: liveness challenge first, then verification."""

from __future__ import annotations

import cv2
import numpy as np

from .liveness import LivenessChallenge
from .pipeline import FacePipeline
from .templates import TemplateStore

INSTRUCTIONS = {
    "LEFT": "Turn your head LEFT",
    "RIGHT": "Turn your head RIGHT",
    "CENTER": "Look straight at the camera",
}


def _draw(frame: np.ndarray, text: str, color=(255, 255, 255)) -> None:
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 40), (0, 0, 0), -1)
    cv2.putText(frame, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)


def run_live_session(
    pipe: FacePipeline,
    store: TemplateStore,
    user_id: str,
    threshold: float,
    camera: int = 0,
) -> int:
    cap = cv2.VideoCapture(camera)
    if not cap.isOpened():
        print("error: could not open camera")
        return 2

    challenge = LivenessChallenge.random(length=3)
    best_frame, best_face = None, None
    result_text, color = None, (255, 255, 255)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            face = pipe.largest_face(frame)
            faces_count = len(pipe.detect(frame)) if face is not None else 0

            if result_text is None:
                if faces_count > 1:
                    challenge.failed_reason = "multiple faces"
                challenge.update(face.landmarks if face is not None else None)
                if face is not None and challenge.current is not None and challenge.current.value == "CENTER":
                    best_frame, best_face = frame.copy(), face

                if challenge.failed_reason:
                    result_text, color = f"Liveness failed: {challenge.failed_reason}", (0, 0, 255)
                elif challenge.passed:
                    if best_face is None:
                        best_frame, best_face = frame.copy(), face
                    if best_face is None:
                        result_text, color = "No face for verification", (0, 0, 255)
                    else:
                        score = store.best_score(user_id, pipe.embed(best_frame, best_face))
                        accepted = score >= threshold
                        result_text = f"{'ACCEPTED' if accepted else 'REJECTED'} {user_id} score={score:.3f}"
                        color = (0, 200, 0) if accepted else (0, 0, 255)
                        print(result_text)
                else:
                    step = challenge.steps.index(challenge.current) + 1 if challenge.current else 0
                    _draw(frame, f"[{step}/{len(challenge.steps)}] {INSTRUCTIONS[challenge.current.value]}")

            if face is not None:
                x, y, w, h = face.box
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 200, 255), 2)
            if result_text:
                _draw(frame, result_text + "  (q to quit)", color)

            cv2.imshow("faceauth", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
    return 0 if result_text and result_text.startswith("ACCEPTED") else 1
