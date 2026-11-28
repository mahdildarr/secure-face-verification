"""faceauth: face verification with liveness checks and encrypted template storage."""

from .pipeline import FacePipeline, FaceResult
from .metrics import VerificationReport, evaluate_scores
from .templates import TemplateStore

__all__ = [
    "FacePipeline",
    "FaceResult",
    "TemplateStore",
    "VerificationReport",
    "evaluate_scores",
]

__version__ = "0.1.0"
