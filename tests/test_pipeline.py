"""Integration tests on real images.

Skipped when the models are not downloaded. The face tests also need a folder
of photos, set with FACEAUTH_TEST_DIR, containing at least:

  person_a_1.jpg, person_a_2.jpg   two photos of the same person
  person_b_1.jpg                   a photo of someone else

Test photos are not committed to the repository.
"""

import os
from pathlib import Path

import numpy as np
import pytest

from faceauth.pipeline import DEFAULT_MODEL_DIR, RECOGNIZER_FILE, FacePipeline, cosine_similarity, load_image

pytestmark = pytest.mark.skipif(
    not (DEFAULT_MODEL_DIR / RECOGNIZER_FILE).exists(), reason="models not downloaded"
)

TEST_DIR = os.environ.get("FACEAUTH_TEST_DIR")
needs_photos = pytest.mark.skipif(not TEST_DIR, reason="FACEAUTH_TEST_DIR not set")


@pytest.fixture(scope="module")
def pipe():
    return FacePipeline()


def _img(name):
    return load_image(Path(TEST_DIR) / name)


@needs_photos
def test_detects_face_with_landmarks(pipe):
    faces = pipe.detect(_img("person_a_1.jpg"))
    assert faces
    assert faces[0].score > 0.8
    assert faces[0].landmarks.shape == (5, 2)


@needs_photos
def test_embedding_is_unit_length(pipe):
    emb = pipe.embed_image(_img("person_a_1.jpg"))
    assert emb.shape == (128,)
    assert np.linalg.norm(emb) == pytest.approx(1.0, abs=1e-5)


@needs_photos
def test_same_person_scores_higher_than_different(pipe):
    a1 = pipe.embed_image(_img("person_a_1.jpg"))
    a2 = pipe.embed_image(_img("person_a_2.jpg"))
    b1 = pipe.embed_image(_img("person_b_1.jpg"))
    assert cosine_similarity(a1, a2) > cosine_similarity(a1, b1)


def test_no_face_raises(pipe):
    blank = np.zeros((200, 200, 3), dtype=np.uint8)
    with pytest.raises(ValueError):
        pipe.embed_image(blank)
