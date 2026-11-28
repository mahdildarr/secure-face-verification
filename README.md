# Secure Face Verification

Face verification system with a challenge-response liveness check and encrypted biometric template storage. Built with OpenCV (YuNet detector, SFace recognizer), it runs fully offline on a CPU.

The project started from a course report on biometric authentication for *Computer Network and Security*. The goal was to move from theory to a working system and to look at it from an attacker's point of view: what happens when someone holds up a photo, steals the template database, or swaps one user's template for another.

![Liveness simulation](docs/liveness_simulation.png)

## Features

- **1:1 verification and 1:N identification** with 128-d SFace embeddings and cosine similarity
- **Challenge-response liveness**: the user follows a random head-turn sequence (for example LEFT, CENTER, RIGHT). A printed photo or static screen cannot respond and times out.
- **Encrypted template store**: AES-256-GCM per template, key derived with scrypt, user id bound as associated data
- **Evaluation tooling**: FAR, FRR, EER, AUC and FRR at a fixed FAR, plus a DET curve on the LFW benchmark
- **CLI** for enroll / verify / identify / compare and an interactive webcam mode
- Unit tests for metrics, cryptography and liveness logic, with CI on GitHub Actions

## How it works

```mermaid
flowchart LR
    A[Camera frame] --> B[YuNet detector<br/>box + 5 landmarks]
    B --> C{Liveness challenge<br/>random head-turn sequence}
    C -- fail --> X[Reject]
    C -- pass --> D[SFace alignment + embedding<br/>128-d, L2-normalised]
    D --> E[Cosine similarity<br/>vs. enrolled templates]
    F[(Encrypted store<br/>AES-256-GCM)] --> E
    E --> G{score >= threshold}
    G -- yes --> H[Accept]
    G -- no --> X
```

### Liveness without a 3D model

When the head turns, the nose tip moves horizontally relative to the midpoint between the eyes. The yaw estimate is that offset divided by the inter-ocular distance, which makes it independent of how far the user stands from the camera:

```
yaw_ratio = (nose_x - eye_mid_x) / eye_distance
```

A pose must be held for several consecutive frames, so a single noisy detection cannot complete a step. The sequence is drawn with `random.SystemRandom`, so a pre-recorded video of one sequence is unlikely to match the next prompt.

### Template protection

A face embedding cannot be changed after a leak, so it is treated like key material:

| Threat | Mitigation |
|---|---|
| Template database is copied | Templates are AES-256-GCM ciphertext; the key is derived from a passphrase with scrypt (n=2^15) and a per-store salt |
| Attacker copies their own template onto a victim's record | The user id is the GCM associated data, so the swapped record fails authentication (see `test_swapped_record_fails_authentication`) |
| File tampering | GCM authentication tag rejects any modified byte |
| Partial write corrupts the store | Writes go to a temp file followed by an atomic rename; file mode is set to 0600 |

## Threat model and limitations

This is a learning and demonstration project, not a certified biometric product.

- **Covered:** printed photos, static images on a screen, template theft, template substitution.
- **Not covered:** 3D masks, deepfake video injected directly into the camera stream, a replay attacker who can respond to prompts in real time. Production systems combine active challenges with passive anti-spoofing models (texture, depth, rPPG) and ISO/IEC 30107-3 presentation attack testing.
- The default threshold (0.363) is the value suggested by the OpenCV model zoo. Calibrate it on data that matches your deployment using `scripts/evaluate_lfw.py`.
- Face recognition accuracy can differ across demographic groups. Evaluate on representative data before any real use.

## Installation

```bash
git clone https://github.com/mahdildarr/secure-face-verification.git
cd secure-face-verification
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[eval,dev]"
python scripts/download_models.py
```

## Usage

```bash
export FACEAUTH_PASSPHRASE="choose-a-strong-passphrase"

# enroll a user with one or more photos
faceauth enroll --user sule --image photos/sule_1.jpg --image photos/sule_2.jpg

# 1:1 verification (exit code 0 = accepted)
faceauth verify --user sule --image probe.jpg
# {"user": "sule", "score": 0.81, "threshold": 0.363, "accepted": true}

# 1:N identification
faceauth identify --image probe.jpg

# compare two images directly
faceauth compare a.jpg b.jpg

# webcam: liveness challenge, then verification
faceauth live --user sule
```

## Evaluation

```bash
# LFW pairs benchmark: EER, AUC, FRR at FAR = 0.1%, DET curve
python scripts/evaluate_lfw.py --subset test --target-far 0.001

# figures from your own photos (named <person>_<n>.jpg)
python scripts/demo_visual.py --images path/to/photos

# liveness state machine on simulated head-turn traces
python scripts/plot_liveness.py
```

Results are written to `results/` and `docs/`.

<!-- After running evaluate_lfw.py, paste the numbers from results/lfw_report.json here
| Metric | Value |
|---|---|
| EER | |
| AUC | |
| FRR @ FAR=0.1% | |
-->

## Tests

```bash
pytest
```

Face integration tests need two photos of one person and one of another person. Point `FACEAUTH_TEST_DIR` at a folder containing `person_a_1.jpg`, `person_a_2.jpg` and `person_b_1.jpg`. Test photos are not committed.

## Project structure

```
src/faceauth/
  pipeline.py    detection, alignment, embedding
  liveness.py    yaw estimation and challenge state machine
  templates.py   encrypted template store
  metrics.py     FAR / FRR / EER / AUC / DET
  cli.py         command line interface
  webcam.py      interactive live session
scripts/         model download, LFW benchmark, figures
tests/           unit and integration tests
docs/            figures used in this README
```

## References

- Wu, W., Peng, H., Yu, S. *YuNet: A Tiny Millisecond-level Face Detector.* Machine Intelligence Research, 2023.
- Zhong, Y. et al. *SFace: Sigmoid-Constrained Hypersphere Loss for Robust Face Recognition.* IEEE TIP, 2021.
- Huang, G. B. et al. *Labeled Faces in the Wild.* UMass Amherst Technical Report 07-49, 2007.
- ISO/IEC 19795-1 (biometric performance testing) and ISO/IEC 30107-3 (presentation attack detection).

## License

MIT
