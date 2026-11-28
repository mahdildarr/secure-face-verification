"""Command line interface.

  faceauth enroll  --user alice --image a1.jpg [--image a2.jpg ...]
  faceauth verify  --user alice --image probe.jpg
  faceauth identify --image probe.jpg
  faceauth compare img1.jpg img2.jpg
  faceauth live    --user alice          (webcam: liveness challenge + verify)

The template store passphrase is read from FACEAUTH_PASSPHRASE or prompted.
"""

from __future__ import annotations

import argparse
import getpass
import json
import os
import sys

from .pipeline import FacePipeline, cosine_similarity, load_image
from .templates import TemplateError, TemplateStore

# Cosine threshold for SFace suggested by the OpenCV model zoo. Re-calibrate it
# on your own data with scripts/evaluate_lfw.py before relying on it.
DEFAULT_THRESHOLD = 0.363


def _passphrase() -> str:
    value = os.environ.get("FACEAUTH_PASSPHRASE")
    return value if value else getpass.getpass("Template store passphrase: ")


def _store(args) -> TemplateStore:
    return TemplateStore(args.store, _passphrase())


def cmd_enroll(args) -> int:
    pipe = FacePipeline(args.models)
    store = _store(args)
    for path in args.image:
        count = store.enroll(args.user, pipe.embed_image(load_image(path)))
        print(f"enrolled {path} -> {args.user} ({count} sample(s))")
    return 0


def cmd_verify(args) -> int:
    pipe = FacePipeline(args.models)
    store = _store(args)
    score = store.best_score(args.user, pipe.embed_image(load_image(args.image)))
    accepted = score >= args.threshold
    print(json.dumps({"user": args.user, "score": round(score, 4), "threshold": args.threshold, "accepted": accepted}))
    return 0 if accepted else 1


def cmd_identify(args) -> int:
    pipe = FacePipeline(args.models)
    store = _store(args)
    ranking = store.identify(pipe.embed_image(load_image(args.image)))
    for user, score in ranking[: args.top]:
        mark = "match" if score >= args.threshold else "-"
        print(f"{user:20s} {score:.4f} {mark}")
    return 0


def cmd_compare(args) -> int:
    pipe = FacePipeline(args.models)
    a = pipe.embed_image(load_image(args.first))
    b = pipe.embed_image(load_image(args.second))
    score = cosine_similarity(a, b)
    print(json.dumps({"score": round(score, 4), "same_person": score >= args.threshold}))
    return 0


def cmd_live(args) -> int:
    from .webcam import run_live_session

    pipe = FacePipeline(args.models)
    store = _store(args)
    return run_live_session(pipe, store, args.user, args.threshold, camera=args.camera)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="faceauth", description=__doc__.splitlines()[0])
    parser.add_argument("--models", default=None, help="directory containing the ONNX models")
    parser.add_argument("--store", default="templates.json", help="encrypted template store")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("enroll")
    p.add_argument("--user", required=True)
    p.add_argument("--image", required=True, action="append")
    p.set_defaults(func=cmd_enroll)

    p = sub.add_parser("verify")
    p.add_argument("--user", required=True)
    p.add_argument("--image", required=True)
    p.set_defaults(func=cmd_verify)

    p = sub.add_parser("identify")
    p.add_argument("--image", required=True)
    p.add_argument("--top", type=int, default=5)
    p.set_defaults(func=cmd_identify)

    p = sub.add_parser("compare")
    p.add_argument("first")
    p.add_argument("second")
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("live")
    p.add_argument("--user", required=True)
    p.add_argument("--camera", type=int, default=0)
    p.set_defaults(func=cmd_live)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.models is None:
        from .pipeline import DEFAULT_MODEL_DIR

        args.models = DEFAULT_MODEL_DIR
    try:
        return args.func(args)
    except (TemplateError, ValueError, KeyError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
