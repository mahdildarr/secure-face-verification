"""Encrypted storage for face templates.

A face embedding is biometric data: unlike a password it cannot be changed
once leaked. Templates are therefore never written to disk in plain form.

Design:
  - A master key is derived from a passphrase with scrypt (per-store random salt).
  - Each template is encrypted with AES-256-GCM using a fresh 96-bit nonce.
  - The user id is bound as associated data, so a ciphertext copied onto another
    user's record fails authentication instead of silently verifying.
  - Several samples per user are stored; verification uses the best match.
"""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path

import numpy as np
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.scrypt import Scrypt

from .pipeline import cosine_similarity

FORMAT_VERSION = 1
EMBEDDING_DTYPE = np.float32


class TemplateError(Exception):
    pass


def _b64e(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _b64d(text: str) -> bytes:
    return base64.b64decode(text.encode("ascii"))


def _derive_key(passphrase: str, salt: bytes) -> bytes:
    kdf = Scrypt(salt=salt, length=32, n=2**15, r=8, p=1)
    return kdf.derive(passphrase.encode("utf-8"))


class TemplateStore:
    def __init__(self, path: str | Path, passphrase: str) -> None:
        if not passphrase:
            raise ValueError("A passphrase is required")
        self.path = Path(path)
        if self.path.exists():
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if data.get("version") != FORMAT_VERSION:
                raise TemplateError(f"Unsupported store version: {data.get('version')}")
            self._salt = _b64d(data["salt"])
            self._users: dict[str, list[dict]] = data["users"]
        else:
            self._salt = os.urandom(16)
            self._users = {}
        self._aead = AESGCM(_derive_key(passphrase, self._salt))
        self._check_passphrase()

    def _check_passphrase(self) -> None:
        for user_id, records in self._users.items():
            if records:
                self._decrypt(user_id, records[0])
                return

    def _encrypt(self, user_id: str, embedding: np.ndarray) -> dict:
        nonce = os.urandom(12)
        plaintext = np.asarray(embedding, dtype=EMBEDDING_DTYPE).tobytes()
        ciphertext = self._aead.encrypt(nonce, plaintext, user_id.encode("utf-8"))
        return {"nonce": _b64e(nonce), "ct": _b64e(ciphertext)}

    def _decrypt(self, user_id: str, record: dict) -> np.ndarray:
        try:
            plaintext = self._aead.decrypt(
                _b64d(record["nonce"]), _b64d(record["ct"]), user_id.encode("utf-8")
            )
        except InvalidTag as exc:
            raise TemplateError("Wrong passphrase or tampered template") from exc
        return np.frombuffer(plaintext, dtype=EMBEDDING_DTYPE).copy()

    def enroll(self, user_id: str, embedding: np.ndarray, max_samples: int = 5) -> int:
        if not user_id:
            raise ValueError("user_id must not be empty")
        records = self._users.setdefault(user_id, [])
        records.append(self._encrypt(user_id, embedding))
        del records[:-max_samples]
        self.save()
        return len(records)

    def remove(self, user_id: str) -> bool:
        removed = self._users.pop(user_id, None) is not None
        if removed:
            self.save()
        return removed

    def users(self) -> list[str]:
        return sorted(self._users)

    def templates(self, user_id: str) -> list[np.ndarray]:
        if user_id not in self._users:
            raise KeyError(user_id)
        return [self._decrypt(user_id, r) for r in self._users[user_id]]

    def best_score(self, user_id: str, probe: np.ndarray) -> float:
        return max(cosine_similarity(t, probe) for t in self.templates(user_id))

    def identify(self, probe: np.ndarray) -> list[tuple[str, float]]:
        """Rank all enrolled users by similarity to the probe (1:N search)."""
        scores = [(uid, self.best_score(uid, probe)) for uid in self._users]
        return sorted(scores, key=lambda s: s[1], reverse=True)

    def save(self) -> None:
        payload = {"version": FORMAT_VERSION, "salt": _b64e(self._salt), "users": self._users}
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)
        try:
            os.chmod(self.path, 0o600)
        except OSError:
            pass
