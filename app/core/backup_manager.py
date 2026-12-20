"""Optional encrypted backup & restore verification (PBKDF2-HMAC-SHA256 + Fernet AEAD)."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

from cryptography.fernet import Fernet, InvalidToken
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC

from app.config import (
    CONFIG_DIR,
    GENERATED_ROOT,
    LOGS_DIR,
    SKILLS_DIR,
    ensure_directories,
)

SALT_LEN = 16
KDF_ITERATIONS = 390_000
MAGIC = b"AIWBENC1"


def _derive_key(password: str, salt: bytes) -> bytes:
    kdf = PBKDF2HMAC(
        algorithm=hashes.SHA256(),
        length=32,
        salt=salt,
        iterations=KDF_ITERATIONS,
    )
    return base64.urlsafe_b64encode(kdf.derive(password.encode("utf-8")))


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def create_encrypted_backup(
    dest_dir: Path,
    password: str,
    include_generated: bool = False,
    include_logs: bool = True,
    db_online_backup_fn=None,
) -> Dict[str, Any]:
    """Create a PBKDF2+Fernet encrypted ZIP backup with per-file SHA-256 manifest."""
    if not password or len(password) < 6:
        raise ValueError("Backup passphrase must be at least 6 characters.")
    ensure_directories()
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)

    buf = io.BytesIO()
    manifest: Dict[str, str] = {}
    roots: List[tuple[str, Path]] = [
        ("Config", CONFIG_DIR),
        ("Skills", SKILLS_DIR),
    ]
    if include_logs:
        roots.append(("Logs", LOGS_DIR))
    if include_generated:
        roots.append(("Generated_Files", GENERATED_ROOT))

    # Optional clean SQLite snapshot
    temp_db_snap: Path | None = None
    if db_online_backup_fn:
        temp_db_snap = db_online_backup_fn("pre_enc_backup")

    try:
        with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            for prefix, root in roots:
                if not root.exists():
                    continue
                for fp in sorted(root.rglob("*")):
                    if not fp.is_file():
                        continue
                    if any(skip in fp.parts for skip in (".git", ".venv", "__pycache__", "node_modules")):
                        continue
                    if prefix == "Config" and fp.name.endswith(("-wal", "-shm")):
                        continue
                    if prefix == "Config" and fp.name == "workbench.sqlite" and temp_db_snap and temp_db_snap.exists():
                        data = temp_db_snap.read_bytes()
                    else:
                        data = fp.read_bytes()
                    arc = f"{prefix}/{fp.relative_to(root).as_posix()}"
                    zf.writestr(arc, data)
                    manifest[arc] = _sha256_bytes(data)
            zf.writestr("_manifest.json", json.dumps({"created_at": datetime.now().isoformat(), "files": manifest}, indent=2))
    finally:
        if temp_db_snap and temp_db_snap.exists():
            temp_db_snap.unlink(missing_ok=True)

    raw_zip = buf.getvalue()
    salt = os.urandom(SALT_LEN)
    fernet = Fernet(_derive_key(password, salt))
    token = fernet.encrypt(raw_zip)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = dest_dir / f"ai_workbench_backup_{ts}.aiwbenc"
    out_path.write_bytes(MAGIC + salt + token)
    return {
        "ok": True,
        "path": str(out_path),
        "files_count": len(manifest),
        "size_bytes": out_path.stat().st_size,
        "sha256": _sha256_bytes(out_path.read_bytes()),
    }


def verify_and_restore_backup(
    backup_path: Path,
    password: str,
    restore_dir: Path,
) -> Dict[str, Any]:
    """Decrypt backup, verify every file SHA-256 against manifest, and safely restore into restore_dir."""
    blob = Path(backup_path).read_bytes()
    if not blob.startswith(MAGIC):
        raise ValueError("Invalid backup file format (missing AIWBENC1 header).")
    salt = blob[len(MAGIC) : len(MAGIC) + SALT_LEN]
    token = blob[len(MAGIC) + SALT_LEN :]
    fernet = Fernet(_derive_key(password, salt))
    try:
        raw_zip = fernet.decrypt(token)
    except InvalidToken as exc:
        raise ValueError("Decryption failed: wrong passphrase or tampered backup file.") from exc

    restore_root = Path(restore_dir).resolve()
    restore_root.mkdir(parents=True, exist_ok=True)
    verified = 0
    with zipfile.ZipFile(io.BytesIO(raw_zip), mode="r") as zf:
        manifest = json.loads(zf.read("_manifest.json").decode("utf-8"))
        expected_files: Dict[str, str] = manifest.get("files") or {}
        for arc, expected_hash in expected_files.items():
            # Prevent zip-slip path traversal
            target = (restore_root / arc).resolve()
            target.relative_to(restore_root)
            data = zf.read(arc)
            if _sha256_bytes(data) != expected_hash:
                raise ValueError(f"Integrity check failed for '{arc}' (SHA-256 mismatch).")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            verified += 1
    return {
        "ok": True,
        "verified_files": verified,
        "restore_dir": str(restore_root),
        "created_at": manifest.get("created_at", ""),
    }
