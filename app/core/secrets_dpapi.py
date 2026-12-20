"""Windows DPAPI-backed secret storage (CryptProtectData / CryptUnprotectData via ctypes)."""

from __future__ import annotations

import base64
import ctypes
from ctypes import wintypes
from datetime import datetime
from typing import List, Optional

from app.storage import WorkbenchDB


class _DATA_BLOB(ctypes.Structure):
    _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_char))]


def _dpapi_protect(data: bytes) -> bytes:
    crypt32 = ctypes.windll.crypt32
    kernel32 = ctypes.windll.kernel32
    in_buf = ctypes.create_string_buffer(data, len(data))
    in_blob = _DATA_BLOB(len(data), ctypes.cast(in_buf, ctypes.POINTER(ctypes.c_char)))
    out_blob = _DATA_BLOB()
    if not crypt32.CryptProtectData(ctypes.byref(in_blob), "AIWorkbenchSecret", None, None, None, 0, ctypes.byref(out_blob)):
        raise OSError("Windows DPAPI CryptProtectData failed.")
    try:
        return ctypes.string_at(out_blob.pbData, out_blob.cbData)
    finally:
        kernel32.LocalFree(out_blob.pbData)


def _dpapi_unprotect(blob: bytes) -> bytes:
    crypt32 = ctypes.windll.crypt32
    kernel32 = ctypes.windll.kernel32
    in_buf = ctypes.create_string_buffer(blob, len(blob))
    in_blob = _DATA_BLOB(len(blob), ctypes.cast(in_buf, ctypes.POINTER(ctypes.c_char)))
    out_blob = _DATA_BLOB()
    if not crypt32.CryptUnprotectData(ctypes.byref(in_blob), None, None, None, None, 0, ctypes.byref(out_blob)):
        raise OSError("Windows DPAPI CryptUnprotectData failed (wrong user profile or tampered blob).")
    try:
        return ctypes.string_at(out_blob.pbData, out_blob.cbData)
    finally:
        kernel32.LocalFree(out_blob.pbData)


class DPAPISecretStore:
    """Stores encrypted secret blobs scoped to the current Windows user account."""

    def __init__(self, db: WorkbenchDB) -> None:
        self.db = db

    def set_secret(self, name: str, plaintext: str, description: str = "") -> None:
        if not name or not name.strip():
            raise ValueError("Secret name required.")
        enc = base64.b64encode(_dpapi_protect(plaintext.encode("utf-8"))).decode("ascii")
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self.db._connect() as conn:
            conn.execute(
                """INSERT INTO secret_refs(name, cipher_b64, backend, description, updated_at)
                   VALUES (?, ?, 'windows_dpapi', ?, ?)
                   ON CONFLICT(name) DO UPDATE SET
                       cipher_b64=excluded.cipher_b64, description=excluded.description, updated_at=excluded.updated_at""",
                (name.strip(), enc, description, ts),
            )
        self.db.log_audit("INFO", "secrets", f"Stored DPAPI-protected secret '{name.strip()}' (value redacted).")

    def get_secret(self, name: str) -> Optional[str]:
        with self.db._connect() as conn:
            row = conn.execute("SELECT cipher_b64 FROM secret_refs WHERE name=?", (name.strip(),)).fetchone()
        if not row:
            return None
        raw = base64.b64decode(row["cipher_b64"].encode("ascii"))
        return _dpapi_unprotect(raw).decode("utf-8")

    def list_secret_names(self) -> List[str]:
        with self.db._connect() as conn:
            rows = conn.execute("SELECT name FROM secret_refs ORDER BY name ASC").fetchall()
        return [str(r["name"]) for r in rows]

    def delete_secret(self, name: str) -> None:
        with self.db._connect() as conn:
            conn.execute("DELETE FROM secret_refs WHERE name=?", (name.strip(),))
        self.db.log_audit("WARNING", "secrets", f"Deleted secret reference '{name.strip()}'.")
