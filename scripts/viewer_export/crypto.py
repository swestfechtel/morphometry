"""Password-based encryption for the static NaKo viewer export.

The scheme is chosen so a browser can decrypt it with WebCrypto alone: PBKDF2-HMAC-SHA-256 derives a
256-bit key from the password, AES-256-GCM encrypts with a fresh 12-byte IV, and the blob is
``base64(iv || ciphertext || tag)``. The additional authenticated data (AAD) binds a blob to its
purpose (e.g. its case id), so blobs cannot be swapped between slots.
"""
import base64
import hashlib
import os

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

#: PBKDF2 iteration count used by the export and the viewer.
ITERATIONS = 600_000

#: Known plaintext encrypted into the export so the viewer can verify a password cheaply.
CHECK_PLAINTEXT = b'nako-viewer-v1'

_IV_BYTES = 12


def derive_key(password: str, salt: bytes, iterations: int = ITERATIONS) -> bytes:
    """Derive a 256-bit AES key from a password with PBKDF2-HMAC-SHA-256.

    :param password: The password (UTF-8 encoded).
    :param salt: Random salt, stored in the clear next to the data.
    :param iterations: PBKDF2 iteration count; must match what the viewer uses.
    :return: The 32-byte key.
    """
    return hashlib.pbkdf2_hmac('sha256', password.encode('utf-8'), salt, iterations, dklen=32)


def encrypt(key: bytes, plaintext: bytes, aad: str) -> str:
    """Encrypt with AES-256-GCM under a fresh random 12-byte IV.

    :param key: 32-byte key from :func:`derive_key`.
    :param plaintext: Bytes to encrypt.
    :param aad: Additional authenticated data (UTF-8 encoded); must be passed again to decrypt.
    :return: ``base64(iv || ciphertext+tag)``.
    """
    iv = os.urandom(_IV_BYTES)
    ct = AESGCM(key).encrypt(iv, plaintext, aad.encode('utf-8'))
    return base64.b64encode(iv + ct).decode('ascii')


def decrypt(key: bytes, blob: str, aad: str) -> bytes:
    """Decrypt a blob produced by :func:`encrypt` (used by tests and the export's self-check).

    :param key: 32-byte key from :func:`derive_key`.
    :param blob: ``base64(iv || ciphertext+tag)``.
    :param aad: The AAD the blob was encrypted with.
    :return: The plaintext.
    :raises cryptography.exceptions.InvalidTag: On a wrong key, wrong AAD or tampered blob.
    """
    raw = base64.b64decode(blob)
    return AESGCM(key).decrypt(raw[:_IV_BYTES], raw[_IV_BYTES:], aad.encode('utf-8'))
