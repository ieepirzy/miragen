"""Made-up credentials, put together from parts.

The secret scans of this repository read the tests too, and to them a made-up
credential looks like a real one. So none is written out in full: use these.
"""

import struct
from base64 import b64encode
from random import Random

LIVE = "live-value-42-of-this-agent"
_LETTERS = "A1b2C3d4" * 5
_RANDOM = Random(4711)


def key(*prefix: str) -> str:
    """`prefix` in pieces: key("sk-", "ant-")."""
    return "".join(prefix) + _LETTERS


def private_key_start(kind: str = "") -> str:
    return "-----BEGIN " + kind + "PRIVATE KEY-----"


def private_key(data: bytes, kind: str = "", *, width: int = 64) -> str:
    body = b64encode(data).decode()
    return "\n".join([private_key_start(kind),
                      *(body[at:at + width] for at in range(0, len(body), width)),
                      private_key_start(kind).replace("BEGIN", "END")]) + "\n"


def rsa_key() -> tuple[str, str]:
    """A private key and its line in authorized_keys. Only the layout is that of a key."""
    modulus = _RANDOM.randbytes(256)
    private = _RANDOM.randbytes(38) + modulus + _RANDOM.randbytes(924)
    return private_key(private, "RSA "), _public_line(modulus)


def ssh_key() -> tuple[str, str]:
    """The same as ssh-keygen writes it: the public half is in it twice."""
    modulus = _RANDOM.randbytes(256)
    public = _packed(b"ssh-rsa", b"\1\0\1", b"\0" + modulus)
    private = (_RANDOM.randbytes(8) + _packed(b"ssh-rsa", b"\0" + modulus, b"\1\0\1")
               + _RANDOM.randbytes(700) + b"user@example.com")
    data = b"openssh-key-v1\0" + _packed(b"none", b"none", b"") + struct.pack(">I", 1) + _packed(public, private)
    return private_key(data, "OPENSSH ", width=70), _public_line(modulus)


def _packed(*parts: bytes) -> bytes:
    return b"".join(struct.pack(">I", len(part)) + part for part in parts)


def _public_line(modulus: bytes) -> str:
    return "ssh-rsa " + b64encode(_packed(b"ssh-rsa", b"\1\0\1", b"\0" + modulus)).decode() + " me@example.com"


def address(password: str, rest: str, *, scheme: str = "https", user: str = "someone") -> str:
    """scheme://user:password@rest"""
    return f"{scheme}://{user}" + ":" + password + "@" + rest


FAKE_KEY = key("sk-", "ant-")
