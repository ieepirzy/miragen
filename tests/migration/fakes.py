"""Made-up credentials, put together from parts.

The secret scans of this repository read the tests too, and to them a made-up
credential looks like a real one. So none is written out in full: use these.
"""

LIVE = "live-value-42-of-this-agent"
_LETTERS = "A1b2C3d4" * 5


def key(*prefix: str) -> str:
    """`prefix` in pieces: key("sk-", "ant-")."""
    return "".join(prefix) + _LETTERS


def private_key_start(kind: str = "") -> str:
    return "-----BEGIN " + kind + "PRIVATE KEY-----"


def address(password: str, rest: str, *, scheme: str = "https", user: str = "someone") -> str:
    """scheme://user:password@rest"""
    return f"{scheme}://{user}" + ":" + password + "@" + rest


FAKE_KEY = key("sk-", "ant-")
