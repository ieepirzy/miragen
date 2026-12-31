"""What the two sides of a move say to each other, and how one checks the other.

The grant is the only thing that can start an instance at its target. Its key is made
at the source for one move and deleted when the grant is signed. A receipt is signed
with a key that the target made for one import; it signs one of the two outcomes.
"""

from __future__ import annotations

from typing import Annotated, Literal

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from miragen.migration.errors import CannotCarry
from miragen.models import INSTANCE_NAME_PATTERN

type Id = Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")]
type Hex64 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]  # a sha256 or a key


class Strict(BaseModel):
    # A field that this version does not know may be one that forbids something.
    model_config = ConfigDict(extra="forbid", frozen=True)


class _Import(Strict):
    """Which import of which bundle, of which move of which instance, to which runtime."""

    instance: str = Field(pattern=INSTANCE_NAME_PATTERN)
    uid: Id
    epoch: int = Field(ge=2)  # the one that the target gets
    migration_id: Id
    import_id: Id
    target_runtime_id: Id
    bundle_id: Hex64

    def names(self) -> dict[str, str | int]:
        return self.model_dump(include=set(_Import.model_fields))


class Acceptance(_Import):
    """The target has everything and waits for the grant."""

    receipt_key: Hex64  # public


class Grant(_Import):
    type: Literal["miragen/instance-grant/v1"] = "miragen/instance-grant/v1"


class Receipt(_Import):
    type: Literal["miragen/instance-receipt/v1"] = "miragen/instance-receipt/v1"
    # `dead`: this import was discarded, and its grant can never be used any more.
    outcome: Literal["active", "dead"]


class Signed(Strict):
    payload: str = Field(max_length=4096)
    signature: str = Field(pattern=r"^[0-9a-f]{128}$")


def new_key() -> tuple[str, str]:
    """Private and public."""
    key = Ed25519PrivateKey.generate()
    return key.private_bytes_raw().hex(), key.public_key().public_bytes_raw().hex()


def sign(message: Grant | Receipt, private: str) -> Signed:
    payload = message.model_dump_json()
    key = Ed25519PrivateKey.from_private_bytes(bytes.fromhex(private))
    return Signed(payload=payload, signature=key.sign(payload.encode()).hex())


def verified[M: (Grant, Receipt)](signed: Signed, public: str, kind: type[M]) -> M:
    try:
        key = Ed25519PublicKey.from_public_bytes(bytes.fromhex(public))
        key.verify(bytes.fromhex(signed.signature), signed.payload.encode())
    except (InvalidSignature, ValueError):
        raise CannotCarry(f"this {kind.__name__.lower()} was signed by somebody else") from None
    return unverified(signed, kind)


def unverified[M: (Grant, Receipt)](signed: Signed, kind: type[M]) -> M:
    """For finding out what it is about. It proves nothing."""
    try:
        return kind.model_validate_json(signed.payload)
    except ValidationError:
        raise CannotCarry(f"this is not a {kind.__name__.lower()}") from None
