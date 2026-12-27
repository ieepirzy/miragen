"""What a turn used, request by request, as one RunUsage."""

from __future__ import annotations

from collections.abc import Sequence

from miragen.models import CallUsage, RunUsage


def usage_of(requests: Sequence[CallUsage]) -> RunUsage | None:
    if not requests:
        return None

    def total(name: str) -> int | None:
        known = [v for u in requests if (v := getattr(u, name)) is not None]
        return sum(known) if known else None
    return RunUsage(requests=len(requests), calls=list(requests),
                    context_tokens=requests[-1].input_tokens, **{n: total(n) for n in (
                        "input_tokens", "output_tokens", "cached_input_tokens",
                        "cache_write_tokens", "cache_write_1h_tokens")})
