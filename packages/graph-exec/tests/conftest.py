"""A limit for every test: an engine that hangs must not hang the suite."""

from __future__ import annotations

import signal

import pytest

LIMIT_S = 60


@pytest.fixture(autouse=True)
def time_limit():
    def over(number, frame):
        raise TimeoutError(f"the test took over {LIMIT_S} s")

    before = signal.signal(signal.SIGALRM, over)
    signal.setitimer(signal.ITIMER_REAL, LIMIT_S)
    yield
    signal.setitimer(signal.ITIMER_REAL, 0)
    signal.signal(signal.SIGALRM, before)
