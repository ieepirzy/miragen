import os

import pytest

import miragen.app as app_module
from miragen import broker
from miragen.harness import procs


@pytest.fixture(autouse=True)
def _reset_admission_state():
    """Admission state is module-global on purpose (one long-lived loop in
    production), but tests each run their own short-lived event loop — a
    background task killed with its loop never runs its release(), so the
    counter would leak across tests. Reset BEFORE each test."""
    app_module._active_runs = 0
    app_module._busy_instances.clear()
    # Set at the end of every lifespan, for the process that is exiting.
    procs.shutting_down = False
    yield


@pytest.fixture(autouse=True)
def _histories_of_its_own(monkeypatch, tmp_path_factory):
    """Every run of a named instance takes a lock file under HISTORIES_DIR: never under
    the real /agent. A test that wants another place still sets its own."""
    monkeypatch.setattr(app_module, "HISTORIES_DIR", tmp_path_factory.mktemp("agent") / "histories")


@pytest.fixture(autouse=True)
def _approval_queue_of_its_own(monkeypatch):
    """The process has one queue, and a request can stay in it on purpose."""
    monkeypatch.setattr(broker, "_broker", broker.ApprovalBroker())


@pytest.fixture(autouse=True)
def _reset_model_rates():
    """The model rates source is process-global (the lifespan configures
    it); no test inherits another's, and the log-once memory starts empty."""
    from miragen import model_rates

    model_rates.configure(None)
    model_rates._warned.clear()
    yield
    model_rates.configure(None)


@pytest.fixture(autouse=True)
def _restore_environ():
    """CLI and lifespan tests run the *_FILE secrets loader against the real
    os.environ. Restore it after each test so one test's resolved (or
    deleted) variables never reach the next one's subprocesses."""
    saved = dict(os.environ)
    yield
    if os.environ != saved:
        os.environ.clear()
        os.environ.update(saved)
