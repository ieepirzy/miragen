"""A native agent for tests, with plugins that are found as installed ones are.

A plugin made here lives in a directory with the metadata a package leaves when
it is installed. Nothing in miragen knows that this is a test.
"""

from __future__ import annotations

import shutil
import types
from pathlib import Path
from typing import Any

import yaml

from miragen.harness.native.api import API, Plugin, Registrar
from miragen.load import load_profile
from miragen.models import AgentProfile

INSTALLED = types.SimpleNamespace()  # what the entry points point at


def install(site: Path, name: str, plugin: Any, *, package: str | None = None) -> None:
    attribute = f"p{len(vars(INSTALLED))}"
    setattr(INSTALLED, attribute, plugin)
    info = site / f"{(package or name).replace('-', '_')}-1.0.dist-info"
    shutil.rmtree(info, ignore_errors=True)  # another version of it
    info.mkdir(parents=True)
    (info / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: {package or name}\nVersion: 1.0\n")
    (info / "entry_points.txt").write_text(
        f"[miragen.native]\n{name} = tests.native_fakes:INSTALLED.{attribute}\n")


class Agent:
    """One native agent."""

    def __init__(self, root: Path, monkeypatch: Any):
        self.root, self.site = root / "runs", root / "site"
        self.site.mkdir()
        monkeypatch.syspath_prepend(str(self.site))
        self.plugins: dict[str, Any] = {"scripted": {}}
        self.over: dict[str, Any] = {}
        self.native: dict[str, Any] = {}
        self.spec: dict[str, Any] = {}
        self.plugin("scripted", lambda r: r.model(lambda request: None), on=False)

    def plugin(self, plugin_name: str, register: Any, *, on: bool = True, **fields: Any) -> None:
        install(self.site, plugin_name, Plugin(**{
            "name": plugin_name, "api": API, "register": register, **fields}))
        if on:
            self.plugins[plugin_name] = {}

    def tool(self, fn: Any, *, name: str = "kit") -> None:
        self.plugin(name, lambda r: r.tool(fn))

    @property
    def document(self) -> dict[str, Any]:
        """The profile as its file has it."""
        return {"name": "n", "mode": "interactive", "triggers": [{"type": "http"}],
                "spec": {"model": "native:lab:scripted", "instructions": "Be brief.",
                         "native": {"plugins": self.plugins, **self.native}, **self.spec},
                **self.over}

    @property
    def profile(self) -> AgentProfile:
        return load_profile(self.root / "agent.yaml", source=yaml.safe_dump(self.document))

    def check(self) -> None:
        self.profile


def registering(*parts: Any) -> Any:
    """A `register` that adds (method, args, kwargs) one after the other."""
    def register(r: Registrar) -> None:
        for method, args, how in parts:
            getattr(r, method)(*args, **how)
    return register
