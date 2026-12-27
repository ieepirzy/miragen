"""A native agent for tests: plugins that are found as installed ones are, and
a model that plays a script.

A plugin made here lives in a directory with the metadata a package leaves when
it is installed. Nothing in miragen knows that this is a test.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import types
from pathlib import Path
from typing import Any

import yaml

from miragen.factory import register_approval_handler
from miragen.harness import build_model_harness, check_profile
from miragen.harness.base import HarnessResult, HarnessTurn
from miragen.harness.native.api import (
    API, CallUsage, ModelReply, ModelRequest, Plugin, Registrar, ToolCall,
)
from miragen.load import load_profile
from miragen.models import AgentProfile, ApprovalResponse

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


def call(name: str, call_id: str = "c1", /, **args: Any) -> ToolCall:
    return ToolCall(id=call_id, name=name, args=args)


def reply(text: str = "", *calls: ToolCall, tokens: int = 100, **over: Any) -> ModelReply:
    return ModelReply(text=text, calls=calls, usage=CallUsage(input_tokens=tokens, output_tokens=5),
                      **over)


class Agent:
    """One native agent. `script` is what the model does, request by request: a
    reply, an exception, or a function of the request that gives one."""

    def __init__(self, root: Path, monkeypatch: Any):
        self.root, self.site = root / "runs", root / "site"
        self.site.mkdir()
        monkeypatch.syspath_prepend(str(self.site))
        self.script: list[Any] = []
        self.requests: list[ModelRequest] = []
        self.plugins: dict[str, Any] = {"scripted": {}}
        self.over: dict[str, Any] = {}
        self.native: dict[str, Any] = {}
        self.spec: dict[str, Any] = {}
        self.tools: list[Any] = []
        self.ran: list[Any] = []  # for tools to say that they ran
        self._harness: Any = None
        self._runs = 0
        self.plugin("scripted", lambda r: r.model(self._play), on=False)

    async def _play(self, request: ModelRequest) -> ModelReply:
        self.requests.append(request)
        assert self.script, "the model was asked more often than the script has replies"
        said = self.script.pop(0)
        if callable(said):
            said = said(request)
            if asyncio.iscoroutine(said):
                said = await said
        if isinstance(said, BaseException):
            raise said
        return said

    def plugin(self, plugin_name: str, register: Any, *, on: bool = True, **fields: Any) -> None:
        install(self.site, plugin_name, Plugin(**{
            "name": plugin_name, "api": API, "register": register, **fields}))
        if on:
            self.plugins[plugin_name] = {}

    def hook(self, event: str, fn: Any, *, name: str = "guard", kind: str = "observe",
             **how: Any) -> None:
        how["kind"] = kind
        self.plugin(name, lambda r: r.hook(event, fn, **how))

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
        check_profile(self.profile, self.root)

    @property
    def harness(self) -> Any:
        if self._harness is None:
            self._harness, self.gateway = build_model_harness(
                self.profile, runs_root=self.root, runtime_tools=self.tools)
        return self._harness

    def restart(self) -> None:
        """Another process, as far as the session can tell."""
        self._harness = None

    def turn(self, prompt: str = "go", **over: Any) -> HarnessTurn:
        self._runs += 1
        return HarnessTurn(**{"prompt": prompt, "instance": "a", "use_history": True,
                              "run_id": f"r{self._runs}", **over})

    async def run(self, *script: Any, turn: HarnessTurn | None = None) -> HarnessResult:
        self.script = [*script]
        return await self.harness.run(turn or self.turn())

    # ── what is left of it ───────────────────────────────────────────────
    @property
    def folder(self) -> Path:
        return self.root / "harness" / "native" / "sessions" / "a"

    def lines(self, *kinds: str) -> list[dict[str, Any]]:
        path = sorted(self.folder.glob("log-*.jsonl"))[-1]
        return [r for r in map(json.loads, path.read_text().splitlines())
                if not kinds or r["k"] in kinds]

    def sent(self, at: int = -1) -> list[str]:
        """The texts of a request, in order."""
        return [m.text for m in self.requests[at].messages]


class Approver:
    """Answers approvals the way a test says, and remembers the questions."""

    def __init__(self, answer: Any = True):
        self.answer, self.asked = answer, []
        register_approval_handler(self)

    async def __call__(self, request: Any) -> ApprovalResponse:
        self.asked.append(request)
        answer = self.answer(request) if callable(self.answer) else self.answer
        if asyncio.iscoroutine(answer):
            answer = await answer
        return answer if isinstance(answer, ApprovalResponse) else ApprovalResponse(
            approved=answer, prompt=None)


def registering(*parts: Any) -> Any:
    """A `register` that adds (method, args, kwargs) one after the other."""
    def register(r: Registrar) -> None:
        for method, args, how in parts:
            getattr(r, method)(*args, **how)
    return register
