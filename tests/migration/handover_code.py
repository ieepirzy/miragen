"""Drives the code of the handover the way its model is driven, on real directories.

``explore`` makes every request to every host in every order, with a crash before and
after each write, and shows what is on the disks as a state of the model. So the two can
be compared state by state.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from miragen.migration import bundle, disk, gate, grants, handover
from miragen.migration.errors import MigrationError, NotHere
from miragen.migration.requirements import Requirements
from miragen.migration.status import status
from miragen.migration.volume import Record, Volume
from tests.migration import handover_model as model
from tests.migration.handover_model import STRAY, Rules, State

NOW = datetime(2026, 1, 1, tzinfo=UTC)
NAME = "one"
PLACE = f"{NAME}.json"
_RUNS = b'{"records":[],"environments":{}}'


def suspend(volume: Volume, instance: str, migration_id: str) -> Record:
    return handover.suspend(volume, instance, migration_id, problems=list)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class Crash(BaseException):
    """The process dies here: nothing that catches errors sees it."""


class Os:
    """What ``disk`` calls. Before and after each change it may be the end."""

    def __init__(self) -> None:
        self.left: int | None = None  # how many of them until the crash

    def __getattr__(self, name: str) -> Any:
        return getattr(os, name)

    def _next(self) -> None:
        if self.left is not None:
            if self.left == 0:
                raise Crash
            self.left -= 1

    def fsync(self, _fd: int) -> None:
        self._next()

    def replace(self, *args: Any) -> None:
        self._next()
        os.replace(*args)

    def rename(self, *args: Any) -> None:
        self._next()
        os.rename(*args)


type Tree = dict[str, bytes | None]  # None: a directory


@dataclass(frozen=True)
class World:
    trees: tuple[Tree, ...]
    sent: dict[tuple, Any] = field(default_factory=dict)  # as the model writes it: the real one
    moves: int = 0
    imports: int = 0
    turns: int = 0
    top: int = 1
    done: tuple[int, ...] = ()
    older: int = 0
    strays: bool = False


@dataclass(frozen=True)
class Request:
    label: str
    act: Callable[[Volume], Any]
    about: Any = None  # the message, or whatever else changes what it does


type Outcome = tuple[str, Tree, Any]  # how it went, the disk after it, the answer


def real_record(tree: Tree) -> Record | None:
    raw = tree.get(f".migration/records/{NAME}.json")
    return Record.model_validate_json(raw) if raw is not None else None


def conversation(turns: tuple) -> bytes:
    return json.dumps(list(turns)).encode()


class Driver:
    def __init__(self, at: Path, rules: Rules, fake_os: Os) -> None:
        self.rules, self.os = rules, fake_os
        self.at = [at / name for name in model.NAMES[:len(rules.procs)]]
        self.holds: dict[str, tuple] = {}  # the sha256 of a conversation: the turns in it
        self.on_disk: list[Tree] = [{} for _ in self.at]
        # The same request on the same disk leads to the same. By identity: nothing here
        # changes a tree or a message, and each entry keeps its own alive.
        self._outcomes: dict[tuple, tuple[Any, Any, list[Outcome]]] = {}
        self._hosts: dict[int, tuple[Tree, tuple]] = {}
        for directory in self.at:
            directory.mkdir()

    def initial(self) -> World:
        first = {PLACE: conversation(()), f"{NAME}.runs.jsonl": b""}
        return World(tuple({**(first if h == 0 else {}), ".migration": None,
                            ".migration/runtime-id": f"{h + 1:032x}".encode()}
                           for h in range(len(self.at))))

    def volume(self, h: int, later: timedelta = timedelta()) -> Volume:
        return Volume(self.at[h], clock=lambda: NOW + later)

    # -- the disk ----------------------------------------------------------------------

    def put(self, h: int, tree: Tree) -> None:
        there, self.on_disk[h] = self.on_disk[h], tree
        for path in sorted(there, reverse=True):
            if path not in tree:
                at = self.at[h] / path
                at.rmdir() if there[path] is None else at.unlink()
        for path, data in tree.items():
            if data is None:
                if path not in there:
                    (self.at[h] / path).mkdir()
            elif there.get(path) != data:
                (self.at[h] / path).write_bytes(data)

    def take(self, h: int) -> Tree:
        tree: Tree = {}
        top = os.fspath(self.at[h])
        for root, dirs, files in os.walk(top):
            below = root[len(top) + 1:] + "/" if root != top else ""
            dirs[:] = sorted(name for name in dirs if name != "locks")
            tree.update({below + name: None for name in dirs})
            for name in files:
                with open(f"{root}/{name}", "rb") as file:
                    tree[below + name] = file.read()
        self.on_disk[h] = tree
        return tree

    # -- as the model writes it --------------------------------------------------------

    def state(self, world: World) -> tuple:
        hosts = tuple(self.host(h, tree) for h, tree in enumerate(world.trees))
        return (hosts, frozenset(world.sent), world.moves, world.imports, world.turns, world.top,
                world.done, world.older, world.strays)

    def host(self, h: int, tree: Tree) -> tuple:
        if id(tree) not in self._hosts:
            self._hosts[id(tree)] = (tree, self._host(h, tree))
        return self._hosts[id(tree)][1]

    def _host(self, h: int, tree: Tree) -> tuple:
        real = real_record(tree)
        strays = [data for path, data in tree.items() if data is not None
                  and path.startswith(f".migration/stray/{NAME}/") and path.endswith("/history.json")]
        assert len(strays) <= 1
        return (self.record(real), self.turns(tree.get(PLACE)),
                self.turns(tree.get(f".migration/kept/{NAME}/history.json")),
                self.turns(tree.get(f".migration/incoming/{NAME}/history.json")),
                self.turns(strays[0]) if strays else None,
                frozenset(map(self.receipt, self.receipts(h, tree))))

    def receipts(self, h: int, tree: Tree) -> list[grants.Signed]:
        """Those that this host signed."""
        found = [data for path, data in tree.items() if data is not None
                 and path.startswith(f".migration/receipts/{NAME}/") and path.endswith(".json")]
        signed = [grants.Signed.model_validate_json(data) for data in found]
        real = real_record(tree)
        if real is not None and real.receipt is not None:
            receipt = grants.unverified(real.receipt, grants.Receipt)
            if receipt.target_runtime_id == f"{h + 1:032x}":
                signed.append(real.receipt)
        return signed

    def turns(self, data: bytes | None) -> tuple | None:
        if data is None:
            return None
        turns = tuple(json.loads(data))
        self.holds[sha256(data)] = turns
        return turns

    def record(self, record: Record | None) -> model.Record | None:
        if record is None:
            return None
        shown: dict[str, Any] = {"state": record.state, "epoch": record.epoch,
                                 "offered": record.offered, "previous": self.record(record.previous)}
        if (move := record.move) is not None:
            shown["move"] = int(move.migration_id, 16)
            if move.exported is not None:
                shown["exported"] = self.holds[move.exported.files[bundle.HISTORY]]
            if move.grant is not None:
                shown["grant"] = self.grant(move.grant)[1:]
                shown["holds"] = shown["exported"]
        if (arrival := record.arrival) is not None:
            shown["incoming"] = (int(arrival.accepted.migration_id, 16),
                                 int(arrival.accepted.import_id, 16))
            shown["holds"] = self.holds[arrival.files[bundle.HISTORY]]
        return model.Record(**shown)

    @staticmethod
    def receipt(signed: grants.Signed) -> tuple:
        receipt = grants.unverified(signed, grants.Receipt)
        return (receipt.outcome, int(receipt.migration_id, 16), int(receipt.import_id, 16))

    @staticmethod
    def grant(signed: grants.Signed) -> tuple:
        grant = grants.unverified(signed, grants.Grant)
        return ("grant", int(grant.migration_id, 16), grant.epoch, int(grant.import_id, 16),
                int(grant.target_runtime_id, 16) - 1)

    def acceptance(self, accepted: grants.Acceptance, files: dict[str, str]) -> tuple:
        return ("accepted", int(accepted.migration_id, 16), accepted.epoch,
                int(accepted.import_id, 16), int(accepted.target_runtime_id, 16) - 1,
                self.holds[files[bundle.HISTORY]])

    # -- one request -------------------------------------------------------------------

    def after(self, world: World, h: int, request: Request) -> Iterator[tuple[str, World]]:
        """What it leads to: once when all goes well, and once for each place where the
        process can die. What the answer says is lost then."""
        tree = world.trees[h]
        key = (id(tree), request.label, id(request.about))
        if key not in self._outcomes:
            self._outcomes[key] = (tree, request.about, self._outcomes_of(h, tree, request))
        for said, new, answer in self._outcomes[key][2]:
            yield f"{model.NAMES[h]}: {request.label}{said}", self.seen(world, h, new, answer)

    def _outcomes_of(self, h: int, tree: Tree, request: Request) -> list[Outcome]:
        out: list[Outcome] = []
        writes, crashed = 0, True
        while crashed:
            self.put(h, tree)
            self.os.left, answer, said = writes, None, ""
            try:
                answer, crashed = request.act(self.volume(h)), False
            except Crash:
                said = f", dies at write {writes}"
            except MigrationError:
                crashed, said = False, ", refused"
            finally:
                self.os.left = None
            new = self.take(h)
            if new == tree:
                new = tree
            elif out and new == out[-1][1]:
                new = out[-1][1]
            if (new, answer) != (tree, None):
                out.append((said, new, answer))
            writes += 1
        return out

    def seen(self, world: World, h: int, tree: Tree, answer: Any) -> World:
        """The world with this on the host's disk, and with what it now shows as sent."""
        real, sent = real_record(tree), dict(world.sent)
        before, now = self.host(h, world.trees[h])[0], self.record(real)
        turns, done, strays, top = world.turns, world.done, world.strays, world.top
        if answer is not None and answer[0] == "bundle":
            sent[answer[:-1]] = answer[-1]
        elif answer is not None:
            turns, done = answer[1], (*done, answer[1])
        if any(path.startswith(f".migration/seen/{NAME}/") for path in tree):
            strays = False  # an operator has looked, also when the answer is lost
        sent |= {self.receipt(signed): signed for signed in self.receipts(h, tree)}
        numbers = [number for _, _, number in self.host(h, tree)[-1]]
        if real is not None and real.state == "handed_over":
            sent[self.grant(real.move.grant)] = real.move.grant
        if real is not None and real.arrival is not None:
            numbers.append(int(real.arrival.accepted.import_id, 16))
            if real.state == "prepared":
                sent[self.acceptance(real.arrival.accepted, real.arrival.files)] = real.arrival.accepted
        if now is not None and now.state == "active" and before is not None and (
                before.state in ("prepared", "handed_over")):
            top = now.epoch if 0 <= top < now.epoch else -1
        return replace(world, trees=(*world.trees[:h], tree, *world.trees[h + 1:]), sent=sent,
                       moves=max(world.moves, now.move if now is not None else 0), top=top,
                       imports=max(world.imports, *numbers, 0), turns=turns, done=done, strays=strays)

    # -- all requests ------------------------------------------------------------------

    def requests(self, world: World, h: int) -> Iterator[Request]:
        """Also those that make no sense: they have to be refused."""
        rules, record = self.rules, self.host(h, world.trees[h])[0]
        moves, imports = [f"{n:032x}" for n in range(1, world.moves + 1)], range(1, world.imports + 1)
        if world.trees[h].get(PLACE) is not None:
            if world.turns < rules.turns:
                number = world.turns + 1
                yield Request(f"turn {number}", lambda volume, number=number: self.turn(volume, number))
                yield Request(f"turn {number} after the suspend has run out",
                              lambda _, number=number: self.turn(self.volume(h, timedelta(hours=1)), number))
            if world.moves < rules.moves:
                new = f"{world.moves + 1:032x}"
                yield Request(f"suspend for move {new[-1]}", self.no_answer(suspend, new))
        elif record is not None:
            yield Request("turn without a conversation", self.no_turn)
        yield Request("start", self.start())
        yield Request("start a day later", self.start(timedelta(days=1, seconds=1)))
        for move in moves:
            yield Request(f"suspend again for move {move[-1]}", self.no_answer(suspend, move))
            yield Request(f"rollback of move {move[-1]}", self.no_answer(handover.roll_back, move))
            yield Request(f"export for move {move[-1]}",
                          lambda volume, move=move: self.export(volume, h, move))
        for number in imports:
            yield Request(f"discard import {number}", self.no_answer(handover.discard, f"{number:032x}"))
        steps = {"accepted": [handover.release], "grant": [handover.activate], "bundle": []}
        for message, real in world.sent.items():
            for step in steps.get(message[0], [handover.take_back, handover.delete_copy]):
                yield Request(f"{step.__name__} with {message}", self.no_answer(step, real), real)
            for number in range(1, min(world.imports + 1, rules.imports) + 1):
                if message[0] == "bundle":
                    yield Request(f"import {number} of {message}", lambda volume, real=real, n=number:
                                  self.nothing(handover.import_(volume, real, f"{n:032x}")), real)
        yield Request("an operator looks", lambda volume: self.looked(volume))

    def no_answer(self, step: Callable[..., Any], *args: Any) -> Callable[[Volume], None]:
        """What the other side needs is what this side shows from then on."""
        return lambda volume: self.nothing(step(volume, NAME, *args))

    @staticmethod
    def nothing(_answer: Any) -> None:
        pass

    def start(self, later: timedelta = timedelta()) -> Callable[[Volume], None]:
        return lambda volume: handover.recover(Volume(volume.histories, lambda: NOW + later))

    @staticmethod
    def looked(volume: Volume) -> None:
        if there := status(volume, NAME)["stray"]:
            handover.looked_at(volume, NAME, there)

    @staticmethod
    def turn(volume: Volume, number: int) -> tuple:
        leave = gate.enter(volume, NAME)
        place = volume.histories / PLACE
        place.write_bytes(conversation((*json.loads(place.read_bytes()), number)))
        leave()
        return "turn", number

    @staticmethod
    def no_turn(volume: Volume) -> None:
        """It would begin an empty conversation."""
        try:
            gate.enter(volume, NAME)()
        except NotHere:
            return
        raise AssertionError("a turn may run and there is no conversation")

    def export(self, volume: Volume, h: int, move: str) -> tuple:
        made: dict[str, Any] = {}

        def pack(record: Record) -> handover.Contents:
            made["record"], made["parts"] = record, {
                **{name: path.read_bytes() for name, path in (
                    (bundle.HISTORY, volume.histories / PLACE),
                    (bundle.SAVES, volume.histories / f"{NAME}.runs.jsonl")) if path.exists()}, bundle.RUNS: _RUNS}
            return handover.Contents([bundle.part(name, data) for name, data in made["parts"].items()],
                                     _REQUIREMENTS, None, [], [])

        manifest = handover.export(volume, NAME, move, pack)
        out = io.BytesIO()
        bundle.write(out, manifest, made["parts"])
        record = made["record"]
        return ("bundle", int(move, 16), record.offered, h,
                self.turns(made["parts"][bundle.HISTORY]),
                bundle.Bundle(io.BytesIO(out.getvalue()), bundle.bundle_id(manifest)))

    # -- what is not a request ---------------------------------------------------------

    def happens(self, world: World, h: int) -> Iterator[tuple[str, World]]:
        tree, name = world.trees[h], model.NAMES[h]
        record, files, aside, staged, *_ = self.host(h, tree)

        def changed(**now: Any) -> World:
            new = {**tree, **now.pop("files", {})}
            return replace(world, trees=(*world.trees[:h], new, *world.trees[h + 1:]), **now)

        if self.rules.records_get_lost and record is not None:
            new = {path: data for path, data in tree.items()
                   if path != f".migration/records/{NAME}.json"}
            yield f"{name}: the record is lost", replace(
                world, trees=(*world.trees[:h], new, *world.trees[h + 1:]))
        if world.older == self.rules.older:
            return
        if files is None and (record, aside, staged) != (None, None, None):
            yield f"{name}: an older miragen starts a conversation", changed(
                files={PLACE: conversation(STRAY)}, older=world.older + 1, strays=True)
        elif (files not in (None, STRAY) and record is not None and record.state == "suspended"
              and world.turns < self.rules.turns):
            number = world.turns + 1
            yield f"{name}: an older miragen goes on, turn {number}", changed(
                files={PLACE: conversation((*files, number))}, older=world.older + 1, turns=number,
                done=(*world.done, number))


_REQUIREMENTS = Requirements(harness="h", format="f", model=None, compared={}, noted={},
                             own_triggers=0, tools={}, approval_handler="", bindings=[],
                             filled_in={}, run_fields=[])


@dataclass
class Explored:
    states: dict[tuple, tuple[World, tuple | None, str]] = field(default_factory=dict)
    ways: dict[tuple, set[tuple]] = field(default_factory=dict)

    def way(self, state: tuple) -> list[str]:
        steps = []
        while (found := self.states[state])[1] is not None:
            steps.append(found[2])
            state = found[1]
        return steps[::-1]


def explore(at: Path, rules: Rules, fake_os: Os,
            each: Callable[[Driver, World, tuple], None] = lambda *_: None) -> Explored:
    driver, out = Driver(at, rules, fake_os), Explored()
    world = driver.initial()
    start = driver.state(world)
    out.states[start] = (world, None, "")
    queue = [start]
    while queue:
        state = queue.pop(0)
        world = out.states[state][0]
        each(driver, world, state)
        following = out.ways[state] = set()
        for h in range(len(world.trees)):
            steps = [driver.after(world, h, request) for request in driver.requests(world, h)]
            for label, new in [*(one for step in steps for one in step), *driver.happens(world, h)]:
                shown = driver.state(new)
                following.add(shown)
                if shown not in out.states:
                    out.states[shown] = (new, state, label)
                    queue.append(shown)
    return out


def of_model(rules: Rules) -> set[tuple]:
    """Every state of the model, without its processes, and with what each side shows
    when it is asked counted as sent."""
    return {_without_processes(state, rules) for state in model.explore(rules).every}


def _without_processes(state: State, rules: Rules) -> tuple:
    held = {message for h in range(len(state.hosts))
            for message in model.Process(state, h, 0, rules).held()}
    return (tuple((host.record, host.files, host.aside, host.staged, host.stray, host.receipts)
                  for host in state.hosts), state.sent | held, state.moves, state.imports,
            state.turns, state.top, state.done, state.older, state.strays)


def use(monkeypatch: Any) -> Os:
    fake = Os()
    monkeypatch.setattr(disk, "os", fake)
    # It changes nothing. test_handover.py has what it is for.
    monkeypatch.setattr(Volume, "sync", lambda *_: None)
    return fake
