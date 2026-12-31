"""The real steps in every order, on two volumes, where the process can die before and after
each write: a turn, every request that somebody could still send, also late or twice, and
a start. What comes out is compared with the model of the rules (handover_model.py), and
the four questions that the model answers are asked of the code itself."""

from __future__ import annotations

import logging
from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from miragen.migration import gate
from miragen.migration.errors import NotHere

from .handover_code import (
    NAME,
    PLACE,
    STRAY,
    Driver,
    Explored,
    Request,
    World,
    explore,
    of_model,
    use,
)
from .handover_model import Rules

ONE_IMPORT = Rules(imports=1)
CASES = {
    "one import": ONE_IMPORT,
    "two imports": Rules(),
    "an older version in between": Rules(older=1, imports=1),
}


@dataclass
class Asked:
    """What the gate says in every state."""

    hosts: dict[int, tuple[object, bool]] = field(default_factory=dict)
    run: dict[tuple, int] = field(default_factory=dict)
    wrong: list[tuple[str, tuple]] = field(default_factory=list)

    def __call__(self, driver: Driver, world: World, state: tuple) -> None:
        may = [self.may_run(driver, h, tree) for h, tree in enumerate(world.trees)]
        self.run[state] = sum(may)
        if sum(may) > 1:
            self.wrong.append(("two run it at once", state))
        for h, tree in enumerate(world.trees):
            if may[h] and not set(world.done) <= set(driver.turns(tree[PLACE])):
                self.wrong.append(("it goes on without a finished turn", state))
        everywhere = [driver.turns(data) for tree in world.trees for path, data in tree.items()
                      if path == PLACE or path.endswith("/history.json")]
        if world.strays and STRAY not in everywhere:
            self.wrong.append(("a conversation is lost", state))
        if not any(set(world.done) <= set(turns) for turns in everywhere):
            self.wrong.append(("a finished turn is lost", state))
        if world.top < 0:
            self.wrong.append(("an epoch was given out twice", state))

    def may_run(self, driver: Driver, h: int, tree: dict) -> bool:
        if id(tree) not in self.hosts:
            driver.put(h, tree)
            try:
                gate.enter(driver.volume(h), NAME)()
                may = True
            except NotHere as told:
                assert "damaged" not in str(told) and "cannot tell" not in str(told)
                may = False
            if may and PLACE not in tree:  # then nothing here knows the name
                assert not [path for path, data in tree.items() if data is not None and NAME in path
                            and not path.startswith((".migration/receipts/", ".migration/seen/"))], tree.keys()
                may = False
            self.hosts[id(tree)] = (tree, may)
        return self.hosts[id(tree)][1]


def _way(explored: Explored, what: str, state: tuple) -> str:
    return "\n   ".join([what, *explored.way(state)])


@pytest.fixture
def explored(request, tmp_path: Path, monkeypatch) -> tuple[Explored, Asked]:
    logging.disable()
    asked = Asked()
    try:
        return explore(tmp_path, CASES[request.param], use(monkeypatch), asked), asked
    finally:
        logging.disable(logging.NOTSET)


@pytest.mark.parametrize("explored, name", [(name, name) for name in CASES], indirect=["explored"], ids=list(CASES))
def test_whatever_happens_one_side_goes_on_and_only_one(explored, name):
    found, asked = explored
    assert not asked.wrong, "\n".join(_way(found, *one) for one in asked.wrong[:3])

    before: dict[tuple, set[tuple]] = {}
    for state, following in found.ways.items():
        for new in following:
            before.setdefault(new, set()).add(state)
    good = {state for state, run in asked.run.items() if run}
    queue = deque(good)
    while queue:
        for state in before.get(queue.popleft(), set()) - good:
            good.add(state)
            queue.append(state)
    stuck = [state for state in found.states if state not in good]
    assert not stuck, _way(found, "nobody can ever run it again", stuck[0])

    # The model allows all of it, and so what it says of the rules holds for the code.
    unknown = found.states.keys() - of_model(CASES[name])
    assert not unknown, _way(found, "the model does not know this", next(iter(unknown)))
    assert len(found.states) > 90


def test_a_record_that_gets_lost_at_any_moment_lets_nobody_run_it_twice(tmp_path, monkeypatch):
    """Somebody deletes it. What lies beside it still stops the instance here, so it can need
    a person before it goes on. The model does not have all of these states."""
    logging.disable()
    asked = Asked()
    try:
        found = explore(tmp_path, Rules(records_get_lost=True, imports=1), use(monkeypatch), asked)
    finally:
        logging.disable(logging.NOTSET)
    assert not asked.wrong, "\n".join(_way(found, *one) for one in asked.wrong[:3])
    assert len(found.states) > 500


A, B = 0, 1
THERE_AND_BACK = Rules(moves=3, imports=4, turns=3)
WAY = [
    (A, "turn 1"),
    # There, and taken back,
    (A, "suspend for move 1"), (A, "export for move 1"), (B, "import 1 of ('bundle', 1,"),
    (A, "release with ('accepted', 1,"), (B, "discard import 1"), (A, "take_back with ('dead', 1, 1)"),
    # there again, and used there,
    (A, "suspend for move 2"), (A, "export for move 2"), (B, "import 2 of ('bundle', 2,"),
    (A, "release with ('accepted', 2,"), (B, "activate with ('grant', 2,"), (B, "turn 2"),
    (A, "delete_copy with ('active', 2, 2)"),
    # and home.
    (B, "suspend for move 3"), (B, "export for move 3"), (A, "import 3 of ('bundle', 3,"),
    (B, "release with ('accepted', 3,"), (A, "activate with ('grant', 3,"), (A, "turn 3"),
    (B, "delete_copy with ('active', 3, 3)"),
]


def _all_goes_well(driver: Driver, world: World, h: int, request: Request) -> World | None:
    """None: it is refused, or changes nothing."""
    ends = [new for label, new in driver.after(world, h, request) if not label.endswith((", refused",))
            and ", dies at write" not in label]
    return ends[-1] if ends else None


def _soon_goes_on(driver: Driver, asked: Asked, world: World) -> bool:
    """With at most three requests that go well."""
    worlds, seen = [world], set()
    for _ in range(4):
        following = []
        for one in worlds:
            state = driver.state(one)
            if state in seen:
                continue
            seen.add(state)
            if any(asked.may_run(driver, h, tree) for h, tree in enumerate(one.trees)):
                return True
            following += [new for h in (A, B) for request in driver.requests(one, h)
                          if (new := _all_goes_well(driver, one, h, request)) is not None]
        worlds = following
    return False


def _around(driver: Driver, world: World) -> Iterator[tuple[str, World]]:
    """Every request that somebody could send here, also a late one, and then a start."""
    for h in (A, B):
        for request in driver.requests(world, h):
            for label, new in driver.after(world, h, request):
                yield label, new
                for other in (A, B):
                    for then, started in driver.after(new, other, Request("start", driver.start())):
                        yield f"{label}; {then}", started


def test_there_and_back_again_with_every_request_and_every_crash_at_each_station(tmp_path, monkeypatch):
    logging.disable()
    try:
        driver, asked, stations, looked = Driver(tmp_path, THERE_AND_BACK, use(monkeypatch)), Asked(), [], set()
        world, died = driver.initial(), 0
        for h, step in WAY:
            stations.append(world)
            [request, *_] = [one for one in driver.requests(world, h) if one.label.startswith(step)]
            world = _all_goes_well(driver, world, h, request)
            assert world is not None, step
        for number, station in enumerate([*stations, world]):
            for label, new in _around(driver, station):
                died += ", dies at write" in label
                state = driver.state(new)
                if state in looked:
                    continue
                looked.add(state)
                asked(driver, new, state)
                said = f"after {[step for _, step in WAY[:number]]}: {label}"
                assert not asked.wrong, f"{asked.wrong[0][0]} {said}"
                assert _soon_goes_on(driver, asked, new), f"nobody can go on {said}"
    finally:
        logging.disable(logging.NOTSET)
    assert driver.turns(world.trees[A][PLACE]) == (1, 2, 3) and PLACE not in world.trees[B]
    assert len(looked) > 120 and died > 500, (len(looked), died)
