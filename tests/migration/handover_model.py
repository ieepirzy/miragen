"""A model of the handover in docs/design/instance-migration.md, small enough to try
every order of its steps.

A runtime ("host") has one volume and one or two processes. A message, once sent, may
arrive at any time, any number of times, or never. A process may die between any two
steps and start again. An older miragen, without any of this, may run in between. An
operator may roll back, discard or delete whenever the design allows it. ``explore`` visits every state this can lead to and answers four questions:

  S1  can two hosts run the instance at once
  S2  is there a state from which no host can ever run it again (hosts always come back)
  S3  can a finished turn be missing where the instance goes on, or a conversation be
      gone that nobody has looked at
  S4  can an epoch be given out twice, or go down

Each rule of the design is a field of ``Rules``. ``test_handover_model.py`` turns them
off one at a time and expects a violation.

The model allows more than the code will. Any host can open any bundle (real ones are
encrypted for one import), and an operator can roll back or discard at any moment (which
covers the deadlines). It knows one instance: that another one with the same name is
refused is for the tests of the code.

``python -m tests.migration.handover_model`` runs the large bounds, some minutes.
"""

from __future__ import annotations

import sys
from collections import deque
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any, NamedTuple

NAMES = "ABC"
STRAY = ("stray",)  # what an older miragen starts where it finds no conversation


@dataclass(frozen=True)
class Rules:
    procs: tuple[int, ...] = (1, 1)  # processes on each host's volume

    # The rules. True is what the design says.
    every_change_locked: bool = True  # not only a turn and a suspend hold the lock
    lock_before_read: bool = True  # a turn takes the lock, then reads the record
    import_holds_lock: bool = True  # from the claim to `prepared`
    aside_at_release: bool = True  # the source's conversation goes where no turn looks
    staged_until_active: bool = True  # and the target's stays there until the grant
    kept_never_overwritten: bool = True  # a stray conversation gets a place of its own
    unknown_refused: bool = True  # a conversation in .migration/ without a record: no turn
    acceptance_names_suspend: bool = True  # one of an earlier suspend does not count
    acceptance_names_bundle: bool = True  # nor one of a bundle that is out of date
    record_before_grant: bool = True  # `handed_over` is written, then the grant leaves
    one_grant: bool = True  # a second acceptance gets no second grant
    grant_names_import: bool = True  # and not only the move
    import_id_once: bool = True
    discard_marks_first: bool = True  # a discard sets the record back to `importing`
    files_before_record: bool = True  # then its files go, and the record after them
    dead_receipt: bool = True  # a discard leaves "import X is dead", for the source
    dead_before_record_goes: bool = True  # signed while the record can still say so
    receipts_kept: bool = True  # and kept when the import's record is gone
    shown_again: bool = True  # each side sends again, when asked, what it holds
    active_receipt: bool = True  # the old copy goes only after "import X is active"
    new_epoch_on_return: bool = True  # an instance taken back gets a new epoch
    # (host, process) of a version that knows no lock. The design forbids the overlap.
    lockless: frozenset[tuple[int, int]] = frozenset()

    # What may happen, and how often.
    records_get_lost: bool = False
    messages_get_lost: bool = False  # for good, and not only late
    older: int = 0  # an older miragen runs while the new one is stopped
    moves: int = 1
    imports: int = 2
    turns: int = 1


class Record(NamedTuple):
    state: str
    epoch: int
    offered: int  # the highest epoch this side has seen or offered
    move: int = 0
    exported: tuple | None = None  # the conversation in the last bundle
    grant: tuple | None = None  # (move, epoch, import, target)
    incoming: tuple | None = None  # (move, import)
    holds: tuple | None = None  # its conversation, since it was handed over or came in
    previous: Record | None = None


class Host(NamedTuple):
    record: Record | None
    files: tuple | None  # the conversation where a turn looks: the turns in it
    aside: tuple | None  # an old copy, in .migration/
    staged: tuple | None  # an arriving one, in .migration/
    lock: int | None  # the process that holds it
    procs: tuple[tuple, ...]
    stray: tuple | None = None  # not the instance's, until an operator has looked
    receipts: frozenset[tuple] = frozenset()  # those that this side signed


class State(NamedTuple):
    hosts: tuple[Host, ...]
    sent: frozenset[tuple]
    moves: int
    imports: int
    turns: int
    top: int  # the highest epoch that was ever active; -1 after S4 was broken
    done: tuple[int, ...]  # finished turns
    older: int = 0
    strays: bool = False  # there is one that no operator has looked at


IDLE = ("idle",)
DOWN = ("down",)
Step = tuple[str, State]


def initial(rules: Rules) -> State:
    return State(
        tuple(Host(None, () if h == 0 else None, None, None, None, (IDLE,) * n)
              for h, n in enumerate(rules.procs)),
        frozenset(), 0, 0, 0, 1, ())


def can_start(host: Host, rules: Rules) -> bool:
    if host.files is None:
        return False
    if host.record is not None:
        return host.record.state == "active"
    if host.aside is not None or host.staged is not None:
        return not rules.unknown_refused
    return host.files != STRAY  # that one is a new instance, where nobody knows this one


def running(host: Host) -> bool:
    return any(proc[:2] == ("turn", "run") for proc in host.procs)


class Process:
    """One process in one state, and what it can do next."""

    def __init__(self, state: State, h: int, p: int, rules: Rules) -> None:
        self.state, self.h, self.p, self.rules = state, h, p, rules
        self.host = state.hosts[h]
        self.rec = self.host.record
        self.proc = self.host.procs[p]
        self.locks = (h, p) not in rules.lockless
        self.tag = f"{NAMES[h]}{p + 1 if len(self.host.procs) > 1 else ''}: "

    def go(self, label: str, proc: tuple, *, unlock: bool = False, send: tuple | None = None,
           world: dict[str, Any] | None = None, **host: Any) -> Step:
        """The state after this step: ``host`` is what changes on this host."""
        if unlock and self.host.lock == self.p:
            host["lock"] = None
        procs = self.host.procs[:self.p] + (proc,) + self.host.procs[self.p + 1:]
        new = self.host._replace(procs=procs, **host)
        hosts = self.state.hosts[:self.h] + (new,) + self.state.hosts[self.h + 1:]
        sent = self.state.sent | {send} if send else self.state.sent
        return self.tag + label, self.state._replace(hosts=hosts, sent=sent, **(world or {}))

    def refuse(self, what: str) -> Step:
        return self.go(f"{what}: refused", IDLE, unlock=True)

    def activated(self, record: Record) -> dict[str, Any]:
        """For S4: this record makes the side active under its epoch."""
        top = self.state.top
        return {"top": record.epoch if 0 <= top < record.epoch else -1}

    def steps(self) -> Iterator[Step]:
        op = self.proc[0]
        if self.proc not in (IDLE, DOWN):
            yield self.go(f"process dies during {self.proc[:2]}", DOWN, unlock=True)
        if op == "idle":
            yield from self.idle()
        elif op == "down":
            yield self.go("process starts", ("recover", 0))
        else:
            yield from getattr(self, op)(*self.proc[1:])  # each is a method below

    # -- what a start repairs ----------------------------------------------------------

    def recover(self, _pc: int) -> Iterator[Step]:
        rec, host = self.rec, self.host
        if self.rules.every_change_locked and self.locks and host.lock not in (None, self.p):
            yield self.go("start leaves the locked instance alone", IDLE)
        elif rec is None or not self.locks:
            yield self.go("start: nothing to do", IDLE)
        elif self.rules.kept_never_overwritten and self.finds_stray():
            yield self.go("start gives a stray conversation a place of its own", ("recover", 0),
                          files=None, stray=host.files)
        elif rec.state == "importing":
            lock = self.p if self.rules.every_change_locked else host.lock
            yield self.go("start undoes the half import", ("undo", 0, rec), lock=lock)
        elif rec.state == "active" and host.aside is not None:
            yield self.go("start deletes the old copy", IDLE, aside=None)
        elif rec.state == "suspended" and host.files is None:
            yield self.go("start puts the conversation back", IDLE, files=host.aside, aside=None)
        elif rec.state == "handed_over" and host.files is not None and self.rules.aside_at_release:
            yield self.go("start puts the conversation aside", IDLE, files=None, aside=host.files)
        elif (rec.state == "prepared" and host.files is not None
              and self.rules.staged_until_active):
            yield self.go("start puts the conversation back on the stage", IDLE,
                          files=None, staged=host.files)
        else:
            yield self.go("start: nothing to do", IDLE)

    def finds_stray(self) -> bool:
        """Whether the conversation where a turn looks is one that an older version
        started, because this instance's own was out of sight."""
        rec, host = self.rec, self.host
        if host.files is None or rec.state == "active":
            return False
        if rec.state == "suspended":  # in place until release, also when it has grown
            return host.aside is not None
        return host.files != rec.holds

    # -- turns -------------------------------------------------------------------------

    def turn(self, pc: str, loaded: tuple | None = None) -> Iterator[Step]:
        files, state = self.host.files, self.state
        if pc == "check":  # holding the lock, or never locking at all
            if can_start(self.host, self.rules):
                yield self.go("turn: allowed, loads the conversation", ("turn", "run", files))
            else:
                yield self.refuse("turn")
        elif pc == "lock":  # the record was read before
            if self.host.lock is None:
                yield self.go("turn: takes the lock, loads the conversation",
                              ("turn", "run", files), lock=self.p)
        elif state.turns < self.rules.turns:
            number = state.turns + 1
            yield self.go(f"turn {number} ends and saves", IDLE, unlock=True,
                          files=(*(loaded or ()), number),
                          world={"turns": number, "done": (*state.done, number)})

    # -- the source --------------------------------------------------------------------

    def suspend(self, pc: int, rec: Record | None = None) -> Iterator[Step]:
        if self.state.moves >= self.rules.moves:
            yield self.refuse("suspend")
        elif pc == 0:
            if can_start(self.host, self.rules):
                yield self.go("suspend: reads active",
                              ("suspend", 1, self.rec or Record("active", 1, 1)))
            else:
                yield self.refuse("suspend")
        else:
            move = self.state.moves + 1
            new = Record("suspended", rec.epoch, rec.offered + 1, move)
            yield self.go(f"suspend: writes suspended (move {move})", IDLE, unlock=True,
                          record=new, world={"moves": move})

    def _back_in_place(self, op: str, *args: Any) -> Iterator[Step]:
        """After a crash in the middle of a release."""
        yield self.go("puts the conversation back", (op, 0, *args),
                      files=self.host.aside, aside=None)

    def export(self, pc: int, *read: Any) -> Iterator[Step]:
        rec, files = self.rec, self.host.files
        if pc == 0:
            if rec is None or rec.state != "suspended":
                yield self.refuse("export")
            elif files is None:
                yield from self._back_in_place("export")
            else:
                yield self.go("export: reads the files", ("export", 1, rec.move, files))
        elif pc == 1:
            move, files = read
            if rec is None or (rec.state, rec.move) != ("suspended", move):
                yield self.refuse("export")
            else:
                yield self.go("export: reads the record", ("export", 2, rec, files))
        elif pc == 2:
            rec, files = read
            yield self.go("export: writes the record", ("export", 3, rec, files), unlock=True,
                          record=rec._replace(exported=files))
        else:
            rec, files = read
            yield self.go(f"export: the bundle of move {rec.move} leaves", IDLE,
                          send=("bundle", rec.move, rec.offered, self.h, files))

    def release(self, pc: int, accepted: tuple, rec: Record | None = None) -> Iterator[Step]:
        grant, host = accepted[1:5], self.host
        if pc == 0:
            now = self.rec
            again = (now is not None and now.state == "handed_over"
                     and not self.rules.one_grant and now.grant[0] == grant[0])
            if now is not None and now.state == "handed_over" and now.grant == grant:
                yield self.go("release: the same grant again", IDLE, unlock=True,
                              send=("grant", *grant))
            elif again:
                yield self.go("release: reads handed_over", ("release", 1, accepted, now))
            elif now is None or now.state != "suspended" or not self.accepts(accepted):
                yield self.refuse("release")
            elif host.files is None:
                yield from self._back_in_place("release", accepted)
            elif self.rules.acceptance_names_bundle and host.files != accepted[5]:
                yield self.refuse("release")
            else:
                yield self.go("release: reads suspended", ("release", 1, accepted, now))
        elif pc == 1:
            if self.rules.aside_at_release and host.files is not None:
                yield self.go("release: conversation aside", ("release", 2, accepted, rec),
                              files=None, aside=host.files)
            else:
                yield self.go("release: conversation stays", ("release", 2, accepted, rec))
        elif (pc == 2) == self.rules.record_before_grant:
            holds = host.aside if self.rules.aside_at_release else host.files
            yield self.go(f"release: writes handed_over and the grant for import {grant[2]}",
                          ("release", 3, accepted) if pc == 2 else IDLE, unlock=True,
                          record=rec._replace(state="handed_over", grant=grant, holds=holds))
        else:
            yield self.go("release: the grant leaves",
                          ("release", 3, accepted, rec) if pc == 2 else IDLE, send=("grant", *grant))

    def accepts(self, accepted: tuple) -> bool:
        """Whether this acceptance is for the bundle that this suspend exported."""
        rec, rules = self.rec, self.rules
        return (rec.exported is not None
                and (rec.move == accepted[1] or not rules.acceptance_names_suspend)
                and (rec.exported == accepted[5] or not rules.acceptance_names_bundle))

    def rollback(self, pc: int, rec: Record | None = None) -> Iterator[Step]:
        if pc == 0:
            if self.rec is None or self.rec.state != "suspended":
                yield self.refuse("rollback")
            elif self.host.files is None:
                yield from self._back_in_place("rollback")
            else:
                yield self.go("rollback: reads suspended", ("rollback", 1, self.rec))
        else:
            yield self.go("rollback: writes active", IDLE, unlock=True,
                          record=Record("active", rec.epoch, rec.offered))

    def take_back(self, pc: int, dead: tuple, rec: Record | None = None) -> Iterator[Step]:
        host = self.host
        if pc == 0:
            if self._granted(dead):
                yield self.go("take back: reads handed_over", ("take_back", 1, dead, self.rec))
            else:
                yield self.refuse("take back")
        elif pc == 1:
            yield self.go("take back: conversation in place", ("take_back", 2, dead, rec),
                          files=host.aside if host.files is None else host.files, aside=None)
        else:
            epoch = rec.offered + 1 if self.rules.new_epoch_on_return else rec.epoch
            new = Record("active", epoch, max(epoch, rec.offered))
            yield self.go(f"take back: writes active, epoch {epoch}", IDLE, unlock=True,
                          record=new, world=self.activated(new))

    def delete(self, _pc: int) -> Iterator[Step]:
        """The old copy, at an operator's word. The record stays: it says "moved"."""
        yield self.go("delete the old copy", IDLE, unlock=True, files=None, aside=None)

    def _granted(self, receipt: tuple) -> bool:
        """Whether a receipt ("dead" or "active") is for the import this side released to."""
        rec = self.rec
        return (rec is not None and rec.state == "handed_over"
                and (rec.grant[0], rec.grant[2]) == receipt[1:])

    # -- the target --------------------------------------------------------------------

    def may_import(self, epoch: int) -> bool:
        rec, host = self.rec, self.host
        if rec is None:
            unknown = host.aside is not None or host.staged is not None
            return host.files is None and not (unknown and self.rules.unknown_refused)
        return rec.state == "handed_over" and rec.offered < epoch

    def import_(self, pc: int, bundle: tuple, rec: Record | None = None) -> Iterator[Step]:
        _, move, epoch, _, files = bundle
        now, short = self.rec, not self.rules.import_holds_lock
        if pc == 0:
            if self.is_here(bundle):
                yield self.go("import: the same bundle, the same acceptance", IDLE, unlock=True,
                              send=self.acceptance())
            elif self.state.imports < self.rules.imports and self.may_import(epoch):
                yield self.go(f"import of move {move}: may", ("import_", 1, bundle, now))
            else:
                yield self.refuse("import")
        elif pc == 1:
            if self.state.imports >= self.rules.imports:
                yield self.refuse("import")
                return
            count = self.state.imports + 1
            number = count if self.rules.import_id_once else move
            new = Record("importing", epoch, epoch, incoming=(move, number), holds=files,
                         previous=rec)
            yield self.go(f"import {number}: writes importing", ("import_", 2, bundle, new),
                          unlock=short, record=new, world={"imports": count})
        elif pc == 2:
            if self.host.files is not None and rec.previous is not None:
                yield self.go("import: the old copy aside", ("import_", 3, bundle, rec),
                              files=None, aside=self.host.files)
            else:
                yield self.go("import: no old copy in the way", ("import_", 3, bundle, rec))
        elif pc == 3:
            place = "staged" if self.rules.staged_until_active else "files"
            yield self.go("import: writes the conversation", ("import_", 4, bundle, rec),
                          **{place: files})
        elif pc == 4:
            if short and self.host.lock is not None:
                return
            got = self.host.staged if self.rules.staged_until_active else self.host.files
            if now == rec and got == files:
                yield self.go("import: compared, all there", ("import_", 5, bundle, rec),
                              lock=self.p if short else self.host.lock)
            else:
                yield self.go("import: failed", IDLE, unlock=True)
        elif pc == 5:
            yield self.go("import: writes prepared", ("import_", 6, bundle, rec), unlock=True,
                          record=rec._replace(state="prepared"))
        else:
            yield self.go("import: the acceptance leaves", IDLE, send=self.acceptance(rec))

    def is_here(self, bundle: tuple) -> bool:
        rec = self.rec
        return (rec is not None and rec.state == "prepared"
                and (rec.incoming[0], rec.holds) == (bundle[1], bundle[4]))

    def acceptance(self, rec: Record | None = None) -> tuple:
        rec = rec or self.rec
        return ("accepted", rec.incoming[0], rec.epoch, rec.incoming[1], self.h, rec.holds)

    def fits(self, grant: tuple) -> bool:
        """Whether the grant is for the import that is prepared here."""
        _, move, _, number, target = grant
        if self.rec is None or self.rec.state != "prepared":
            return False
        if not self.rules.grant_names_import:
            return self.rec.incoming[0] == move
        return self.rec.incoming == (move, number) and target == self.h

    def activate(self, pc: int, grant: tuple, rec: Record | None = None) -> Iterator[Step]:
        if pc == 0:
            if self.fits(grant):
                yield self.go("activate: reads prepared", ("activate", 1, grant, self.rec))
            else:
                yield self.refuse("activate")
        elif pc == 1:
            if self.host.staged is not None:
                yield self.go("activate: conversation in place", ("activate", 2, grant, rec),
                              files=self.host.staged, staged=None)
            else:
                yield self.go("activate: conversation is in place", ("activate", 2, grant, rec))
        elif pc == 2:
            new, receipt = Record("active", rec.epoch, rec.offered), ("active", *rec.incoming)
            yield self.go(f"activate: writes active, epoch {rec.epoch}", ("activate", 3, grant),
                          record=new, world=self.activated(new), send=receipt,
                          receipts=self.receipts(receipt))
        else:
            yield self.go("activate: old copy deleted", IDLE, unlock=True, aside=None)

    def discard(self, _pc: int) -> Iterator[Step]:
        if self.rec is None or self.rec.state not in ("prepared", "importing"):
            yield self.refuse("discard")
            return
        rec = (self.rec._replace(state="importing") if self.rules.discard_marks_first
               else self.rec)
        yield self.go("discard: begins", ("undo", 0, rec), record=rec)

    def receipts(self, new: tuple) -> frozenset[tuple]:
        return self.host.receipts | {new} if self.rules.receipts_kept else self.host.receipts

    def undo(self, pc: int, rec: Record) -> Iterator[Step]:
        """The rest of a discard, or what a start does with a half import."""
        order = ["files", "receipt", "record"]
        if not self.rules.files_before_record:
            order = ["receipt", "record", "files"]
        elif not self.rules.dead_before_record_goes:
            order = ["files", "record", "receipt"]
        what, last = order[pc], pc == 2
        after = IDLE if last else ("undo", pc + 1, rec)
        host = self.host
        if what == "files":
            # The old copy goes back where it was before this import.
            back = {"files": None}
            if rec.previous is not None and not self.rules.aside_at_release:
                back = {"files": host.aside, "aside": None} if host.aside is not None else {}
            yield self.go("undo: files", after, unlock=last, staged=None, **back)
        elif what == "receipt":
            dead = ("dead", *rec.incoming)
            if self.rules.dead_receipt:
                yield self.go(f"undo: signs 'import {rec.incoming[1]} is dead'", after, unlock=last,
                              send=dead, receipts=self.receipts(dead))
            else:
                yield self.go("undo: signs nothing", after, unlock=last)
        else:
            yield self.go("undo: record", after, unlock=last, record=rec.previous)

    # -- what may arrive next ----------------------------------------------------------

    def begin(self, label: str, proc: tuple, *, always: bool = False) -> Iterator[Step]:
        """A request arrives. ``always``: it took the lock in the first design too."""
        if not self.locks or not (always or self.rules.every_change_locked):
            yield self.go(label, proc)
        elif self.host.lock is None:
            yield self.go(label, proc, lock=self.p)

    def idle(self) -> Iterator[Step]:
        """Requests that would be refused at once are left out."""
        rec, state, rules, host = self.rec, self.state, self.rules, self.host
        at = rec.state if rec is not None else None
        if rules.shown_again:
            for message in self.held():
                if message not in state.sent:
                    yield self.go(f"asked again: {message[:3]}", IDLE, send=message)
        if host.stray is not None:  # everything else is refused meanwhile
            yield from self.begin("operator has looked at the stray conversation", ("looked", 0))
            return
        if at in ("importing", "prepared"):
            yield self.go("idle process restarts", DOWN)
        if state.turns < rules.turns and can_start(host, rules):
            if rules.lock_before_read:
                yield from self.begin("turn arrives", ("turn", "check"), always=True)
            else:
                yield self.go("turn: reads the record, allowed",
                              ("turn", "lock" if self.locks else "check"))
        if not self.locks:  # an older version, or the switch is off: it only runs turns
            return
        if can_start(host, rules) and state.moves < rules.moves:
            yield from self.begin("suspend arrives", ("suspend", 0), always=True)
        if at == "suspended":
            if ("bundle", rec.move, rec.offered, self.h, host.files) not in state.sent:
                yield from self.begin("export arrives", ("export", 0))
            yield from self.begin("rollback arrives", ("rollback", 0))
        for message in state.sent:
            yield from self.arrives(message, at)
        if at in ("prepared", "importing"):
            yield from self.begin("operator discards the import", ("discard", 0))
        if at == "handed_over" and (
                not rules.active_receipt or any(map(self._granted, self._sent("active")))):
            yield from self.begin("operator deletes the old copy", ("delete", 0))

    def looked(self, _pc: int) -> Iterator[Step]:
        yield self.go("the stray conversation is the operator's now", IDLE, unlock=True, stray=None,
                      world={"strays": False})

    def held(self) -> Iterator[tuple]:
        """What this side can show as often as it is asked."""
        if self.rec is not None and self.rec.state == "handed_over":
            yield ("grant", *self.rec.grant)
        if self.rec is not None and self.rec.state == "prepared":
            yield self.acceptance()
        yield from self.host.receipts

    def _sent(self, kind: str) -> list[tuple]:
        return [message for message in self.state.sent if message[0] == kind]

    def arrives(self, message: tuple, at: str | None) -> Iterator[Step]:
        rec, state, rules, kind = self.rec, self.state, self.rules, message[0]
        if kind == "accepted" and (
                at == "suspended" and self.accepts(message)
                or at == "handed_over" and rec.grant[0] == message[1]
                and (rec.grant == message[1:5] or not rules.one_grant)):
            if ("grant", *message[1:5]) not in state.sent:
                yield from self.begin(f"acceptance of import {message[3]} arrives",
                                      ("release", 0, message))
        elif kind == "bundle" and message[3] != self.h:
            _, move, epoch, _, _ = message
            same = self.is_here(message)
            if same and self.acceptance() in state.sent:
                return
            if same or state.imports < rules.imports and self.may_import(epoch):
                yield from self.begin(f"bundle of move {move} arrives", ("import_", 0, message))
        elif kind == "grant" and self.fits(message):
            yield from self.begin("grant arrives", ("activate", 0, message))
        elif kind == "dead" and self._granted(message):
            yield from self.begin(f"signed 'import {message[2]} is dead' arrives",
                                  ("take_back", 0, message))


def successors(state: State, rules: Rules) -> Iterator[Step]:
    for h, host in enumerate(state.hosts):
        for p in range(len(host.procs)):
            yield from Process(state, h, p, rules).steps()
        if rules.records_get_lost and host.record is not None and host.lock is None:
            hosts = tuple(x._replace(record=None) if i == h else x
                          for i, x in enumerate(state.hosts))
            yield f"{NAMES[h]}: the record is lost", state._replace(hosts=hosts)
        if state.older < rules.older and host.lock is None and set(host.procs) <= {IDLE, DOWN}:
            yield from _older(state, h, rules)
    if rules.messages_get_lost:
        for message in state.sent:
            yield f"lost for good: {message[:3]}", state._replace(sent=state.sent - {message})


def _older(state: State, h: int, rules: Rules) -> Iterator[Step]:
    """The new version is stopped, one without any of this gets a turn, and the new one
    comes back. The design forbids it in the middle of an activation or a take-back,
    when the conversation is in place and the record does not say `active` yet."""
    host, world = state.hosts[h], {"older": state.older + 1}
    known = (host.record, host.aside, host.staged) != (None, None, None)
    if host.files is None and known:
        host, world["strays"] = host._replace(files=STRAY), True
        label = "finds no conversation and starts one"
    elif (host.files is not None and host.record is not None and host.record.state == "suspended"
          and state.turns < rules.turns):
        number = state.turns + 1
        host = host._replace(files=(*host.files, number))
        world |= {"turns": number, "done": (*state.done, number)}
        label = f"goes on with the suspended conversation, turn {number}"
    else:
        return
    host = host._replace(procs=(DOWN,) * len(host.procs))
    yield (f"{NAMES[h]}: an older miragen {label}",
           state._replace(hosts=state.hosts[:h] + (host,) + state.hosts[h + 1:], **world))


# Steps that nothing else on the same volume can come between: a lone process reads and
# writes a record in one go, and so does a holder of a lock that everybody respects.
JOINED = {("suspend", 0), ("suspend", 1), ("export", 0), ("export", 1), ("export", 2),
          ("release", 0), ("release", 1), ("rollback", 0), ("rollback", 1), ("take_back", 0),
          ("take_back", 1), ("import_", 0), ("import_", 1), ("import_", 2), ("import_", 5),
          ("activate", 0), ("activate", 1), ("turn", "check"), ("discard", 0), ("recover", 0)}


def _joined(state: State, rules: Rules) -> tuple[int, int] | None:
    for h, host in enumerate(state.hosts):
        safe = rules.every_change_locked and not any(x == h for x, _ in rules.lockless)
        for p, proc in enumerate(host.procs):
            if proc[:2] in JOINED and (len(host.procs) == 1 or (safe and host.lock == p)):
                return h, p
    return None


def steps(state: State, rules: Rules) -> Iterator[Step]:
    """``successors``, with such steps joined to the one before."""
    for label, new in successors(state, rules):
        while (at := _joined(new, rules)) is not None:
            following = [step for step in Process(new, *at, rules).steps()
                         if "process dies" not in step[0]]
            if len(following) != 1:
                break
            label, new = f"{label} / {following[0][0].split(': ', 1)[1]}", following[0][1]
        yield label, new


class Result(NamedTuple):
    states: int
    broken: dict[str, list[str]]  # question -> the shortest way there
    complete: bool
    records: set[tuple[str, str, int]]  # every (host, state, epoch) that came up


def explore(rules: Rules, *, until: str | None = None, limit: int = 2_000_000) -> Result:
    """Every state the rules can lead to. ``until``: stop when this question is answered."""
    start = initial(rules)
    ids, states = {start: 0}, [start]
    parents: list[tuple[int, str] | None] = [None]
    before: list[list[int]] = [[]]
    found: dict[str, int] = {}
    queue, complete = deque([0]), True
    while queue and until not in found:
        i = queue.popleft()
        for label, new in steps(states[i], rules):
            j = ids.get(new)
            if j is None:
                if len(states) >= limit:
                    complete = False
                    continue
                j = ids[new] = len(states)
                states.append(new)
                parents.append((i, label))
                before.append([])
                queue.append(j)
                for question in _broken(new, rules):
                    found.setdefault(question, j)
            before[j].append(i)
    if complete and not queue:
        stuck = _stuck(states, before, rules)
        if stuck is not None:
            found["S2"] = stuck

    def way(i: int) -> list[str]:
        out = []
        while (step := parents[i]) is not None:
            i, label = step
            out.append(label)
        return out[::-1]

    records = {(NAMES[h], host.record.state, host.record.epoch) for state in states
               for h, host in enumerate(state.hosts) if host.record is not None}
    return Result(len(states), {q: way(i) for q, i in sorted(found.items())}, complete, records)


def _broken(state: State, rules: Rules) -> Iterator[str]:
    starts = [host for host in state.hosts if can_start(host, rules)]
    if sum(host in starts or running(host) for host in state.hosts) > 1:
        yield "S1"
    behind = not any(map(running, state.hosts)) and any(
        not set(state.done) <= set(host.files) for host in starts)
    if behind or state.strays and not any(
            STRAY in (host.files, host.aside, host.staged, host.stray) for host in state.hosts):
        yield "S3"
    if state.top < 0:
        yield "S4"


def _stuck(states: list[State], before: list[list[int]], rules: Rules) -> int | None:
    """The first state from which none can be reached where a host can start."""
    good = [any(can_start(host, rules) for host in state.hosts) for state in states]
    queue = deque(i for i, fine in enumerate(good) if fine)
    while queue:
        for i in before[queue.popleft()]:
            if not good[i]:
                good[i] = True
                queue.append(i)
    return next((i for i, fine in enumerate(good) if not fine), None)


LARGE = {
    "two hosts, moved and moved back, two turns": Rules(moves=2, imports=3, turns=2),
    "three hosts, two moves": Rules(procs=(1, 1, 1), moves=2, imports=2),
    "two processes at the source, two moves": Rules(procs=(2, 1), moves=2, imports=2),
    "two processes at the target, two moves": Rules(procs=(1, 2), moves=2, imports=2),
    "an older version in between, two moves": Rules(older=1, moves=2),
    "messages get lost, two imports, two processes at the target":
        Rules(procs=(1, 2), messages_get_lost=True),
    "records get lost, three hosts": Rules(procs=(1, 1, 1), records_get_lost=True),
    "records get lost, two moves": Rules(records_get_lost=True, moves=2),
}


def main(show: Callable[..., None] = print) -> int:
    failed = 0
    for name, rules in LARGE.items():
        result = explore(rules)
        show(f"{name}: {result.states} states{'' if result.complete else ', NOT COMPLETE'}",
             flush=True)
        for question, way in result.broken.items():
            show(f"  {question} is broken:", *way, sep="\n    ")
            failed += question not in ("S2", "S4") or not rules.records_get_lost
        failed += not result.complete
    return min(failed, 1)


if __name__ == "__main__":
    sys.exit(main())
