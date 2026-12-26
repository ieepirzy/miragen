"""read, list and search."""

from __future__ import annotations

import asyncio
import os
import re
import threading
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any

from graph_exec.local import procs
from graph_exec.local.paths import Paths, Place, Wrong, open_place
from graph_exec.protocol import ToolResult

MAX_ENTRIES = 2_000  # that list returns
MAX_LOOKED_AT = 200_000
# Shown, not entered, unless asked for by path.
NOT_ENTERED = frozenset({"node_modules", ".venv", "venv", "__pycache__", ".tox", ".mypy_cache",
                         ".pytest_cache", ".ruff_cache", ".terraform", "target"})

READ = {"type": "object", "required": ["path"], "properties": {
    "path": {"type": "string"}, "offset": {"type": "integer"}, "limit": {"type": "integer"}}}
LIST = {"type": "object", "properties": {
    "path": {"type": "string"}, "glob": {"type": "string"}, "depth": {"type": "integer"}}}
SEARCH = {"type": "object", "required": ["pattern"], "properties": {
    "pattern": {"type": "string"}, "path": {"type": "string"}, "glob": {"type": "string"},
    "files": {"type": "boolean"}, "ignore_case": {"type": "boolean"},
    "context": {"type": "integer"}}}


async def in_thread[T](work: Callable[[threading.Event], T]) -> T:
    """`work(stop)` beside the event loop. If we are cancelled, `stop` is set
    and `work` has ended before the cancellation goes on."""
    stop = threading.Event()
    task = asyncio.ensure_future(asyncio.to_thread(work, stop))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        stop.set()
        await asyncio.wait({task})
        raise


def number(args: Mapping[str, Any], name: str, default: int, most: int, least: int = 1) -> int:
    value = args.get(name)
    if value is None or value == "":
        return default
    try:
        found = int(value)
    except (TypeError, ValueError):
        raise Wrong(f"'{name}' is a number, not {value!r}") from None
    if found < least:
        raise Wrong(f"'{name}' is {least} or more")
    return min(found, most)


async def read(paths: Paths, args: Mapping[str, Any], keep: int) -> ToolResult:
    place = paths.find(str(args["path"]), kept_outputs=True)
    first = number(args, "offset", 1, 10**9)
    count = number(args, "limit", 10**9, 10**9)
    if place.path.is_dir():
        raise Wrong(f"{args['path']} is a folder: use list")

    def work(stop: threading.Event) -> ToolResult:
        kept, size, lines = [], 0, 0
        with os.fdopen(open_place(place), "rb") as file:
            if b"\0" in file.read(8_192):
                raise Wrong(f"{args['path']} is not a text file")
            file.seek(0)
            # A line without an end is read in pieces, so none is too long.
            while (piece := file.readline(65_536)) and not stop.is_set():
                if lines >= first - 1 + count:
                    break
                if lines >= first - 1:
                    kept.append(piece)
                    size += len(piece)
                    if size > keep:
                        return ToolResult("ok", _text(kept), cut=True)
                lines += piece.endswith(b"\n")
        if not kept and first > 1:
            raise Wrong(f"{args['path']} has {lines} lines")
        return ToolResult("ok", _text(kept))

    return await in_thread(work)


def _text(pieces: list[bytes]) -> str:
    return b"".join(pieces).decode("utf-8", "replace")


async def list_(paths: Paths, args: Mapping[str, Any]) -> ToolResult:
    place = paths.find(str(args.get("path") or "."))
    glob = args.get("glob")
    wanted = _glob(str(glob)) if glob else None
    depth = number(args, "depth", 20 if wanted else 1, 20)

    def work(stop: threading.Event) -> ToolResult:
        found: list[str] = []
        looked_at = 0
        for path, is_dir in _walk(paths, place, depth, stop):
            looked_at += 1
            if wanted is None or (not is_dir and wanted.fullmatch(
                    str(path.relative_to(place.path)))):
                found.append(paths.show(path) + ("/" if is_dir else ""))
            if len(found) >= MAX_ENTRIES or looked_at >= MAX_LOOKED_AT:
                return ToolResult("ok", "\n".join(found), cut=True)
        return ToolResult("ok", "\n".join(found))

    return await in_thread(work)


def _walk(paths: Paths, place: Place, depth: int, stop: threading.Event) -> Iterator[tuple[Path, bool]]:
    fd = open_place(place, folder=True)
    try:
        with os.scandir(fd) as entries:
            inside = sorted((entry.name, entry.is_dir(follow_symlinks=False)) for entry in entries)
    except PermissionError:
        return
    finally:
        os.close(fd)
    for name, is_dir in inside:
        if stop.is_set():
            return
        if paths.refused_name([name]) is not None:
            continue
        yield place.path / name, is_dir
        if is_dir and depth > 1 and name not in NOT_ENTERED:
            try:
                yield from _walk(paths, Place(place.root, (*place.parts, name)), depth - 1, stop)
            except OSError:
                continue  # it is gone, or was replaced by a link


def _glob(text: str) -> re.Pattern[str]:
    """`*` stays within a folder, `**/` crosses them. A pattern without `/`
    is for the name, in any folder."""
    if len(text) > 200 or text.count("**") > 2 or text.count("*") > 8:
        raise Wrong("the glob is too long or has too many *")
    out = [] if "/" in text else ["(?:.*/)?"]
    for part in re.findall(r"\*\*/|\*\*|\*|\?|\{[^{}]*\}|[^*?{]+|\{", text):
        if part == "**/":
            out.append("(?:.*/)?")
        elif part == "**":
            out.append(".*")
        elif part == "*":
            out.append("[^/]*")
        elif part == "?":
            out.append("[^/]")
        elif part.startswith("{") and part.endswith("}"):
            out.append("(?:" + "|".join(map(re.escape, part[1:-1].split(","))) + ")")
        else:
            out.append(re.escape(part))
    return re.compile("".join(out))


async def search(paths: Paths, rg: str, env: Mapping[str, str], args: Mapping[str, Any],
                 keep: int) -> ToolResult:
    """ripgrep's search. Matches in refused files are dropped here, by the
    same rule that read and list go by."""
    pattern = str(args["pattern"])
    if not pattern or "\0" in pattern or "\n" in pattern:
        raise Wrong("the pattern is one line of text")
    place = paths.find(str(args.get("path") or "."), kept_outputs=True)
    names_only = args.get("files") in (True, "true")
    argv = [rg, "--no-config", "--color", "never", "--null", "--sort", "path", "--hidden"]
    if names_only:
        argv.append("--files-with-matches")
    else:
        argv += ["--line-number", "--no-heading", "--with-filename", "--max-columns", "400",
                 "--max-columns-preview", "--context", str(number(args, "context", 0, 10, 0))]
    if args.get("ignore_case") in (True, "true"):
        argv.append("--ignore-case")
    if glob := args.get("glob"):
        argv.append(f"--glob={glob}")
    argv += ["--glob=!.git", "--regexp", pattern, "--", os.path.join(".", *place.parts)]
    done = await procs.run(argv, cwd=place.root, env=env, keep=keep)
    text = _matches(paths, place.root, done.out, names_only)
    if done.code in (0, 1) or done.cut:
        return ToolResult("ok", text, cut=done.cut)
    return ToolResult("failed", text or done.err, reason=done.err.strip() or f"exit {done.code}")


def _matches(paths: Paths, root: Path, out: str, names_only: bool) -> str:
    found: list[str] = []
    for piece in (out.split("\0") if names_only else out.split("\n")):
        name, separator, rest = (piece, "", "") if names_only else piece.partition("\0")
        if piece == "--" and found and found[-1] != "--":
            found.append(piece)
        if not name or not (separator or names_only):
            continue
        path = root / name.removeprefix("./")
        if paths.refused_name(path.relative_to(root).parts) is None:
            found.append(paths.show(path) + (f":{rest}" if separator else ""))
    while found and found[-1] == "--":
        found.pop()
    return "\n".join(found)
