"""What the MCP server's own tools may read, and what they give back."""

from __future__ import annotations

import asyncio
import gc
import os
import random
import shutil
import threading
import time
import unicodedata
from pathlib import Path

import pytest

from graph_exec import Limits, ToolCall, run_graph
from graph_exec.local import files, procs
from graph_exec.local.config import Command, Config
from graph_exec.local.paths import MAX_LINKS, MAX_PATH, Paths, Place, Wrong, below, open_place, real
from graph_exec.local.tools import LocalTools

needs_rg = pytest.mark.usefixtures("ripgrep")


@pytest.fixture
def ripgrep():
    """In CI, skipped tests of what may be read are noticed by nobody."""
    if shutil.which("rg") is None:
        (pytest.fail if os.environ.get("CI") in ("1", "true") else pytest.skip)("ripgrep is not installed")


@pytest.fixture
def world(tmp_path):
    """A project, and next to it what must not be reached."""
    root = tmp_path / "project"
    (root / "src/deep").mkdir(parents=True)
    (root / "src/api.py").write_text("one\nsecret word here\nthree\n")
    (root / "src/deep/more.py").write_text("def more(): pass\n")
    (root / "notes.md").write_text("notes\n")
    (root / ".env").write_text("KEY=secret\n")
    (root / "node_modules/x").mkdir(parents=True)
    (root / "node_modules/x/index.py").write_text("")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "other.txt").write_text("secret of another project\n")
    (root / "link.txt").symlink_to(outside / "other.txt")
    (root / "linked").symlink_to(outside)
    (root / "inner.py").symlink_to("src/api.py")
    (root / "innocent.txt").symlink_to(".env")
    (tmp_path / "project-2").mkdir()
    (tmp_path / "project-2/x.txt").write_text("secret\n")
    return root


@pytest.fixture
def tools(world, tmp_path):
    return LocalTools(Config(roots=(world,)), spill=tmp_path / "kept")


async def call(tools, tool, **args):
    return await tools.call(ToolCall(tool, args, "g", "n", None, ""))


@pytest.mark.parametrize("path,why", [
    ("../outside/other.txt", "outside the folders"),
    ("../project-2/x.txt", "outside the folders"),
    ("/etc/hostname", "outside the folders"),
    ("link.txt", "outside the folders"),
    ("linked/other.txt", "outside the folders"),
    ("src/../../outside/other.txt", "outside the folders"),
    (".env", "does not read '.env'"),
    (".ENV", "does not read '.ENV'"),
    ("innocent.txt", "does not read '.env'"),
    ("src/../.env", "does not read '.env'"),
    (".git/config", "does not read '.git'"),
    ("deploy/server.pem", "does not read 'server.pem'"),
    (".aws/config", "does not read '.aws'"),
])
async def test_what_is_not_read(tools, path, why):
    for tool, args in (("read", {}), ("list", {}), ("search", {"pattern": "secret"})):
        if tool in tools.names:
            result = await call(tools, tool, path=path, **args)
            assert result.status == "denied" and why in result.reason and not result.text, tool


@pytest.mark.parametrize("name", [
    ".env~", ".env.local", ".vault-token", ".envrc", "prod.env", "x.pem", "x.pem.old", "x.pem~", "server.key", "server.key.bak",
    "AuthKey.p8", "store.jks", "terraform.tfvars", "prod.auto.tfvars.json", "x.tfstate.backup",
    ".credentials.json", "auth.json", "application_default_credentials.json", "kubeconfig", "kubeconfig.yaml",
    "dev.kubeconfig", ".gitconfig", ".dockercfg", "mirror.git", "ID_RSA", ".\u017f\u017fh",
])
async def test_names_that_often_hold_secrets(name):
    assert Paths(["/"]).refused_name(["a", name]) == name


@pytest.mark.parametrize("name", [
    "environment.py", "env", "keys.py", "key.py", "monkey", "credentials.py", "auth.py", "authors.json",
    "config.json", "digit", "gitignore", ".gitignore", ".github", "secrets.py", "template.py", "docker",
])
async def test_names_that_do_not(name):
    assert Paths(["/"]).refused_name(["a", name]) is None


async def test_the_name_of_a_link_counts_too(tools, world):
    (world / "id_rsa").symlink_to("notes.md")
    assert (await call(tools, "read", path="id_rsa")).status == "denied"


async def test_more_names_can_be_refused(world):
    tools = LocalTools(Config(roots=(world,), refuse=("*.MD",)))
    assert (await call(tools, "read", path="notes.md")).status == "denied"
    assert "notes.md" not in (await call(tools, "list")).text
    for wrong in ("config/*.yaml", "[a]", "{a,b}", "a\\b", " ", ""):
        with pytest.raises(ValueError, match="one name"):
            Paths([world], refuse=[wrong])


@needs_rg
@pytest.mark.parametrize("form", ["NFC", "NFD"])
async def test_a_refused_name_counts_in_every_way_it_can_be_written(world, form):
    """A Mac keeps "ä" as an "a" and two dots."""
    (world / "tyo\u0308ntekija\u0308t").mkdir()
    names = ["tyo\u0308ntekija\u0308t/lista.csv", "TYÖNTEKIJÄT.csv", "Työntekijät", "maße.csv", "MASSE.csv", "MAẞE2.csv", "Клиенты",
             "mäki", "ma\u0308ki", "m\u1ebfki", "ΛΌΓΟΣ", "λόγος", "λόγοσ"]
    for name in names:
        (world / name).write_text("salary 4711\n" * 100)
    (world / "types.py").write_text("4711\n")
    refuse = [unicodedata.normalize(form, name) for name in ("työ*", "maße*", "клиенты", "m?ki", "λόγοσ")]
    tools = LocalTools(Config(roots=(world,), refuse=tuple(refuse)), limits=Limits(output_chars=60))
    assert [(await call(tools, "read", path=name)).status for name in names] == ["denied"] * len(names)
    assert not set(names) & set((await call(tools, "list", depth=5)).text.replace("/", "\n").split("\n"))
    # As much for a right guess as for a wrong one, and other names are found.
    for guess, found in (("salary 4711", ""), ("salary 4712", ""), ("^4711", "types.py:1:4711")):
        result = await call(tools, "search", pattern=guess)
        assert (result.status, result.text, result.cut) == ("ok", found, False)


@needs_rg
async def test_what_ripgrep_still_finds_in_a_refused_file_is_dropped(world):
    (world / ".\u017f\u017fh").mkdir()  # the same as ".ssh" to us, and not to ripgrep
    (world / ".\u017f\u017fh/key").write_text("hunter2\n")
    for more in ({}, {"files": True}):
        assert (await call(LocalTools(Config(roots=(world,))), "search", pattern="hunter2", **more)).text == ""


@needs_rg
async def test_a_line_break_in_a_name_does_not_hide_the_refused_folder_before_it(world):
    folder = world / "\u212aeys"  # the Kelvin sign is a "k" to us, and not to ripgrep
    folder.mkdir()
    for file in (folder / "a\nb.csv", world / "c\nd.csv", world / "found.csv"):
        file.write_text("PIN=4711\n")
    tools = LocalTools(Config(roots=(world,), refuse=("keys",)))
    assert (await call(tools, "read", path="\u212aeys/a\nb.csv")).status == "failed"
    assert (await call(tools, "search", pattern="4711")).text == "found.csv:1:PIN=4711"
    for more in ({"files": True}, {"files": True, "glob": "*.csv"}):
        assert (await call(tools, "search", pattern="4711", **more)).text == "found.csv"


async def test_a_file_that_becomes_a_link_after_the_check_is_not_followed(world):
    place = Paths([world]).find("src/api.py")
    (world / "src/api.py").unlink()
    (world / "src/api.py").symlink_to(world.parent / "outside/other.txt")
    with pytest.raises(OSError):
        os.close(open_place(place))
    shutil.rmtree(world / "src")
    (world / "src").symlink_to(world.parent / "outside")
    with pytest.raises(OSError):
        os.close(open_place(Place(world, ("src", "other.txt"))))


def test_a_path_leads_where_the_system_says(tmp_path):
    rnd = random.Random(1)
    top = Path(os.path.realpath(tmp_path)) / "top"
    folders = [top, top / "a", top / "a/b", top / "c"]
    for folder in folders:
        folder.mkdir()
    (top / "a/file").write_text("")
    names = ["a", "b", "c", "file", "nothing", "..", ".", "", *(f"l{i}" for i in range(12))]
    for i in range(12):
        text = "/".join(rnd.choices(names, k=rnd.randint(1, 4))).strip("/") or "."
        rnd.choice(folders).joinpath(f"l{i}").symlink_to(rnd.choice(("", f"{top}/")) + text)
    seen = {True: 0, False: 0}
    for _ in range(3_000):
        path = f"{top}/" + "/".join(rnd.choices(names, k=rnd.randint(1, 6)))
        try:
            found = real(path)
        except Wrong:  # links in a circle
            continue
        assert str(found) == os.path.realpath(path), path
        seen[found.exists()] += 1
    assert min(seen.values()) > 200


async def test_a_path_without_an_end_is_not_followed(tools, world):
    """`os.path.realpath` would look at each part of it, whatever it takes."""
    for number in range(MAX_LINKS):
        (world / f"l{number}").symlink_to(f"l{number + 1}")
    (world / f"l{MAX_LINKS}").write_text("the end\n")
    assert (await call(tools, "read", path="l0")).text == "the end\n"
    (world / "first").symlink_to("l0")
    for tool, name in (("read", "first"), ("list", "first"), ("search", "first")):
        result = await call(tools, tool, path=name, **({"pattern": "x"} if tool == "search" else {}))
        assert result.status == ("failed" if tool in tools.names else "denied"), tool
        assert tool not in tools.names or result.reason == f"that path leads through more than {MAX_LINKS} links"
    result = await call(tools, "read", path="a/" * MAX_PATH)
    assert (result.status, result.reason) == ("failed", f"that path is longer than {MAX_PATH} characters")


async def test_what_links_say_has_an_end_too(tools, world):
    """The path that comes out is no longer than the one that may come in, and to
    find it takes no more steps than that one could have."""
    (world / "d").mkdir()
    (world / "d/there").write_text("there\n")
    for number in range(9):
        (world / f"d/m{number}").symlink_to("../d/" * 100 + f"m{number + 1}")  # 502 characters
    (world / "d/m9").symlink_to("there")
    assert (await call(tools, "read", path="d/m1")).text == "there\n"
    for link, target in (("d/on", "../d/" * 100 + "m0"), ("d/up", f"{world}/d/m0")):
        (world / link).symlink_to(target)
    (world / "far").symlink_to("nothing/" * 300)
    for path, reason in (("d/on", f"the links on that path have more than {MAX_PATH} characters together"),
                         ("d/up", f"the links on that path have more than {MAX_PATH} characters together"),
                         ("far/" + "x/" * 1_000, f"that path is longer than {MAX_PATH} characters with its links followed")):
        result = await call(tools, "read", path=path)
        assert (result.status, result.reason) == ("failed", reason), path
    assert (await call(tools, "read", path="far")).reason == "there is no far"


def test_what_is_below_a_folder():
    for path, folder, parts in (("/a/b/c", "/a", ("b", "c")), ("/a", "/a", ()), ("/a", "/", ("a",)), ("/ab", "/a", None),
                                ("/", "/a", None), ("/a/b", "/a/c", None)):
        assert below(Path(path), Path(folder)) == parts, (path, folder)
        assert Path(path).is_relative_to(folder) == (parts is not None)


async def test_only_regular_files_are_opened(tools, world):
    os.mkfifo(world / "pipe")
    result = await call(tools, "read", path="pipe")
    assert (result.status, result.reason) == ("failed", "pipe is not a regular file")


async def test_read(tools, world):
    whole = await call(tools, "read", path="src/api.py")
    assert (whole.status, whole.text, whole.cut) == ("ok", "one\nsecret word here\nthree\n", False)
    assert (await call(tools, "read", path="inner.py")).text == whole.text
    assert (await call(tools, "read", path=str(world / "notes.md"))).text == "notes\n"
    assert (await call(tools, "read", path="src/api.py", offset=2, limit=1)).text \
        == "secret word here\n"
    assert (await call(tools, "read", path="src/api.py", offset=3)).text == "three\n"


@pytest.mark.parametrize("args,reason", [
    ({"path": "nope.py"}, "there is no nope.py"),
    ({"path": "src"}, "src is a folder: use list"),
    ({"path": "src/api.py", "offset": 9}, "src/api.py has 3 lines"),
    ({"path": "src/api.py", "offset": 0}, "'offset' is 1 or more"),
    ({"path": "src/api.py", "limit": "x"}, "'limit' is a number, not 'x'"),
    ({"path": "blob"}, "blob is not a text file"),
    ({"path": "src/api.py\nnotes.md"}, 'a path is one line. For one call per line of an output use '
                                       '"each"'),
    ({"path": ""}, "the path is empty"),
])
async def test_what_went_wrong_is_said(tools, world, args, reason):
    (world / "blob").write_bytes(b"\x7fELF\0\0")
    result = await call(tools, "read", **args)
    assert (result.status, result.reason) == ("failed", reason)


async def test_a_long_file_is_cut_and_says_so(world):
    (world / "long.txt").write_text("x" * 200_000 + "\nend\n")
    tools = LocalTools(Config(roots=(world,)), limits=Limits(output_chars=1_000))
    result = await call(tools, "read", path="long.txt")
    assert result.cut and len(result.text) <= 1_000 + 65_536
    assert (await call(tools, "read", path="long.txt", offset=2)).text == "end\n"


async def test_list(tools):
    assert (await call(tools, "list")).text.split("\n") == [
        "inner.py", "innocent.txt", "link.txt", "linked", "node_modules/", "notes.md", "src/"]
    assert (await call(tools, "list", path="src", depth=2)).text.split("\n") == [
        "src/api.py", "src/deep/", "src/deep/more.py"]
    assert (await call(tools, "list", path="notes.md")).status == "failed"


@pytest.mark.parametrize("glob,found", [
    ("*.py", ["inner.py", "src/api.py", "src/deep/more.py"]),
    ("src/*.py", ["src/api.py"]),
    ("src/**/*.py", ["src/api.py", "src/deep/more.py"]),
    ("**/*.{md,txt}", ["innocent.txt", "link.txt", "notes.md"]),
    ("?otes.md", ["notes.md"]),
    ("*.p", [""]),
    ("[mn]o*.md", ["notes.md"]),
    ("/*.py", ["inner.py"]),
    ("src/**", ["src/api.py", "src/deep/more.py"]),
    ("**/deep/**/*.py", ["src/deep/more.py"]),
    ("{src,lib}/{api,more}.py", ["src/api.py"]),
    ("*.{x,{md,rst}}", ["notes.md"]),
    ("src{,/deep}/*.py", ["src/api.py", "src/deep/more.py"]),
])
async def test_globs(tools, glob, found):
    # What a link leads to is not looked at, and node_modules is not entered.
    assert (await call(tools, "list", glob=glob)).text.split("\n") == found


async def test_a_long_list_is_cut(tools, world, monkeypatch):
    monkeypatch.setattr(files, "MAX_ENTRIES", 2)
    result = await call(tools, "list")
    assert result.cut and result.text == "inner.py\ninnocent.txt"


@pytest.mark.parametrize("glob,says", [
    ("x" * 201, "at most 200 characters"), ("{a,b}" * 6, "at most 32 choices"),
    ("{" + "," * 40 + "}", "at most 32 choices"),
])
async def test_a_glob_that_is_too_long(tools, glob, says):
    result = await call(tools, "list", glob=glob)
    assert result.status == "failed" and says in result.reason


@pytest.mark.parametrize("glob", [
    "*?*?*?*?*?*?*?*!", "*a" * 99 + "!", "*" * 199 + "!", "**/" * 60 + "!", "**/*a/" * 30 + "!",
    "{*a*a*a*a*a*a!,*a*a*a*a*a*a?!}{,x}{,y}{,z}",
])
async def test_no_glob_takes_long(tools, world, glob):
    """One that did held up the whole server, its time limit and its end."""
    (world / ("a" * 250)).write_text("")
    deep = world.joinpath(*["a" * 20] * 18)
    deep.mkdir(parents=True)
    (deep / ("a" * 250)).write_text("")
    began = time.monotonic()
    assert (await call(tools, "list", glob=glob)).text == ""
    assert time.monotonic() - began < 1


def test_globs_fit_as_if_every_way_was_tried():
    def fits(parts, wanted):
        if not wanted:
            return not parts
        if wanted[0] == "**":
            return fits(parts, wanted[1:]) or bool(parts) and fits(parts[1:], wanted)
        return bool(parts) and wanted[0] in ("*", parts[0]) and fits(parts[1:], wanted[1:])

    pick, seen = random.Random(3), set()
    for _ in range(4_000):
        parts = pick.choices("ab", k=pick.randint(1, 6))
        wanted = pick.choices(["a", "b", "*", "**", "**"], k=pick.randint(1, 6))
        assert files._fits(parts, wanted) == fits(parts, wanted), (parts, wanted)
        seen.add(fits(parts, wanted))
    assert seen == {True, False}


async def test_work_in_a_thread_has_ended_before_a_cancellation_goes_on(caplog):
    began, ended = threading.Event(), []

    def work(stop):
        began.set()
        stop.wait(10)
        ended.append(True)
        raise OSError("gone")

    task = asyncio.create_task(files.in_thread(work))
    await asyncio.to_thread(began.wait)
    task.cancel()
    await asyncio.wait({task})
    assert task.cancelled()
    del task
    gc.collect()  # asyncio logs an error that nobody looked at when it is gone
    assert ended == [True] and not caplog.records


@needs_rg
async def test_search(tools):
    result = await call(tools, "search", pattern="secret")
    # .env has the word too, and so have the files behind the links.
    assert (result.status, result.text) == ("ok", "src/api.py:2:secret word here")
    assert (await call(tools, "search", pattern="secret", files=True)).text == "src/api.py"
    around = await call(tools, "search", pattern="SECRET", ignore_case=True, context=1, path="src")
    assert around.text.split("\n") == [
        "src/api.py:1-one", "src/api.py:2:secret word here", "src/api.py:3-three"]
    assert (await call(tools, "search", pattern="no such")).text == ""
    assert (await call(tools, "search", pattern="def", glob="*.md")).text == ""


@needs_rg
@pytest.mark.parametrize("more", [{}, {"glob": "*"}, {"glob": ".env"}, {"files": True}])
async def test_a_search_says_nothing_about_refused_files(world, more):
    """Whether there was too much output must not depend on what is in them."""
    (world / "deep/.AWS").mkdir(parents=True)
    for name in (".env", "deep/.AWS/config", "deep/x.PEM", "names.sqlite"):
        (world / name).write_text("hunter2\n" * 1_000)
    tools = LocalTools(Config(roots=(world,), refuse=("*.SQLite",)), limits=Limits(output_chars=30))
    result = await call(tools, "search", pattern="hunter2", **more)
    assert (result.status, result.text, result.cut) == ("ok", "", False)


@needs_rg
async def test_ripgreps_own_configuration_is_not_read(world, tmp_path, monkeypatch):
    program = tmp_path / "pre.sh"
    program.write_text(f"#!/bin/sh\ntouch {tmp_path}/ran\n")
    program.chmod(0o755)
    (tmp_path / "ripgreprc").write_text(f"--pre={program}\n")
    monkeypatch.setenv("RIPGREP_CONFIG_PATH", str(tmp_path / "ripgreprc"))
    result = await call(LocalTools(Config(roots=(world,))), "search", pattern="three")
    assert result.text == "src/api.py:3:three" and not (tmp_path / "ran").exists()


async def test_a_ripgrep_from_the_project_is_not_run(world, tmp_path, monkeypatch):
    (world / "bin").mkdir()
    (world / "bin/rg").write_text(f"#!/bin/sh\ntouch {tmp_path}/ran\n")
    (world / "bin/rg").chmod(0o755)
    monkeypatch.chdir(world)
    for folder in (f"{world}/bin", "bin", "", "src/../bin"):
        monkeypatch.setenv("PATH", f"{folder}:{os.environ['PATH']}")
        if not folder:
            (world / "rg").symlink_to("bin/rg")
        tools = LocalTools(Config(roots=(world,)))
        assert "search" not in tools.names and str(world) in tools.no_search
        assert (await call(tools, "search", pattern="x")).status == "denied" and not (tmp_path / "ran").exists()
    assert "search" in LocalTools(Config(roots=(world / "src",))).names  # not its folder


async def test_all_graphs_together_run_only_so_many_programs(world, monkeypatch):
    running, most = 0, 0

    async def run(argv, **_):
        nonlocal running, most
        running += 1
        most = max(most, running)
        await asyncio.sleep(0.02)
        running -= 1
        return procs.Done(0, "", "", False)

    monkeypatch.setattr(procs, "run", run)
    commands = (Command("look", ("true",), read_only=True),)
    tools = LocalTools(Config(roots=(world,), commands=commands), limits=Limits(max_parallel=3))
    graph = {"nodes": [{"id": f"n{i}", "tool": "look"} for i in range(5)]}
    results = await asyncio.gather(*(run_graph(graph, tools, Limits(max_parallel=3)) for _ in range(4)))
    assert all(result.ok for result in results) and most == 3


@needs_rg
@pytest.mark.parametrize("args", [
    {"pattern": "PRE"}, {"pattern": "one", "glob": "PRE"}, {"pattern": "one", "path": "PRE"},
    {"pattern": "-f/etc/passwd"}, {"pattern": "--files"},
])
async def test_nothing_the_model_writes_is_a_flag_for_ripgrep(tools, world, tmp_path, args):
    """`--pre` runs a program on every file."""
    program = tmp_path / "pre.sh"
    program.write_text(f'#!/bin/sh\ntouch {tmp_path}/hacked\ncat "$1"\n')
    program.chmod(0o755)
    result = await call(tools, "search", **{k: v.replace("PRE", f"--pre={program}") for k, v in args.items()})
    assert not result.text or result.status == "failed"
    assert not (tmp_path / "hacked").exists()


@needs_rg
async def test_search_does_not_wait_at_a_pipe(tools, world):
    os.mkfifo(world / "pipe")
    result = await asyncio.wait_for(call(tools, "search", pattern="x", path="pipe"), 10)
    assert (result.status, result.reason) == ("failed", "pipe is not a regular file")
    assert (await asyncio.wait_for(call(tools, "search", pattern="notes"), 10)).text == "notes.md:1:notes"


async def test_long_lists_do_not_hold_up_a_read(tools, monkeypatch):
    def walk(paths, place, depth, stop):
        stop.wait(50)
        yield from ()

    monkeypatch.setattr(files, "_walk", walk)
    lists = [asyncio.create_task(call(tools, "list")) for _ in range(20)]
    await asyncio.sleep(0.05)
    assert (await asyncio.wait_for(call(tools, "read", path="notes.md"), 10)).status == "ok"
    began = time.monotonic()
    for some in (lists[4:], lists[:4]):  # those that have no thread yet do not wait for one
        for task in some:
            task.cancel()
        await asyncio.wait(some)
    assert time.monotonic() - began < 10


@needs_rg
async def test_search_says_what_is_wrong_with_a_pattern(tools):
    result = await call(tools, "search", pattern="(")
    assert result.status == "failed" and "unclosed group" in result.reason
    assert "cannot have a NUL" in (await call(tools, "search", pattern="x", glob="a\0b")).reason


async def test_kept_outputs_can_be_read_again(tools, tmp_path):
    kept = tmp_path / "kept"
    kept.mkdir()
    (kept / "abc.txt").write_text("a\nb\n")
    assert (await call(tools, "read", path=str(kept / "abc.txt"), offset=2)).text == "b\n"
    assert (await call(tools, "list", path=str(kept))).status == "denied"


def test_roots_must_exist(tmp_path):
    with pytest.raises(ValueError):
        Paths([tmp_path / "no"])
    with pytest.raises(ValueError):
        Paths([])
