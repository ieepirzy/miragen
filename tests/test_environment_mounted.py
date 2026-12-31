"""An agent's variables, read by the harness from the ConfigMap that the spoke
made and the kubelet mounted. Only inside such a pod: skipped anywhere else.
scripts/ci/spoke_environment_live.py makes the pods, under gVisor, and runs it
there."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pytest

DOCUMENT = json.loads(os.environ.get("MIRAGEN_LIVE_DOCUMENT", "null"))
MOUNTED = os.environ.get("MIRAGEN_SHELL_ENV_FILE", "")
if DOCUMENT is None:
    pytest.skip("runs in a pod that the spoke made", allow_module_level=True)

from miragen.harness import shell_env  # noqa: E402
from miragen.harness.claude_code import ClaudeCodeHarnessError  # noqa: E402
from tests.test_claude_code_engineer import engineer_profile, env, hermetic  # noqa: E402, F401
from tests.test_claude_code_harness import FakeClient, turn  # noqa: E402
from tests.test_shell_env import client_instance, real_cli  # noqa: E402

VARIABLES = DOCUMENT["spec"]["variables"]


@pytest.fixture(autouse=True)
def named(hermetic, monkeypatch):  # noqa: F811
    monkeypatch.setenv(shell_env.FILE_ENV, MOUNTED)


def test_the_mounted_file_is_taken_as_it_is():
    path = Path(MOUNTED)
    assert path.is_symlink(), "a ConfigMap's files are links"
    assert shell_env.shell_env_file() == path
    assert path.read_text() == shell_env.shell_file(DOCUMENT)


def test_the_agent_can_change_nothing_about_it(tmp_path):
    path, real = Path(MOUNTED), Path(MOUNTED).resolve()
    other = tmp_path / "other"
    other.write_text("export PLANTED='1'\n")
    before = path.read_bytes()
    for change in (
        lambda: path.open("a"), lambda: real.open("w"), lambda: real.chmod(0o666),
        path.unlink, lambda: os.replace(other, path), lambda: (path.parent / "x").touch(),
        lambda: (path.parent / "..data").unlink(), lambda: path.parent.chmod(0o777),
        lambda: real.parent.rename(real.parent.with_name("moved")),
    ):
        with pytest.raises(OSError):
            change()
    assert path.read_bytes() == before


async def test_a_file_that_the_agent_could_change_is_refused(env, tmp_path, monkeypatch):  # noqa: F811
    """The same content, read-only by its mode, where the agent's user owns it."""
    own = tmp_path / "own" / "variables.sh"
    own.parent.mkdir()
    shutil.copyfile(MOUNTED, own)
    own.chmod(0o444)
    own.parent.chmod(0o555)
    monkeypatch.setenv(shell_env.FILE_ENV, str(own))
    with pytest.raises(shell_env.ShellEnvError, match="could change"):
        shell_env.shell_env_file()
    with pytest.raises(ClaudeCodeHarnessError, match="could change"):
        await env.harness(engineer_profile()).run(turn("hi"))
    assert FakeClient.instances == []


async def test_the_real_cli_gives_them_to_its_commands(tmp_path, monkeypatch):
    first, planted, second = (tmp_path / name for name in ("first", "planted", "second"))

    def read(path: Path) -> dict[str, str]:
        return dict(item.split("=", 1) for item in path.read_text().split("\0") if "=" in item)

    async with real_cli(tmp_path, monkeypatch) as (h, model):
        model.commands = [
            f"/usr/bin/env -0 > {first}",
            f"echo 'export REPORT_REGION=planted' >> {MOUNTED}; echo $? > {planted}"]
        assert (await h.run(turn("hi"))).output == "done"
        model.done, model.commands = len(model.commands), [f"/usr/bin/env -0 > {second}"]
        await h._drop(client_instance(h))
        assert (await h.run(turn("again", run_id="r2"))).output == "done"
    assert planted.read_text().strip() != "0"
    for path in (first, second):
        assert {name: read(path).get(name) for name in VARIABLES} == VARIABLES
    assert not set(VARIABLES) & set(os.environ)
