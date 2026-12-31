"""Which files the tools may touch.

A path is resolved first, symbolic links included, and then has to lie inside
one of the roots and to have no refused name in it. It is opened one component
at a time without following links, so a link that is put there in between does
not lead out either. ripgrep opens files by itself; it is given the resolved
path, and that last step does not hold for it.
"""

from __future__ import annotations

import fnmatch
import os
import re
import stat
import unicodedata
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

# Names that often hold secrets, and git's own folders: their config can hold a
# token in a remote's address. Any file or folder with such a name is refused,
# with all that is in it. `*` and `?` as in a shell, in any case.
REFUSED = (
    "*.git", ".git-credentials", ".gitconfig", ".env*", "*.env", "*.pem", "*.pem.*", "*.pem~",
    "*.key", "*.key.*", "*.key~", "*.p8", "*.p12", "*.pfx", "*.jks", "*.kdbx", "id_rsa*",
    "id_ed25519*", "id_ecdsa*", "id_dsa*", ".ssh", ".gnupg", ".aws", ".azure", ".kube", "kubeconfig*",
    "*.kubeconfig", ".docker", ".dockercfg", ".netrc", ".pgpass", ".npmrc", ".pypirc", ".htpasswd",
    "credentials", "credentials.json", ".credentials.json", "application_default_credentials.json",
    "service-account*.json", "auth.json", "secrets.json", "secrets.toml", "secrets.y*ml", "*.tfstate",
    "*.tfstate.*", "*.tfvars", "*.tfvars.json", ".vault-token",
)


# As the kernel has it.
MAX_PATH = 4_096
MAX_LINKS = 40


class Refused(Exception):
    """This server does not do that. Nothing was run."""


class Wrong(Exception):
    """That cannot work as it was asked for."""


@dataclass(frozen=True)
class Place:
    root: Path
    parts: tuple[str, ...]  # below the root, no links among them

    @property
    def path(self) -> Path:
        return self.root.joinpath(*self.parts)


def real(path: str | os.PathLike[str]) -> Path:
    """Where `path`, an absolute one, leads with all links followed, whether it
    exists or not. `os.path.realpath` does the same, but takes a path of any
    length through any number of links, and that can take hours. Here the path is
    never longer than the kernel's, on the way either, nor is all that the links
    say, together."""
    if len(text := os.fspath(path)) > MAX_PATH:
        raise Wrong(f"that path is longer than {MAX_PATH} characters")
    at, links, followed = "/", 0, 0
    left = [*reversed(text.split("/"))]
    while left:
        if (part := left.pop()) in ("", "."):
            continue
        if part == "..":
            at = os.path.dirname(at)
            continue
        if len(step := os.path.join(at, part)) > MAX_PATH:
            raise Wrong(f"that path is longer than {MAX_PATH} characters with its links followed")
        try:
            target = os.readlink(step)
        except OSError:  # it is no link, or not there
            at = step
            continue
        if (links := links + 1) > MAX_LINKS:
            raise Wrong(f"that path leads through more than {MAX_LINKS} links")
        if (followed := followed + len(target)) > MAX_PATH:
            raise Wrong(f"the links on that path have more than {MAX_PATH} characters together")
        if target.startswith("/"):
            at = "/"
        left += reversed(target.split("/"))
    return Path(at)


def below(path: Path, folder: Path) -> tuple[str, ...] | None:
    """The parts of `path` below `folder`, or None if it is not in there. What `Path`
    has for this goes up one step at a time: a second for a path of 2,000 folders."""
    start = folder.parts
    return path.parts[len(start):] if path.parts[:len(start)] == start else None


def _folded(name: str) -> str:
    """The one form in which names are compared: upper and lower case are the
    same, and so are the two ways to write an "ä" (a Mac keeps it as an "a" and
    two dots)."""
    return unicodedata.normalize("NFC", unicodedata.normalize("NFD", name).casefold())


# Letters that upper() and lower() of the others do not give.
_ALSO = {"ß": "ẞ", "σ": "ς", "Σ": "ς"}


def _any_form(char: str) -> str:
    """A letter as ripgrep's globs need it: they know the case of ASCII only,
    and take a `?` for one byte."""
    if char == "?":
        return "{?,??,???,????,?????,??????}"
    if char.isascii():
        return char
    return "{" + ",".join(sorted({unicodedata.normalize(form, one) for form in ("NFC", "NFD")
                                  for one in (char, char.lower(), char.upper(), char.casefold(), _ALSO.get(char, char))})) + "}"


class Paths:
    def __init__(self, roots: Iterable[str | os.PathLike[str]], *, refuse: Iterable[str] = (),
                 also_read: Path | None = None) -> None:
        """Relative paths start at the first root. `also_read`: the folder of
        kept outputs, for reading only."""
        self.roots = tuple(dict.fromkeys(Path(os.path.realpath(root)) for root in roots))
        if not self.roots or not all(root.is_dir() for root in self.roots):
            raise ValueError("every root must be a folder that exists")
        self.also_read = Path(os.path.realpath(also_read)) if also_read else None
        self.refused = tuple(map(_folded, (*REFUSED, *refuse)))
        # ripgrep gets them too, and reads brackets and braces in its own way.
        if any(not pattern.strip() or set(pattern) & set("/\\[]{}\0") for pattern in self.refused):
            raise ValueError('a refused name is one name, such as "*.sqlite", without "/", '
                             "brackets or braces")
        self._refused = re.compile("|".join(map(fnmatch.translate, self.refused)))
        self.refused_globs = tuple("".join(map(_any_form, unicodedata.normalize("NFC", pattern)))
                                   for pattern in (*REFUSED, *refuse))

    @property
    def home(self) -> Path:
        return self.roots[0]

    def refused_name(self, parts: Iterable[str]) -> str | None:
        for part in parts:
            if self._refused.match(_folded(part)):
                return part
        return None

    def check(self, text: str, parts: Iterable[str]) -> None:
        if (name := self.refused_name(parts)) is not None:
            raise Refused(f"{text}: this server does not read '{name}'")

    def find(self, text: str, *, kept_outputs: bool = False) -> Place:
        """Where `text` leads, if it may be read."""
        if "\n" in text.strip("\n"):
            raise Wrong('a path is one line. For one call per line of an output use "each"')
        text = text.strip("\n")
        if not text or "\0" in text:
            raise Wrong("the path is empty")
        plain = os.path.normpath(self.home / text)
        found = real(plain)
        roots = [*self.roots]
        if kept_outputs and self.also_read is not None:
            roots.append(self.also_read)
        for root in roots:
            if (parts := below(found, root)) is not None:
                self.check(text, parts)
                # The name of a link counts too, not only what it leads to.
                self.check(text, below(Path(plain), root) or ())
                return Place(root, parts)
        raise Refused(f"{text} is outside the folders this server reads: "
                      + ", ".join(map(str, self.roots)))

    def holds(self, path: Path) -> bool:
        """Whether someone who can write in the roots can decide what `path`
        is: the file, or a folder or link on the way to it, is in one."""
        at, left, links = Path("/"), [*reversed(path.absolute().parts[1:])], 0
        while left:
            part = left.pop()
            step = at.parent if part == ".." else at / part
            if any(root in step.parents for root in self.roots):
                return True
            if step.is_symlink() and links < 40:
                links += 1
                target = Path(os.readlink(step))
                left += reversed(target.parts[1:] if target.is_absolute() else target.parts)
                at = Path("/") if target.is_absolute() else at
            else:
                at = step
        return False

    def show(self, path: Path) -> str:
        """As the model can use it again: relative to the first root if it is
        in there."""
        parts = below(path, self.home)
        return str(path if parts is None else Path(*parts))


_DIR = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
_FILE = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC


def open_place(place: Place, *, folder: bool = False) -> int:
    """An open file (or folder) at `place`. No component may be a link; a file
    must be a regular one, so nothing here can hang or act."""
    root = os.open(place.root, _DIR)
    try:
        return open_in(root, place.parts, folder=folder)
    finally:
        os.close(root)


def open_in(start: int, parts: Sequence[str], *, folder: bool = False) -> int:
    """The same from a folder that is open already, and stays open: whatever
    has been put in its place since, this is the one that was opened."""
    fd = os.open(".", _DIR, dir_fd=start)
    try:
        last = len(parts) - 1
        for at, part in enumerate(parts):
            step = os.open(part, _DIR if folder or at < last else _FILE, dir_fd=fd)
            os.close(fd)
            fd = step
        kind = os.fstat(fd).st_mode
        if folder != stat.S_ISDIR(kind) or not (folder or stat.S_ISREG(kind)):
            raise Wrong(f"{parts[-1] if parts else 'this'} is not a " + ("folder" if folder else "regular file"))
    except BaseException:
        os.close(fd)
        raise
    return fd
