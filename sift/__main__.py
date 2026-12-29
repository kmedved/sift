"""What sift can do, as installed: a map, topic cards with live signatures, and a search.

    python -m sift                    the version and the map
    python -m sift TOPIC              a card and the signatures of its names
    python -m sift --api NAME         the signature and docstring of a public name or method
    python -m sift --search TEXT      names, signatures, docstrings and cards that have all of these words

The texts are ``DISCOVER.md`` and ``topics/*.md`` in this package. The ``names`` block at the end of each card lists
its public names by module. The map and the text of a card print without numba, pandas or scikit-learn; signatures,
``--api`` and ``--search`` import the modules that they describe.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from importlib import import_module
from importlib.resources import files
from pathlib import Path
from typing import Any, Iterator

from . import __version__

_TEXTS = files(__package__)
_FENCE = re.compile(r"^```([^\n]*)\n(.*?)^```$", re.M | re.S)
_NAMES = re.compile(r"^```names\n(.*?)^```\n?", re.M | re.S)


def build() -> str:
    """``sift VERSION @ COMMIT (wheel)`` or ``(editable)``, for the files that are imported here."""
    import json
    import subprocess
    from importlib.metadata import distributions

    root, commit = Path(__file__).resolve().parents[1], "unknown"
    editable = (root / ".git").exists()
    if editable:
        try:
            describe = ["git", "-C", str(root), "describe", "--always", "--dirty", "--abbrev=7", "--exclude=*"]
            commit = subprocess.run(describe, capture_output=True, text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            pass
    else:  # by location, because the current directory may have metadata of another copy
        for found in distributions(name="sift-feature-selection"):
            if Path(str(found.locate_file(""))).resolve() == root:
                source = json.loads(found.read_text("direct_url.json") or "{}")
                commit = source.get("vcs_info", {}).get("commit_id", commit)[:7]
    return f"sift {__version__} @ {commit} ({'editable' if editable else 'wheel'})"


def read_map() -> str:
    return (_TEXTS / "DISCOVER.md").read_text(encoding="utf-8")


def read_topics() -> dict[str, str]:
    """The cards by name, in the order of the map."""
    cards = {each.name[:-3]: each for each in (_TEXTS / "topics").iterdir() if each.name.endswith(".md")}
    order = re.findall(r"^- `([\w-]+)`:", read_map(), re.M)
    return {name: cards[name].read_text(encoding="utf-8") for name in sorted(cards, key=[*order, *cards].index)}


def names_of(card: str) -> list[tuple[str, str]]:
    """The ``(module, name)`` pairs that a card lists, where a name may be ``Class.method``."""
    lines = [line.partition(":") for block in _NAMES.findall(card) for line in block.splitlines()]
    return [(module, name) for module, _, names in lines for name in names.split()]


def resolve(module: str, name: str) -> Any:
    thing: Any = import_module(module)
    for part in name.split("."):
        thing = getattr(thing, part)
    return thing


def signature(name: str, thing: Any, *, method: bool = False) -> str:
    """The name with its arguments and defaults of today. ``...`` stands for a default without a literal."""
    import inspect

    try:
        found = inspect.signature(thing)
    except (TypeError, ValueError):  # a constant, or a class without one
        return name
    parameters = [each for each in found.parameters.values() if not each.name.startswith("_")][method:]
    for i, each in enumerate(parameters):
        literal = each.default is each.empty or " at 0x" not in repr(each.default)
        parameters[i] = each.replace(annotation=each.empty, default=each.default if literal else ...)
    text = str(found.replace(parameters=parameters, return_annotation=inspect.Signature.empty))
    return name + text.replace("=Ellipsis", "=...")


def signature_of(module: str, name: str) -> str:
    import inspect

    owner, _, last = name.rpartition(".")
    plain = bool(owner) and inspect.isfunction(inspect.getattr_static(resolve(module, owner), last))
    return signature(name, resolve(module, name), method=plain)


def methods_of(name: str, thing: Any) -> list[str]:
    """``Class.method`` for the public methods of a class of sift, inherited ones included."""
    import inspect

    if not inspect.isclass(thing):
        return []
    ours = [vars(base) for base in reversed(thing.__mro__) if base.__module__.startswith("sift")]
    members = {key: value for each in ours for key, value in each.items() if not key.startswith("_")}
    return [
        f"{name}.{key}" for key, value in members.items()
        if isinstance(value, (classmethod, staticmethod)) or inspect.isfunction(value)
    ]


def docstring(thing: Any) -> str:
    """Its own docstring, not one that a class inherits or that ``dataclass`` made."""
    import inspect

    text = (vars(thing) if inspect.isclass(thing) else {"__doc__": thing.__doc__}).get("__doc__") or ""
    made = inspect.isclass(thing) and text.startswith(f"{thing.__name__}(")
    return inspect.cleandoc(text) if callable(thing) and not made else ""


def homes() -> dict[str, tuple[str, str]]:
    """The module and the topic of every public name."""
    listed = ((name, module, topic) for topic, card in read_topics().items() for module, name in names_of(card))
    return {name.partition(".")[0]: (module, topic) for name, module, topic in reversed([*listed])}


def topic(card: str) -> Iterator[str]:
    yield _NAMES.sub("", card).rstrip()
    yield "\n## Signatures, read from this build\n"
    module = None
    for home, each in names_of(card):
        if home != module:
            module = home
            yield f"{module}:"
        yield f"  {signature_of(home, each)}"


def find(name: str) -> list[tuple[str, str, str]]:
    """The ``(module, name, topic)`` of a public name, a method, or a method's name alone."""
    known = homes()
    tail = re.sub(r"^sift\.(?:[a-z_]+\.)*(?=\w)", "", name)
    first, _, rest = tail.partition(".")
    if first in known:
        module, where = known[first]
        there = not rest or hasattr(resolve(module, first), rest)
        return [(module, tail, where)] if there else []
    owners = ((each, module, where) for each, (module, where) in known.items())
    return [
        (module, method, where) for each, module, where in owners
        for method in methods_of(each, resolve(module, each)) if method == f"{each}.{tail}"
    ]


def api(module: str, name: str, where: str) -> Iterator[str]:
    thing = resolve(module, name)
    yield f"from {module} import {name.partition('.')[0]}  # topic: {where}\n"
    yield signature_of(module, name)
    if text := docstring(thing):
        yield "\n" + text
    if not callable(thing):
        yield f"= {thing!r}"
    for each in methods_of(name, thing):
        yield f"\n{signature_of(module, each)}"
        if text := docstring(resolve(module, each)):
            yield f"    {text.splitlines()[0]}"


def search(text: str) -> Iterator[str]:
    words = text.lower().split()
    named, described = [], []
    for name, (module, where) in homes().items():
        for each in (name, *methods_of(name, resolve(module, name))):
            thing = resolve(module, each)
            doc = docstring(thing)
            line = f"{module}: {each} [{where}]  {doc.partition(chr(10))[0]}".rstrip()
            if all(word in each.lower() for word in words):
                named.append(line)
            elif all(word in f"{signature_of(module, each)} {doc}".lower() for word in words):
                described.append(line)
    passages = []
    for name, card in {"map": read_map(), **read_topics()}.items():
        section = ""
        for part in re.split(r"\n(?=\n|#|- |\| |\d+\. )", _FENCE.sub("", card)):
            section = part.strip("# \n") if part.lstrip().startswith("#") else section
            if all(word in part.lower() for word in words):
                passages.append(f"[{name}] {section}: {' '.join(part.split())}")
    for title, found in ("Names", named), ("Cards", passages), ("Signatures and docstrings", described):
        if found:
            yield f"{title} ({len(found)})"
            yield from (f"  {line}" for line in found[:25])
    if not (named or passages or described):
        yield f"Nothing has {text!r}. Try one word, or a synonym from the map: python -m sift"


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m sift", description=__doc__.partition("\n")[0])
    parser.add_argument("topic", nargs="?", help=f"a card of the map: {', '.join(read_topics())}")
    parser.add_argument("--api", metavar="NAME", help="signature and docstring of a public name or method")
    parser.add_argument("--search", metavar="TEXT", nargs="+", help="names, docstrings and cards with these words")
    given = parser.parse_args(arguments)
    print(build() + "\n")
    if given.search:
        print("\n".join(search(" ".join(given.search))))
    elif given.api:
        found = find(given.api)
        if not found:
            from difflib import get_close_matches

            listed = {name.rpartition(".")[2] for card in read_topics().values() for _, name in names_of(card)}
            near = get_close_matches(given.api.rpartition(".")[2], {*homes(), *listed}, n=5)
            print(f"No public name {given.api!r}. {'Near: ' + ', '.join(near) + '. ' if near else ''}Try --search.")
            return 1
        print("\n\n".join("\n".join(api(*each)) for each in found))
    elif given.topic:
        cards, name = read_topics(), given.topic.lower().replace("_", "-").removesuffix(".md")
        if name not in cards:
            print(f"No topic {given.topic!r}. Topics: {', '.join(cards)}. Or: --search {given.topic}")
            return 1
        for line in topic(cards[name]):
            print(line, flush=True)  # the card at once; its signatures wait for numba and scikit-learn
    else:
        print(read_map().rstrip())
    return 0


if __name__ == "__main__":
    try:
        code = main()
        sys.stdout.flush()
    except BrokenPipeError:  # the reader, such as head, had enough
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        code = 0
    sys.exit(code)
