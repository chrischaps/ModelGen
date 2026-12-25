"""Recipe - somebody, as one small file.

    name = "Nan"
    locked = ["tip_size"]

    [face]
    age = 84
    mouth_corners = 1

    [body]
    height = 0.96

    [skin]
    freckles = 0.4

    [wears]
    hat = "none"
    haircut = "bun"
    beard = "none"
    glasses = "half"
    over = "apron"
    bottom = "skirt"
    shoes = "shoes"

    [colours]
    coat = "#a5421f"

The creator page, a script and a text editor all write the same file, and
``scripts/generate_keeper.py -- --recipe`` builds from it. Only what was changed is written, so
a recipe reads as a description. ``locked`` lists what nothing but its owner's hand may move.
Colours are written as they look on a screen; Blender and Flint are given them as light.
"""

from __future__ import annotations

import json
import re
import time
import tomllib
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path

from modelgen.face import CONTROLS, Face
from modelgen.generators.keeper import BODY, SKIN, KeeperSpec
from modelgen.parts import SHELF, wears_of

COLOURS = ("skin", "hair", "iris", "cap", "sweater", "coat", "trousers", "boots", "frames")
PLAIN = KeeperSpec(face=Face())
# Names Windows will not give a file, whatever comes after the dot.
TAKEN = {"con", "prn", "aux", "nul", *(f"{d}{n}" for d in ("com", "lpt") for n in range(10))}


class RecipeError(ValueError):
    """Something in a recipe that nobody can be made from, in words for whoever wrote it."""


def hexed(light) -> str:
    """A colour as it looks on a screen, from amounts of light (0..1)."""
    seen = (12.92 * c if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055 for c in (min(1.0, max(0.0, c)) for c in light))
    return "#" + "".join(f"{round(255 * c):02x}" for c in seen)


def light_of(text: str) -> tuple[float, float, float]:
    """Amounts of light from ``#rrggbb``."""
    if not isinstance(text, str) or not re.fullmatch(r"#[0-9a-fA-F]{6}", text):
        raise RecipeError(f"{text!r} is not a colour; write one like #a5421f")
    seen = (int(text[k: k + 2], 16) / 255 for k in (1, 3, 5))
    return tuple(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in seen)


def _number(name: str, value) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value != value:
        raise RecipeError(f"{name} should be a number, not {value!r}")
    return float(value)


def _known(kind: str, given, names) -> dict:
    if not isinstance(given, Mapping):
        raise RecipeError(f"{kind} should be a table of names and values")
    strange = sorted(set(given) - set(names))
    if strange:
        raise RecipeError(f"there is no {kind} called {', '.join(strange)}")
    return dict(given)


@dataclass(frozen=True)
class Recipe:
    name: str = ""
    spec: KeeperSpec = PLAIN
    locked: tuple[str, ...] = ()

    # --- to and from plain values -------------------------------------------------------------

    @classmethod
    def of(cls, plain: Mapping) -> "Recipe":
        """From nested plain values, as TOML and JSON give them. Values past a control's end
        are held to it; names nobody knows are refused, so a slip of the pen is not lost."""
        plain = _known("part of a recipe", plain, ("name", "locked", "face", "body", "skin", "wears", "colours"))
        name = plain.get("name", "")
        if not isinstance(name, str) or len(name) > 60:
            raise RecipeError("a name is up to 60 letters")
        face = _known("face control", plain.get("face", {}), CONTROLS)
        body = _known("body control", plain.get("body", {}), (*BODY, "beard"))
        skin = _known("skin control", plain.get("skin", {}), SKIN)
        wears = _known("thing to wear", plain.get("wears", {}), SHELF)
        if "beard" in body:                                # as recipes were written before there was a choice of them
            old = body.pop("beard")
            if not isinstance(old, bool):
                raise RecipeError("beard is true or false under [body]; under [wears] it has a name")
            wears.setdefault("beard", "full" if old else "none")
        for kind, choice in wears.items():
            if not isinstance(choice, str) or choice not in SHELF[kind]:
                raise RecipeError(f"there is no {kind} called {choice!r}; there are {', '.join(SHELF[kind])}")
        colours = _known("colour", plain.get("colours", {}), COLOURS)
        locked = plain.get("locked", [])
        if not isinstance(locked, (list, tuple)) or not all(isinstance(n, str) for n in locked):
            raise RecipeError("locked is a list of names")
        _known("control to lock", dict.fromkeys(locked), (*CONTROLS, *BODY, *SKIN, *SHELF, *COLOURS))
        spec = replace(PLAIN, face=Face.of({k: _number(k, v) for k, v in face.items()}), wears=wears_of(wears, PLAIN.wears),
                       **{k: BODY[k].hold(_number(k, v)) for k, v in body.items()},
                       **{k: SKIN[k].hold(_number(k, v)) for k, v in skin.items()}, **{k: light_of(v) for k, v in colours.items()})
        return cls(" ".join(name.split()), spec, tuple(dict.fromkeys(locked)))

    def plain(self) -> dict:
        """Nested plain values: only what differs from an ordinary keeper's plan."""
        body, skin = ({k: round(getattr(self.spec, k), 4) for k in of if abs(getattr(self.spec, k) - getattr(PLAIN, k)) > 1e-6} for of in (BODY, SKIN))
        wears = {k: getattr(self.spec.wears, k) for k in SHELF if getattr(self.spec.wears, k) != getattr(PLAIN.wears, k)}
        face = {k: round(v, 4) for k, v in self.spec.face.given if abs(v - CONTROLS[k].rest) > 1e-6}
        return {"name": self.name, "locked": list(self.locked), "face": face, "body": body, "skin": skin, "wears": wears,
                "colours": {k: hexed(getattr(self.spec, k)) for k in COLOURS if hexed(getattr(self.spec, k)) != hexed(getattr(PLAIN, k))}}

    # --- to and from a file -------------------------------------------------------------------

    def text(self) -> str:
        plain = self.plain()
        say = lambda v: json.dumps(v, ensure_ascii=False) if not isinstance(v, float) else f"{v:g}"      # noqa: E731  a TOML string is a JSON one
        out = ["# Somebody made with ModelGen. Edit this by hand or with: python tools/creator.py", f"name = {say(plain['name'])}"]
        out += [f"locked = {say(plain['locked'])}"] if plain["locked"] else []
        for table in ("face", "body", "skin", "wears", "colours"):
            if plain[table]:
                out += ["", f"[{table}]", *(f"{k} = {say(v)}" for k, v in plain[table].items())]
        return "\n".join(out) + "\n"

    @classmethod
    def read(cls, path: str | Path) -> "Recipe":
        try:
            return cls.of(tomllib.loads(Path(path).read_text(encoding="utf-8")))
        except (tomllib.TOMLDecodeError, RecipeError, UnicodeDecodeError) as wrong:
            raise RecipeError(f"{Path(path).name}: {wrong}") from wrong

    def write(self, folder: str | Path) -> Path:
        """Save as ``folder/<stem>.toml``; a save that fails half way leaves the old file whole."""
        path = Path(folder) / f"{self.stem}.toml"
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and path.read_bytes() == self.text().encode():
            return path
        fresh = path.with_suffix(".toml.new")
        fresh.write_bytes(self.text().encode())
        for patience in (0.05, 0.1, 0.2, 0.4, 0.8, None):
            try:
                fresh.replace(path)
                break
            except PermissionError:                    # Windows: something is still reading the one just saved
                if patience is None:
                    fresh.unlink(missing_ok=True)
                    raise
                time.sleep(patience)
        return path

    # --- what they are called -----------------------------------------------------------------

    @property
    def asset(self) -> str:
        """The name their file, bones and clips carry: letters and digits, each word with a capital."""
        flat = unicodedata.normalize("NFKD", self.name).encode("ascii", "ignore").decode()
        words = re.findall(r"[A-Za-z0-9]+", flat.replace("'", ""))
        asset = "".join(w[0].upper() + w[1:] for w in words)
        if not asset or not asset[0].isalpha() or asset.lower() in TAKEN:
            raise RecipeError("give them a name first, starting with a letter from A to Z" if not asset else f"{self.name!r} can't be used as a file name; try another")
        return asset

    @property
    def stem(self) -> str:
        return self.asset.lower()