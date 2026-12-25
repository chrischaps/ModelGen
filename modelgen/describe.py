"""Describe - somebody in words, set down as a recipe.

    python -m modelgen.describe "a retired boxer who bakes"
    python -m modelgen.describe "older, kinder" --from boxer.toml

The words go to Claude, through the ``claude`` command on this computer, with a list of the controls
(:func:`brief`) and whoever there is now. What comes back is held to those controls' names and ranges
before anything is made of it (:func:`made`): it is a recipe like any other, so it can be read, moved,
locked and undone. Claude is given no tools and no files, and whatever is locked is kept here, not
merely asked for.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

from modelgen import cast
from modelgen.face import CONTROLS, Face
from modelgen.generators.keeper import BODY, SKIN
from modelgen.parts import SHELF
from modelgen.recipe import COLOURS, Recipe, RecipeError, hexed, light_of
from modelgen.sculpt import eased, faults

MODEL, EFFORT = "opus", "low"
LONGEST = 600               # letters: a description, not a story
MODELS = ("fable", "opus", "sonnet", "haiku")       # what the claude command calls the newest of each
EFFORTS = {"low": 90, "medium": 120, "high": 240, "xhigh": 420, "max": 600}          # and how many seconds each may take
GROWN = 18
PARTS = ("face", "body", "skin", "wears", "colours")
SHOWN = ("admiral", "singer", "pip")          # members of the cast given as examples


class Unheard(Exception):
    """Claude could not be asked, or said nothing that can be used; in words for whoever asked."""


# --- What Claude is told ----------------------------------------------------------------------------


@lru_cache(1)
def brief() -> str:
    """The controls, as somebody who has never seen the page would need them explained."""
    control = lambda c: f"- {c.name}: {c.low:g} is {c.less}, {c.high:g} is {c.more}" + (f"; ordinary is {c.rest:g}" if c.rest else "")      # noqa: E731
    groups: dict[str, list[str]] = {}
    for c in CONTROLS.values():
        groups.setdefault(c.group, []).append(control(c))
    broad = groups.pop("person")
    fine = "\n".join(line for group, rows in groups.items() for line in (f"{group}:", *rows))
    shelves = "\n".join(f"- {kind}: " + ", ".join(f"{name} ({style.say.lower()})" for name, style in shelf.items()) for kind, shelf in SHELF.items())
    swatches = {"skin": cast.SKINS, "hair": cast.HAIRS + cast.GREYS, "iris": cast.IRISES, "sweater": cast.KNITS, "coat": cast.COATS, "trousers": cast.CLOTHS, "boots": cast.RUBBERS}
    examples = "\n".join(f"{name}: " + json.dumps({k: v for k, v in Recipe("", cast.member(name)).plain().items() if k in PARTS}) for name in SHOWN)
    return f"""You make people for a game: stylised figures in a harbour village, somewhere between The Sims and a picture book. Somebody describes a person in a few words, and you decide who that is by setting controls. You answer only with those settings.

# The person
Broad controls, under "face". Each moves many of the fine ones, and the fine ones are added on top:
{chr(10).join(broad)}

Fine controls, also under "face". Left out, they are ordinary (0):
{fine}

Under "body":
{chr(10).join(control(c) for c in BODY.values())}

Under "skin" (its colour is under "colours"):
{chr(10).join(control(c) for c in SKIN.values())}

Under "wears", one name each:
{shelves}

Under "colours", as #rrggbb: skin, hair (beard and brows too), iris, cap (whatever hat), sweater (whatever is worn as the top; on the breton it is the stripes), coat (whatever goes over the top), trousers (trousers, shorts or skirt), boots (whatever is on the feet), frames (spectacles).
Colours are matt and a little faded, like paint left out in the weather. These sit well together:
{chr(10).join(f"- {k}: {' '.join(v)}" for k, v in swatches.items())}

# How to make somebody
- Start with the broad controls. They do most of the work: at 70 the bags, folds, jowls and wrinkles are there already, so don't add them again.
- Then find the four to ten fine controls that make this person and nobody else, and commit to them: 0.6 to 1 where it matters. Leave the others out. A face with everything moved a little is nobody.
- Two people described differently should be told apart across a street: by skull, jaw, nose and outline first, and by hat and colour last.
- Think what their life did to them. A boxer's nose has been broken; somebody who has laughed for sixty years has it round the eyes.
- Expression is made of mouth_corners, brow_angle, brow_height and eye_open. Kind is corners up, outer brows down a little, softer. Stern is the other way. A moustache or a full beard hides the mouth, so somebody known for their smile is better without.
- Children: height is about 0.62 at four, 0.74 at eight, 0.86 at thirteen; head up to 1.6; bust and hips are 0 for anybody under {GROWN}.
- Trade, age and manner say nothing about somebody's skin, sex or origin. Where the words leave those open, or the name, or the colour of one thing they have on, go by what was "thrown for" you, so that the village isn't all one family; where the words or somebody's age settle it, ignore the throw. It is only ever for somebody new.
- Clothes are what they would really have on, seen from across the harbour: at most one surprise.

# New, or the same
You are given what was asked, who there is now, and what is locked.
- "who" is "new" when the words describe a person: set everything that matters, all of "wears", and all of "colours". "name" is the name in the words, or a first name you give them.
- "who" is "same" when the words ask for a change to whoever there is now ("older, kinder", "give her a hat", "less so"). Answer only with the controls that change, at their new values. Nothing that was not asked for may move. "A bit" is about 0.2 on a control, a plain request 0.4 or more; the change has to be seen. Older by itself is ten to twenty years, and hair may go grey with it. Leave "name" empty unless they ask for another one.
- If "who" is already decided in what you are given, keep to it.
- What is locked will stay as it is whatever you say. Work around it.

# What you say
- "said": one or two short plain sentences to whoever asked: who this is, or what you changed and why it suits. If the words settle it (a woman, his, grandad) say "she" or "he" throughout, otherwise "they". Never name a control or a number.
- "missing": only when something asked for can't be made with these controls (a parrot, an eyepatch, a tattoo): name it in a few words, and do the rest. Otherwise leave it empty.

# Three people already in the village, as examples of how far to go
{examples}
"""


@lru_cache(1)
def schema() -> dict:
    """The only shape an answer can have."""
    table = lambda of: {"type": "object", "additionalProperties": False, "properties": of}                    # noqa: E731
    return {**table({"who": {"enum": ["new", "same"]}, "name": {"type": "string"}, "said": {"type": "string"}, "missing": {"type": "string"},
                     "face": table({n: {"type": "number"} for n in CONTROLS}), "body": table({n: {"type": "number"} for n in BODY}), "skin": table({n: {"type": "number"} for n in SKIN}),
                     "wears": table({kind: {"enum": list(shelf)} for kind, shelf in SHELF.items()}), "colours": table({c: {"type": "string"} for c in COLOURS})}),
            "required": ["who", "name", "said", *PARTS]}


def question(words: str, recipe: Recipe, who: str | None = None, last: Mapping | None = None, dice: random.Random | None = None) -> str:
    """What is asked, with whoever there is now written out in full. Asked twice, Claude tends to think of the same
    person twice, so whatever the words leave open is thrown for here."""
    dice = dice or random.Random()
    spec = recipe.spec
    now = {"face": {n: round(spec.face[n], 2) for n in CONTROLS if spec.face[n] != CONTROLS[n].rest or CONTROLS[n].group == "person"},
           "body": {n: round(getattr(spec, n), 2) for n in BODY}, "skin": {n: round(getattr(spec, n), 2) for n in SKIN}, "wears": {k: getattr(spec.wears, k) for k in SHELF}, "colours": {c: hexed(getattr(spec, c)) for c in COLOURS}}
    asked = {"asked": words, "who": who or "for you to decide", "now": {"name": recipe.name, **now}, "locked": list(recipe.locked),
             "thrown for": {"name begins with one of": dice.sample("ABCDEFGHIJKLMNOPRSTVWZ", 3), "skin": dice.choice(cast.SKINS), "something they have on": dice.choice(cast.KNITS + cast.COATS)}}
    if last:
        asked["asked just before"] = last
    return json.dumps(asked, ensure_ascii=False)


# --- What is made of the answer ----------------------------------------------------------------------


@dataclass(frozen=True)
class Described:
    """Who came back. ``chosen`` is every control that was set and took effect."""

    recipe: Recipe
    who: str
    said: str
    missing: str
    chosen: tuple[str, ...]
    softened: bool = False


def _value(recipe: Recipe, name: str):
    spec = recipe.spec
    return spec.face[name] if name in CONTROLS else getattr(spec.wears, name) if name in SHELF else getattr(spec, name)


def made(answer: Mapping, recipe: Recipe, who: str | None = None) -> Described:
    """Somebody from an answer. Nothing in it is trusted: names nobody knows and values that are not
    values are left out, the rest is held to each control's ends, and what is locked is not touched."""
    if not isinstance(answer, Mapping):
        raise Unheard("The answer wasn't a person. Try saying it another way.")
    who = who or ("same" if answer.get("who") == "same" else "new")
    known = {"face": CONTROLS, "body": BODY, "skin": SKIN, "wears": SHELF, "colours": COLOURS}
    given: dict[str, dict] = {}
    for part, names in known.items():
        table = answer.get(part)
        given[part] = {n: v for n, v in table.items() if n in names and _sound(part, n, v)} if isinstance(table, Mapping) else {}
    name = _words(answer.get("name"), 60)
    if not any(given.values()) and not (name and who == "same"):
        raise Unheard(_words(answer.get("said")) or "Nothing came of that. Try saying it another way.")

    base = recipe
    if who == "new":                                      # whatever was left unsaid is filled in as it is for any stranger of that age
        face = Face.of(given["face"])
        stranger = cast.dressed(face, random.Random(json.dumps(given, sort_keys=True)).randrange(1 << 30))
        base = Recipe("", stranger)
    plain = base.plain()
    said = {**plain, "locked": [], **{part: {**plain[part], **given[part]} for part in PARTS}}
    if said["face"].get("age", CONTROLS["age"].rest) < GROWN:
        said["body"] = {n: v for n, v in said["body"].items() if n not in ("bust", "hips")}
    spec = Recipe.of(said).spec
    kept = {n: _value(recipe, n) for n in recipe.locked}
    spec = replace(spec, face=spec.face.but(**{n: v for n, v in kept.items() if n in CONTROLS}), wears=replace(spec.wears, **{n: v for n, v in kept.items() if n in SHELF}),
                   **{n: v for n, v in kept.items() if n not in CONTROLS and n not in SHELF})
    sound = eased(spec.face, recipe.locked) if faults(spec.face) else spec.face
    there = Recipe(name or base.name, replace(spec, face=sound), recipe.locked)
    before = Recipe() if who == "new" else recipe
    chosen = [n for part in PARTS for n in given[part] if n not in recipe.locked and (who == "new" and part in ("wears", "colours") or _value(there, n) != _value(before, n))]
    return Described(there, who, _words(answer.get("said")), _words(answer.get("missing")), tuple(chosen), sound != spec.face)


def _words(text, longest: int = 400) -> str:
    return " ".join(text.split())[:longest].strip() if isinstance(text, str) else ""


def _sound(part: str, name: str, value) -> bool:
    if part in ("face", "body", "skin"):
        return isinstance(value, (int, float)) and not isinstance(value, bool) and value == value
    if part == "wears":
        return isinstance(value, str) and value in SHELF[name]
    try:
        light_of(value)
    except RecipeError:
        return False
    return True


# --- Asking -----------------------------------------------------------------------------------------


def program() -> str | None:
    return shutil.which("claude")


def _end(process: subprocess.Popen) -> None:
    """Stop it and whatever it started: on Windows the command may be a wrapper, and what does the work outlives it."""
    if os.name == "nt" and process.poll() is None:
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(process.pid)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    if process.poll() is None:
        process.kill()


class Claude:
    """The ``claude`` command, asked one thing at a time."""

    def __init__(self, model: str = MODEL, effort: str = EFFORT):
        self.model, self.effort = model, effort
        self.running: subprocess.Popen | None = None
        self.lock = threading.Lock()
        self.hushed = False

    def __call__(self, asked: str, model: str | None = None, effort: str | None = None) -> Mapping:
        """The words go in as input, never as part of the command, and it runs in an empty folder with no tools,
        none of this computer's settings, and nothing kept afterwards."""
        claude, model, effort = program(), model or self.model, effort or self.effort
        if not claude:
            raise Unheard("Describing somebody needs the claude command, and it isn't on this computer's path.")
        if not self.lock.acquire(timeout=5):                    # the last one may still be on its way out
            raise Unheard("Still thinking about the last one.")
        try:
            self.hushed = False
            with tempfile.TemporaryDirectory(prefix="describe-", ignore_cleanup_errors=True) as empty:
                told = Path(empty) / "brief.txt"
                told.write_text(brief(), encoding="utf-8")
                self.running = subprocess.Popen(
                    [claude, "--print", "--model", model, "--effort", effort, "--system-prompt-file", str(told), "--json-schema", json.dumps(schema()), "--output-format", "json",
                     "--tools", "", "--safe-mode", "--strict-mcp-config", "--no-session-persistence"],
                    cwd=empty, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
                if self.hushed:                                 # told to while it was starting
                    _end(self.running)
                try:
                    out, wrong = self.running.communicate(asked, timeout=EFFORTS[effort])
                except subprocess.TimeoutExpired:
                    _end(self.running)
                    self.running.communicate()
                    raise Unheard("Claude took too long over that. Try again.") from None
            if self.hushed:
                raise Unheard("Stopped.")
            return self._heard(out, wrong)
        finally:
            self.running = None
            self.lock.release()

    @staticmethod
    def _heard(out: str, wrong: str) -> Mapping:
        try:
            said = json.loads(out)
        except ValueError:
            raise Unheard(f"Claude couldn't answer: {_words(wrong or out, 300) or 'it said nothing'}") from None
        answer = said.get("structured_output") if isinstance(said, dict) else None
        if not isinstance(answer, dict):
            raise Unheard(f"Claude couldn't answer: {_words(said.get('result'), 300) if isinstance(said, dict) else ''}".rstrip(": ") + ".")
        return answer

    def stop(self) -> None:
        self.hushed, running = True, self.running
        if running:
            _end(running)


def describe(words: str, recipe: Recipe | None = None, *, who: str | None = None, last: Mapping | None = None, ask: Callable[[str], Mapping] | None = None) -> Described:
    """Somebody new from ``words``, or ``recipe`` changed by them."""
    words = " ".join(words.split())
    if not words:
        raise Unheard("Say who they are first.")
    if len(words) > LONGEST:
        raise Unheard(f"That is more than I can hold on to. Keep it under {LONGEST} letters.")
    recipe = recipe or Recipe()
    return made((ask or Claude())(question(words, recipe, who, last)), recipe, who)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("words")
    p.add_argument("--from", dest="start", type=Path, help="a recipe to change")
    p.add_argument("--out", type=Path, help="a folder to save them in; printed if not said")
    p.add_argument("--model", default=MODEL, help=f"{', '.join(MODELS)} or a model's full name (default: %(default)s)")
    p.add_argument("--effort", default=EFFORT, choices=EFFORTS)
    args = p.parse_args()
    try:
        got = describe(args.words, Recipe.read(args.start) if args.start else None, who=None if args.start else "new", ask=Claude(args.model, args.effort))
        print(f"{got.said}{' Not possible: ' + got.missing if got.missing else ''}", file=sys.stderr)
        print(got.recipe.write(args.out) if args.out else got.recipe.text(), end="" if not args.out else "\n")
    except (Unheard, RecipeError) as wrong:
        sys.exit(str(wrong))


if __name__ == "__main__":
    main()
