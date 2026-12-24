"""Parts - what a head can wear: hats, hair, beards, brows and glasses.

    fit = Fit(form, head, detail, Wears(hat="flat", haircut="short", beard="chops", glasses="round"))
    wear(fit)

A part is one function that lays its grids on a :class:`Fit` and says which bones they follow. It
brings its own regions, and :data:`STUFF` says what each of those is made of: one entry colours the
creator page and paints the shipped texture. To add a part, write its function and give it a name on
:data:`SHELF`; the recipe, the page and the tests all read the shelf.

Parts fit each other because they meet at agreed places and nowhere else: see
:mod:`modelgen.parts.fit`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, fields, replace

from modelgen.face import Face
from modelgen.form import Form
from modelgen.head import head_of
from modelgen.parts import beards, glasses, hair, hats
from modelgen.parts.fit import Fit, Wears
from modelgen.parts.stuff import STUFF, Stuff

__all__ = ["BARE", "SHELF", "STUFF", "Fit", "Stuff", "Style", "Wears", "bust", "covered", "dressed_as", "key_of", "wear", "wears_of"]


@dataclass(frozen=True)
class Style:
    say: str                                     # what the page calls it
    make: Callable[[Fit], object] | None = None


SHELF: dict[str, dict[str, Style]] = {
    "hat": {"none": Style("No hat"), "watch": Style("Watch cap", hats.watch), "bobble": Style("Bobble hat", hats.bobble), "flat": Style("Flat cap", hats.flat),
            "peaked": Style("Peaked cap", hats.peaked), "souwester": Style("Sou’wester", hats.souwester), "straw": Style("Straw hat", hats.straw)},
    "haircut": {"none": Style("None"), "horseshoe": Style("Round the sides", hair.horseshoe), "cropped": Style("Cropped", hair.cropped), "short": Style("Side parting", hair.short),
                "mop": Style("Mop", hair.mop), "curls": Style("Curls", hair.curls), "bob": Style("Bob", hair.bob), "bun": Style("Bun", hair.bun),
                "tail": Style("Ponytail", hair.tail), "plaits": Style("Plaits", hair.plaits)},
    "beard": {"none": Style("Clean shaven"), "stubble": Style("Stubble"), "moustache": Style("Moustache", beards.moustache), "chin": Style("Chin", beards.chin),
              "chops": Style("Whiskers", beards.chops), "short": Style("Short beard", beards.short), "full": Style("Full beard", beards.full)},
    "brows": {"none": Style("None"), "fine": Style("Fine", lambda fit: fit.head.brows(fit.form, fit.detail, full=0.60)), "plain": Style("Plain", lambda fit: fit.head.brows(fit.form, fit.detail)),
              "awnings": Style("Awnings", lambda fit: fit.head.brows(fit.form, fit.detail, full=1.18, tuft=1.0))},
    "glasses": {"none": Style("None"), "round": Style("Round", glasses.round_), "square": Style("Square", glasses.square), "half": Style("Half-moon", glasses.half)},
}
BARE = Wears(hat="none", haircut="none", beard="none", glasses="none")      # and brows, without which a face says nothing
assert tuple(SHELF) == tuple(f.name for f in fields(Wears))


def wears_of(plain: dict[str, str], base: Wears = Wears()) -> Wears:
    """``base`` with some choices changed. A name not on its shelf is a KeyError that says what is."""
    for kind, name in plain.items():
        if name not in SHELF[kind]:
            raise KeyError(f"there is no {kind} called {name!r}; there are {', '.join(SHELF[kind])}")
    return replace(base, **plain)


def key_of(wears: Wears) -> str:
    """One word for one combination: everybody who shares it shares a mesh."""
    return "-".join(getattr(wears, kind) for kind in SHELF)


def dressed_as(key: str) -> Wears:
    """The combination a key stands for."""
    names = str(key).split("-")
    if len(names) != len(SHELF):
        raise KeyError(f"{key!r} is not a combination")
    return wears_of(dict(zip(SHELF, names)))


def covered(wears: Wears) -> bool:
    """Is the top of the head out of sight, and so not worth making?"""
    return wears.hat != "none" or wears.haircut not in ("none", "horseshoe")


def wear(fit: Fit, kinds=tuple(SHELF)) -> None:
    for kind in kinds:
        make = SHELF[kind][getattr(fit.wears, kind)].make
        if make:
            make(fit)


def bust(face: Face | None = None, wears: Wears = Wears(), detail: int = 0, name: str = "Bust") -> Form:
    """A head and what is on it, for looking at."""
    form, head = Form(name), head_of(face or Face())
    head.lay(form, detail, iris="iris", first_row=4 if covered(wears) else 0)
    wear(Fit(form, head, detail, wears))
    return form
