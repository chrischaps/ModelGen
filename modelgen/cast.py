"""Cast - a dozen people to try the head on, and as many strangers as you like.

The twelve are the test this head was built to pass: in grey clay, with no hair and no
hats, they should plainly be twelve people. Each is written the way a person is
described, broad things first, and then what one would remember them by.
"""

from __future__ import annotations

import random

from dataclasses import replace

from modelgen.face import BROAD, CONTROLS, FINE, Face

CAST: dict[str, Face] = {
    # A net-mender's grandmother: soft, folded, amused.
    "nan": Face.of(age=84, weight=0.15, rugged=-0.6, softness=0.3, cartoon=0.5, face_length=-0.8, head_width=0.2, mouth_corners=1.0, eye_tilt=-0.9, eye_size=-0.3, nose_length=0.1, tip_size=1.0,
                   chin_out=1.0, chin_width=-0.3, cheekbone_height=0.5, cheekbone_out=1.0, mouth_width=0.6, ear_lobe=0.6, cheek_fold=0.8, uneven=0.25),
    # Seven, gap-toothed, all forehead and ears.
    "pip": Face.of(age=7, cartoon=0.5, ear_out=1.0, ear_size=0.4, eye_spacing=0.35, tip_angle=0.4, mouth_corners=0.6, cheek_full=0.2),
    # Twenty years of other people's fists.
    "boxer": Face.of(age=52, weight=0.35, rugged=1.0, cartoon=0.3, nose_crook=1.0, nose_width=0.9, bridge_height=-1.0, nose_hump=-0.5, nose_out=-0.7, bridge_width=0.8,
                     jaw_width=1.0, chin_width=0.6, face_length=-0.3, ear_size=-0.3, ear_out=0.3, eye_open=-0.4, lid_heavy=0.8, neck_width=0.7, uneven=0.5, crown_height=-0.6),
    # Tall, thin, sees everything over the top of a ledger.
    "clerk": Face.of(age=61, weight=-1.0, rugged=-0.1, softness=-0.4, cartoon=0.45, face_length=1.0, head_width=-1.0, crown_height=0.4, jaw_width=-0.8, ear_size=0.4, nose_length=0.9, nose_out=0.9, nose_hump=0.8, nose_width=-0.7,
                     mouth_width=-0.4, upper_lip=-0.7, chin_width=-0.7, brow_arch=0.8, brow_height=0.6, eye_spacing=-0.5, mouth_corners=-0.5),
    # Broad cheekbones, wide-set eyes, a level look.
    "pilot": Face.of(age=34, weight=-0.15, rugged=-0.45, softness=-0.5, cartoon=0.4, face_length=-0.4, chin_width=-0.6, head_width=0.5, cheekbone_width=1.0, cheekbone_out=1.0, cheekbone_height=0.6, eye_spacing=0.6,
                     eye_tilt=0.9, bridge_height=-0.6, nose_width=0.2, upper_lip=0.4, lower_lip=0.4, jaw_width=-0.2, brow_angle=0.4, lid_heavy=0.4, eye_depth=-0.5),
    # A baker, and he eats.
    "baker": Face.of(age=47, weight=1.0, softness=0.6, cartoon=0.7, face_length=-0.5, crown_height=-0.5, head_width=0.5, mouth_corners=0.8, tip_size=0.7, nose_length=-0.4, chin_height=-0.5, brow_height=0.5,
                     brow_arch=0.6, eye_size=-0.3, ear_out=-0.4),
    # Young, long in the jaw, not grown into his nose yet.
    "deckhand": Face.of(age=19, weight=-0.7, rugged=0.25, cartoon=0.5, face_length=0.9, head_width=-0.4, chin_height=0.8, chin_out=0.6, nose_out=0.7, nose_width=0.3, ear_out=0.8, ear_size=0.5,
                        neck_width=-0.4, neck_apple=1.0, mouth_width=0.6, lower_lip=0.5, eye_depth=0.3, brow_thick=0.5, brow_spacing=-0.5),
    # Full lips, broad nose, high round forehead; she sings.
    "singer": Face.of(age=29, weight=0.55, rugged=-0.75, softness=0.4, cartoon=0.45, head_width=0.5, face_length=-0.4, upper_lip=1.0, lower_lip=1.0, mouth_width=0.9, mouth_out=0.9, nose_width=1.0,
                      nose_out=-0.5, bridge_height=-0.8, nostril_flare=0.8, forehead_slope=-1.0, crown_height=0.5, eye_tilt=0.6, eye_size=0.3, lid_heavy=0.5, cupid_bow=0.4, cheekbone_out=0.6,
                      mouth_corners=0.5, chin_height=-0.2, neck_width=-0.3),
    # An old admiral: hooked, hollow, eyebrows like awnings.
    "admiral": Face.of(age=76, weight=-0.8, rugged=0.8, cartoon=0.5, head_width=-0.3, nose_hump=1.0, nose_out=0.8, tip_angle=-0.8, nose_length=0.4, brow_thick=1.0, brow_ridge=0.6, eye_depth=0.8,
                       chin_out=0.6, cheek_full=-0.3, mouth_corners=-0.8, ear_size=0.4, forehead_slope=0.5, brow_angle=0.5),
    # Sharp little chin, big eyes, up to something.
    "fence": Face.of(age=26, weight=-0.35, rugged=-0.8, softness=-0.3, cartoon=0.7, chin_width=-0.8, jaw_width=-0.6, eye_size=0.4, eye_tilt=0.7, tip_angle=0.7, nose_length=-0.4,
                     mouth_crook=0.8, brow_crook=0.8, brow_arch=0.5, mouth_width=0.3, ear_point=0.35, face_length=-0.3),
    # Square, plain, forty; has the keys to everything.
    "warden": Face.of(age=44, weight=0.4, rugged=0.75, softness=-0.1, cartoon=0.4, crown_height=-0.8, jaw_width=1.0, jaw_drop=0.6, chin_width=0.9, head_width=0.4, face_length=0.1, brow_arch=-0.8, brow_height=-0.4,
                      eye_size=-0.6, eye_spacing=0.2, upper_lip=-0.8, lower_lip=-0.3, mouth_width=0.2, nose_width=0.3, chin_cleft=0.8),
    # Thirteen, all of it growing at different speeds, and embarrassed.
    "sister": Face.of(age=13, weight=-0.8, rugged=-0.3, cartoon=0.45, head_width=-0.7, face_length=0.9, nose_length=0.6, nose_out=0.5, nose_width=-0.4, mouth_width=-0.2, brow_angle=-0.8, brow_height=0.5,
                      eye_tilt=-0.6, eye_size=0.2, overbite=1.0, mouth_out=0.5, chin_out=-0.8, mouth_corners=-0.3, ear_out=0.8, ear_size=0.3, neck_width=-0.6),
}


# What each of them has on, where it says something about them: hat, haircut, beard, brows, glasses.
LOOKS: dict[str, tuple[str, str, str, str, str]] = {
    "nan": ("none", "bun", "none", "fine", "half"), "pip": ("bobble", "mop", "none", "plain", "none"), "boxer": ("flat", "cropped", "stubble", "plain", "none"),
    "clerk": ("none", "horseshoe", "none", "fine", "round"), "pilot": ("none", "tail", "none", "plain", "none"), "baker": ("none", "curls", "moustache", "plain", "none"),
    "deckhand": ("watch", "mop", "none", "plain", "none"), "singer": ("none", "curls", "none", "fine", "none"), "admiral": ("peaked", "short", "chops", "awnings", "none"),
    "fence": ("straw", "bob", "none", "fine", "none"), "warden": ("souwester", "short", "short", "plain", "none"), "sister": ("none", "plaits", "none", "fine", "square"),
}
HATTED = {"warden": "#c69a3f", "admiral": "#26344a", "fence": "#e0d6c2"}        # hats that come in one colour


def anybody(seed: int, *, wild: float = 1.0) -> Face:
    """A stranger. Most people are ordinary in most ways, so a few controls go far and the
    rest stay near the middle. ``wild`` is how far."""
    dice = random.Random(seed)
    v = {"age": dice.uniform(5, 90), "weight": dice.uniform(-1, 1), "rugged": dice.uniform(-1, 1), "softness": dice.uniform(-1, 1),
         "cartoon": dice.uniform(0, 1), "uneven": dice.uniform(0, 1) ** 2}
    for name in FINE:
        v[name] = max(-1.0, min(1.0, dice.gauss(0, 0.30) * wild))
    for name in dice.sample(FINE, 8):
        v[name] = dice.uniform(-1, 1) * min(1.0, wild)
    return Face.of(v)


def extreme(seed: int) -> Face:
    """Nobody: every control at one end or the other. What the surface has to survive."""
    dice = random.Random(seed)
    v = {n: dice.choice((CONTROLS[n].low, CONTROLS[n].high)) for n in FINE}
    v |= {n: dice.uniform(CONTROLS[n].low, CONTROLS[n].high) for n in BROAD}
    return Face.of(v)


# Clothes and colouring for strangers, as they look on a screen.
SKINS = ("#f3d3c0", "#eabf9f", "#dfa988", "#c98f6b", "#b27a55", "#93603f", "#74482f", "#573423", "#3f261b")
HAIRS = ("#17120f", "#2b1c14", "#4a2e1c", "#6e4526", "#8c3f1c", "#a9743b", "#cfa562")
GREYS = ("#8d8780", "#b9b3aa", "#dcd8cf")
IRISES = ("#3b2415", "#5b3a1c", "#6d6b34", "#4d7a72", "#3f6f94", "#7f8f99")
KNITS = ("#3b4c61", "#6e6a5b", "#9c3b2b", "#c69a3f", "#e0d6c2", "#46604f", "#7a4a5e", "#2f3338", "#8fa3a8")
CLOTHS = ("#453f39", "#2f3a4c", "#5f5a4e", "#6a4a34", "#37423a")
FRAMES = ("#1d1a18", "#5a3a22", "#b08a3e", "#8d9296", "#6b2a24")
HATS = ("none", "none", "none", "none", "watch", "watch", "bobble", "flat", "peaked", "souwester", "straw")
CUTS = (("mop", "mop", "bob", "plaits", "curls", "short", "tail"), ("short", "short", "cropped", "curls", "bob", "bun", "tail", "mop"))       # the young, and the rest
BEARDS = ("full", "short", "chin", "chops", "moustache", "stubble")
RUBBERS = ("#84673c", "#2f3a33", "#c79a2e", "#34363a", "#7b3527")


def dressed(face: Face, seed: int):
    """A body, clothes and colouring to go with a face: children are small, the old go grey."""
    from modelgen.generators.keeper import BODY, KeeperSpec
    from modelgen.parts import Wears
    from modelgen.recipe import light_of

    dice = random.Random(f"clothes {seed}")
    young, old, heavy, rugged = face.youth, face.years, face["weight"], face["rugged"]
    body = {"height": 1 - 0.34 * young - 0.05 * old + 0.03 * rugged + dice.gauss(0, 0.025), "legs": 0.98 - 0.16 * young + dice.gauss(0, 0.06),
            "girth": 0.97 + 0.17 * heavy + dice.gauss(0, 0.03), "shoulders": 0.97 + 0.07 * rugged - 0.07 * young + dice.gauss(0, 0.02),
            "head": 1.29 + 0.36 * young + dice.gauss(0, 0.03)}
    skin = dice.randrange(len(SKINS))
    hair = dice.choice(GREYS if dice.random() < old * 1.3 else HAIRS[:3] if skin > 4 else HAIRS)     # any may be chosen by hand
    wears = {"skin": SKINS[skin], "hair": hair, "iris": dice.choice(IRISES), "cap": dice.choice(KNITS), "sweater": dice.choice(KNITS),
             "trousers": dice.choice(CLOTHS), "boots": dice.choice(RUBBERS), "frames": dice.choice(FRAMES)}
    bearded = face["age"] > 24 and rugged > 0.1 and dice.random() < 0.65
    cuts = CUTS[0] if face["age"] < 14 else CUTS[1]
    if old > 0.45 and rugged > 0 and dice.random() < 0.5:
        cuts = ("horseshoe", "horseshoe", "none")
    on = Wears(hat=dice.choice(HATS), haircut=dice.choice(cuts), beard=dice.choice(BEARDS) if bearded else "none",
               brows="awnings" if old > 0.6 and dice.random() < 0.5 else "fine" if rugged < -0.4 else "plain",
               glasses=dice.choice(("round", "square", "half") if old > 0.3 else ("round", "square")) if dice.random() < 0.15 + 0.3 * old else "none")
    return replace(KeeperSpec(), face=face, wears=on, **{k: BODY[k].hold(v) for k, v in body.items()}, **{k: light_of(v) for k, v in wears.items()})


def member(name: str):
    """One of the twelve, dressed as themselves."""
    from modelgen.parts import Wears
    from modelgen.recipe import light_of

    spec = dressed(CAST[name], list(CAST).index(name))
    return replace(spec, wears=Wears(*LOOKS[name]), **({"cap": light_of(HATTED[name])} if name in HATTED else {}))
