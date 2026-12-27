"""Asset — what a thing is for, and what it may cost.

The budget comes first. An :class:`AssetSpec` says what kind of asset this is and
carries the :class:`Budget` it has to come in under; :func:`modelgen.gamecheck.check_asset`
reads the exported file and holds it to that. The same spec serves a lantern, a
wall and a person, so nothing ships on a rule only its own generator knew.

:data:`ENGINE` is what the target engine (Flint) was *seen* to do with a file. Each line
is there because a model broke on it or its source says so.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

MIB = 1024 * 1024


@dataclass(frozen=True)
class Engine:
    """What the engine reads."""

    max_bones: int = 256
    max_influences: int = 4
    # Textures are kept by name within a model: two images called the same are one (Flint #2429).
    textures_by_name: bool = True
    # Skeletal clips are kept by name across *every* model loaded: with two characters
    # that each bring a "Watch", both play the last one's, on the wrong bones' lengths (Flint #2428).
    clips_by_name: bool = True
    # `flint_lod` bands are read on still meshes only. Several skinned levels in one
    # file all draw at once, so a character ships one file per level (Flint #2431).
    skinned_lods: bool = False
    morph_targets: bool = False
    # Uploaded as RGBA8 with mips, whatever the PNG weighed (Flint #2433), once a model (#2432).
    bytes_per_texel: float = 4.0 * 4.0 / 3.0


ENGINE = Engine()


@dataclass(frozen=True)
class Budget:
    """The most an asset may cost. Triangles are for the nearest level."""

    triangles: int
    materials: int
    texture_mib: float
    bones: int = 0
    texels_per_metre: tuple[float, float] = (128.0, 4096.0)   # the median texel density must fall in here
    levels: int = 1                                           # fewest levels of detail
    whole: int | None = None                                  # triangles in the whole file, each node's mesh counted as often as it is drawn
    draws: int | None = None                                  # nodes that draw something


BUDGETS: dict[str, Budget] = {
    "hero": Budget(15000, 2, 33.0, bones=110, texels_per_metre=(256, 4096)),
    "character": Budget(9000, 2, 17.0,          # 8000 until they could roll their sleeves up: an arm costs more than a sleeve
                         bones=80, texels_per_metre=(192, 2048)),
    "prop": Budget(3000, 2, 6.0, texels_per_metre=(256, 4096), levels=2),
    "vessel": Budget(36000, 1, 65.0, texels_per_metre=(200, 700), whole=160000, draws=230),      # one 2048 sheet; the hull is the largest mesh
    "kit": Budget(1500, 2, 24.0, texels_per_metre=(200, 700)),   # textures are the whole kit's, shared
}


@dataclass(frozen=True)
class AssetSpec:
    """One asset: its name, its kind and its limits. `tiles` lets UVs leave the
    0-1 square (a trim sheet repeats). `sockets` are named points other things
    attach to (metres, Blender axes)."""

    name: str
    kind: str
    budget: Budget | None = None
    tiles: bool | None = None
    clips: tuple[str, ...] = ()
    maps: tuple[str, ...] = ("base_color", "normal", "metallic_roughness")
    sockets: dict[str, tuple[float, float, float]] = field(default_factory=dict)

    def __post_init__(self):
        if self.kind not in BUDGETS:
            raise KeyError(f"unknown kind {self.kind!r}; choose from {sorted(BUDGETS)}")

    @property
    def limits(self) -> Budget:
        return self.budget or BUDGETS[self.kind]

    @property
    def tiling(self) -> bool:
        return self.kind in ("kit", "vessel") if self.tiles is None else self.tiles

    def allowing(self, **changes) -> "AssetSpec":
        """The same asset with some limits changed, said out loud."""
        return replace(self, budget=replace(self.limits, **changes))


def texture_mib(sizes) -> float:
    """Video memory for textures of these (width, height)s."""
    return sum(w * h for w, h in sizes) * ENGINE.bytes_per_texel / MIB
