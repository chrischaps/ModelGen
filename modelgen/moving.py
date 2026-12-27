"""Moving - a model whose pieces a game can take hold of.

A ship is not one mesh. The rudder turns on its pintles, a port lid on its hinges, a gun
runs back on its trucks and its barrel tips on its trunnions. Each of those is a
:class:`Part` here: a form drawn round its own pivot, a parent it rides on, and a
:class:`Joint` that says how it moves and how far.

    ship = Assembly("Queen", [Part("Hull", hull)])
    ship.add("Rudder", rudder, at=heel, joint=Joint("hinge", axis=post, limits=(-35, 35)), prompt="Steer")
    ship.add("Tiller", tiller, at=head, parent="Rudder")
    ship.clashes()                        # what does each part hit on its way?
    ship.ship(spec, material, out)        # one .glb, a node a part, and <name>.parts.toml

Positions are given in the model's own space, whoever the parent is; the file gets them
relative to it. Every part rests with no rotation but a ``turn`` about the upright, so an
axis means the same in the drawing, in the file and in a script.

The ``parts.toml`` beside the model is the whole contract with a game: what there is, what it
hangs from, how it moves, what a player is told, and the points on it that matter.
``scripts/flint/moving_parts.rhai`` drives any model from one.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from modelgen.form import Form, _unit

KINDS = ("fixed", "hinge", "slide", "swap", "switch")


@dataclass(frozen=True)
class Joint:
    """How a part moves. ``hinge``: degrees about ``axis``; ``slide``: metres along it; ``swap``: one
    of its children is shown at a time; ``switch``: a place to stand, from which others that follow it
    are worked (the pins where the braces come down, eighteen metres under the yard). ``axis`` is in the part's own space. ``states`` are the
    places worth a name (``{"shut": 0, "open": 95}``), and the first is where it rests.
    ``seconds`` is how long it takes from one to the next."""

    kind: str
    axis: tuple[float, float, float] = (0.0, 0.0, 1.0)
    limits: tuple[float, float] = (0.0, 0.0)
    states: dict[str, float] = field(default_factory=dict)
    seconds: float = 1.0
    returns: bool = False         # springs back once it gets there: a bell, a pump's handle
    turns: bool = False           # goes round and round: a capstan. Its limits are only what is tested.

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"unknown joint {self.kind!r}; choose from {KINDS}")
        low, high = self.limits
        if self.kind in ("hinge", "slide") and not low <= 0.0 <= high:
            raise ValueError(f"a joint rests at 0, which is outside {self.limits}")
        for name, value in self.states.items():
            if self.kind in ("hinge", "slide") and not low - 1e-6 <= value <= high + 1e-6:
                raise ValueError(f"{name}: {value:g} is outside {self.limits}")

    def move(self, value: float) -> np.ndarray:
        """The 4 x 4 of this joint at ``value``."""
        out = np.eye(4)
        if self.kind == "slide":
            out[:3, 3] = _unit(self.axis) * value
        elif self.kind == "hinge":
            x, y, z = _unit(self.axis)
            c, s = math.cos(math.radians(value)), math.sin(math.radians(value))
            k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
            out[:3, :3] = np.eye(3) + s * k + (1 - c) * k @ k
        return out


@dataclass
class Part:
    name: str
    form: Form | None = None
    at: tuple[float, float, float] = (0.0, 0.0, 0.0)
    turn: float = 0.0                       # degrees about the upright, at rest
    parent: str | None = None
    joint: Joint = Joint("fixed")
    kind: str = ""                          # what sort of thing it is, for a script to ask: gun, lid, door
    prompt: str = ""                        # what a player is told; none, and it is not theirs to move
    reach: float = 2.0                      # metres
    points: dict[str, tuple[float, float, float]] = field(default_factory=dict)       # in its own space
    follows: tuple[str, float] | None = None       # (part, ratio): it goes where that one goes
    waits: tuple[str, float] | None = None         # (part, value): that one has to be there before this one stirs
    solid: bool = False                     # it stands in a player's way, so it brings a collider

    @property
    def rest(self) -> np.ndarray:
        c, s = math.cos(math.radians(self.turn)), math.sin(math.radians(self.turn))
        out = np.eye(4)
        out[:2, :2] = [[c, -s], [s, c]]
        out[:3, 3] = self.at
        return out


@dataclass(frozen=True)
class Line:
    """A rope between two parts that may move apart. It ships as a node at its first end that
    points at the second, so that a script can keep it taut by turning and stretching it."""

    name: str
    start: tuple[str, tuple[float, float, float]]
    end: tuple[str, tuple[float, float, float]]
    radius: float = 0.012
    shown: tuple[str, str] | None = None           # (part, state): only then; a furled sail has no sheets


@dataclass(frozen=True)
class Clash:
    part: str
    value: float
    own: str
    other: str
    into: str

    def __str__(self) -> str:
        return f"{self.part} at {self.value:g}: its {self.own} meets {self.other}'s {self.into}"


def _apply(m: np.ndarray, points) -> np.ndarray:
    return np.asarray(points, float) @ m[:3, :3].T + m[:3, 3]


def engine(v) -> list[float]:
    """Blender's axes (Z up, +Y ahead) to the engine's (Y up, -Z ahead)."""
    return [round(float(v[0]), 4) + 0.0, round(float(v[2]), 4) + 0.0, round(-float(v[1]), 4) + 0.0]


class AssemblyError(ValueError):
    pass


@dataclass
class Assembly:
    name: str
    parts: dict[str, Part] = field(default_factory=dict)
    lines: list[Line] = field(default_factory=list)
    ways: dict[str, tuple] = field(default_factory=dict)        # ladders and shrouds: name -> (foot, head), and where to stand before it if that isn't the foot

    def add(self, name: str, form: Form | None = None, *, drawn: str = "round its pivot", **part) -> Part:
        """Add a part. A form is drawn round its pivot, or ``drawn="in place"``: where it
        stands in the model, and moved to its pivot here."""
        if name in self.parts:
            raise AssemblyError(f"{name}: there is one already")
        if "__" in name:
            raise AssemblyError(f"{name}: the engine joins names with two underscores")
        new = Part(name, form, **part)
        if new.parent is not None and new.parent not in self.parts:
            raise AssemblyError(f"{name} hangs from {new.parent}, which is not there")
        if drawn == "in place" and form is not None:
            back = np.linalg.inv(new.rest)
            new.form = replace(form, points=[_apply(back, p) for p in form.points])
        self.parts[name] = new
        return new

    def chain(self, name: str) -> list[str]:
        """A part and what it hangs from, the outermost first."""
        out = [name]
        while self.parts[out[0]].parent:
            out.insert(0, self.parts[out[0]].parent)
        return out

    def local(self, name: str) -> np.ndarray:
        part = self.parts[name]
        return np.linalg.inv(self.parts[part.parent].rest) @ part.rest if part.parent else part.rest

    def where(self, name: str, pose: dict[str, float] | None = None) -> np.ndarray:
        """Where a part stands with others moved: ``pose`` is part -> value. Followers follow."""
        pose = self.settle(pose or {})
        out = np.eye(4)
        for link in self.chain(name):
            out = out @ self.local(link) @ self.parts[link].joint.move(pose.get(link, 0.0))
        return out

    def settle(self, pose: dict[str, float]) -> dict[str, float]:
        out = dict(pose)
        for name, part in self.parts.items():
            if part.follows and part.follows[0] in pose:
                out[name] = pose[part.follows[0]] * part.follows[1]
        return out

    def under(self, name: str) -> list[str]:
        """A part and everything that rides on it."""
        return [p for p in self.parts if name in self.chain(p)]

    @property
    def triangles(self) -> int:
        return sum(p.form.triangles for p in self.parts.values() if p.form)

    def problems(self) -> list[str]:
        out, checked = [], {}
        for name, part in self.parts.items():
            if part.form is not None and id(part.form) not in checked:
                checked[id(part.form)] = True
                out += [f"{name}: {p}" for p in part.form.problems()]
            if part.prompt and part.joint.kind == "fixed":
                out.append(f"{name} asks for a hand and cannot move")
            if part.joint.kind == "swap":
                shown = {c for c in self.parts if self.parts[c].parent == name}
                out += [f"{name}: no {name}{state} to show" for state in part.joint.states if f"{name}{state}" not in shown]
            for how, other in (("follows", part.follows), ("waits for", part.waits)):
                if other and other[0] not in self.parts:
                    out.append(f"{name} {how} {other[0]}, which is not there")
            if part.joint.kind == "switch" and not part.points and not any(p.follows and p.follows[0] == name for p in self.parts.values()):
                out.append(f"{name} is a switch that works nothing")
        for line in self.lines:
            out += [f"{line.name} is made fast to {end}, which is not there" for end, _ in (line.start, line.end) if end not in self.parts]
        return out

    def merged(self, name: str, take: dict[str, object]) -> Form:
        """One form out of parts where they stand: ``take`` is part -> the names of the pieces
        wanted from it, or None for all. For a collider, or for a ship on the horizon."""
        out = Form(name)
        for part, pieces in take.items():
            form = self.parts[part].form
            form = form if pieces is None else form.pieces(pieces)
            base, points = len(out.points), _apply(self.where(part), np.array(form.points))
            used = sorted({v for f in form.faces for v in f.verts})
            new = {v: base + i for i, v in enumerate(used)}
            for v in used:
                out.point(points[v], f"{part}/{form.part_of[v]}")
            for f in form.faces:
                out.face([new[v] for v in f.verts], f"{part}/{f.part}", f.region, f.chart, f.uv)
            out.hard |= {tuple(sorted((new[a], new[b]))) for a, b in form.hard if a in new and b in new}
            out.inward |= {f"{part}/{p}" for p in form.inward}
        return out

    # --- does it clear? -----------------------------------------------------------------

    def _shapes(self, names, pose) -> list[tuple[str, str, list, list]]:
        out = []
        for name in names:
            form = self.parts[name].form
            if form is None:
                continue
            points = _apply(self.where(name, pose), np.array(form.points))
            by: dict[str, list] = {}
            for f in form.faces:
                by.setdefault(f.part, []).append(f.verts)
            for piece, faces in by.items():
                used = sorted({v for f in faces for v in f})
                new = {v: i for i, v in enumerate(used)}
                out.append((name, piece, [tuple(points[v]) for v in used], [[new[v] for v in f] for f in faces]))
        return out

    def clashes(self, only=None, *, steps: int = 6, ignore=()) -> list[Clash]:
        """Move each part through its whole travel and say what it runs into that it did not
        touch at rest. Pieces are told apart by the names their forms gave them, so a lid may
        rest on its frame and still be caught cutting a wale. ``ignore`` is pairs of words, one
        found in each side's "Part/piece", that are meant to meet. Needs Blender's BVH."""
        from mathutils.bvhtree import BVHTree

        def trees(names, pose):
            out = []
            for name, piece, points, faces in self._shapes(names, pose):
                p = np.array(points)
                out.append((name, piece, p.min(axis=0), p.max(axis=0), BVHTree.FromPolygons(points, faces)))
            return out

        def meets(mine, theirs):
            return {(a[0], a[1], b[0], b[1]) for a in mine for b in theirs
                    if (a[2] <= b[3]).all() and (b[2] <= a[3]).all() and a[4].overlap(b[4])}

        hidden = {c for p in self.parts.values() if p.joint.kind == "swap" for c in self.parts
                  if self.parts[c].parent == p.name and c != f"{p.name}{next(iter(p.joint.states))}"}
        still = trees([n for n in self.parts if n not in hidden], {})
        found = []
        for name, part in self.parts.items():
            theirs = [p.joint.kind for p in self.parts.values() if p.follows and p.follows[0] == name]
            works = part.joint.kind == "switch" and {"hinge", "slide"} & set(theirs)
            if not (works or part.joint.kind in ("hinge", "slide")) or part.follows or (only and name not in only):
                continue
            moved = set(self.under(name))
            travel = (min(part.joint.states.values()), max(part.joint.states.values())) if works else part.joint.limits
            for other, p in self.parts.items():
                if p.follows and p.follows[0] == name:
                    moved |= set(self.under(other))
            moved -= hidden
            theirs = [t for t in still if t[0] not in moved]
            rest = meets([t for t in still if t[0] in moved], theirs)
            first = dict([part.waits]) if part.waits else {}
            if first:                                       # what it waits for has gone where it has to
                gone = set(self.under(part.waits[0]))
                theirs = [t for t in theirs if t[0] not in gone] + trees(gone, first)
            told = set()
            for value in np.linspace(*travel, steps + 1):
                if abs(value) < 1e-9:
                    continue
                for hit in sorted(meets(trees(moved, {**first, name: float(value)}), theirs) - rest - told):
                    told.add(hit)
                    one, two = f"{hit[0]}/{hit[1]}", f"{hit[2]}/{hit[3]}"
                    if not any((a in one and b in two) or (b in one and a in two) for a, b in ignore):
                        found.append(Clash(name, round(float(value), 3), hit[1] if hit[0] == name else one, hit[2], hit[3]))
        return found

    # --- out ------------------------------------------------------------------------------

    def manifest(self) -> str:
        """The contract with a game, in the engine's axes: ``<name>.parts.toml``."""
        def vec(v):
            return "[" + ", ".join(f"{c:g}" for c in v) + "]"

        out = [f"# {self.name}: written by ModelGen (modelgen/moving.py). Metres and degrees; Y up, -Z ahead.",
               "# `node` is the entity's name after the model's own; axes and points are in the part's space.",
               f'name = "{self.name}"', ""]
        for name, part in self.parts.items():
            joint = part.joint
            out += [f"[parts.{name}]", f'node = "{"__".join(self.chain(name))}"', f"at = {vec(engine(self.local(name)[:3, 3]))}"]
            if part.turn - (self.parts[part.parent].turn if part.parent else 0.0):
                out.append(f"turn = {part.turn - (self.parts[part.parent].turn if part.parent else 0.0):g}")
            if part.parent:
                out.append(f'parent = "{part.parent}"')
            if part.kind:
                out.append(f'kind = "{part.kind}"')
            if joint.kind != "fixed":
                out.append(f'moves = "{joint.kind}"')
                if joint.kind in ("hinge", "slide"):
                    out += [f"axis = {vec(engine(_unit(joint.axis)))}", f"limits = {vec(joint.limits)}"]
                if joint.turns:
                    out.append("turns = true")
                if joint.returns:
                    out.append("returns = true")
                if joint.states:
                    out += [f"states = [{', '.join(chr(34) + s + chr(34) for s in joint.states)}]", f"values = {vec(joint.states.values())}"]
                out.append(f"seconds = {joint.seconds:g}")
            if part.follows:
                out += [f'follows = "{part.follows[0]}"', f"ratio = {part.follows[1]:g}"]
            if part.waits:
                out += [f'waits_for = "{part.waits[0]}"', f"waits_until = {part.waits[1]:g}"]
            if part.prompt:
                out += [f'prompt = "{part.prompt}"', f"reach = {part.reach:g}"]
            if part.solid and part.form is not None:
                p = np.array([part.form.points[v] for f in part.form.faces for v in f.verts])
                size = p.max(axis=0) - p.min(axis=0)
                out += [f"box = {vec([round(float(c), 3) for c in (size[0], size[2], size[1])])}", f"box_at = {vec(engine((p.max(axis=0) + p.min(axis=0)) / 2))}"]
            if part.points:
                out.append(f"[parts.{name}.points]")
                out += [f"{key} = {vec(engine(p))}" for key, p in part.points.items()]
            out.append("")
        for name, (foot, head, *step) in self.ways.items():
            out += [f"[ways.{name}]", f"foot = {vec(engine(foot))}", f"head = {vec(engine(head))}", *(f"step = {vec(engine(p))}" for p in step), ""]
        for line in self.lines:
            a, b = (_apply(self.where(end), [p])[0] for end, p in (line.start, line.end))
            out += [f"[lines.{line.name}]", f'node = "{self.root}__{line.name}"', f'from = "{line.start[0]}"', f"from_at = {vec(engine(line.start[1]))}",
                    f'to = "{line.end[0]}"', f"to_at = {vec(engine(line.end[1]))}", f"length = {np.linalg.norm(b - a):.4f}",
                    *([f'shown_with = "{line.shown[0]}"', f'shown_when = "{line.shown[1]}"'] if line.shown else []), ""]
        return "\n".join(out)

    @property
    def root(self) -> str:
        return next(iter(self.parts))

    def ship(self, spec, material, layout, out: str | Path, *, line_band=None, blend: bool = True, prefab: str | None = None,
             solid: Form | None = None, far: Form | None = None, far_from: float = 400.0, far_material=None):
        """Write one checked ``.glb``: a node a part, a mesh a form. Beside it go the manifest, the
        script that works it, a prefab, and if they are given a collider (``solid``) and one plain
        mesh to be seen from ``far_from`` metres off (``far``)."""
        import bpy
        from mathutils import Matrix

        from modelgen.export import export_gltf, save_blend
        from modelgen.gamecheck import check_asset
        from modelgen.ship import Shipped

        bad = self.problems()
        if bad:
            raise AssemblyError(f"{self.name}: " + "; ".join(bad[:8]))
        out, stem = Path(out), spec.name.lower()
        out.mkdir(parents=True, exist_ok=True)
        until = None                                    # how far off the near model is drawn
        made: dict[str, object] = {}
        meshes: dict[int, object] = {}
        for name, part in self.parts.items():
            if part.form is None:
                obj = bpy.data.objects.new(name, None)
                bpy.context.scene.collection.objects.link(obj)
            elif id(part.form) in meshes:
                obj = bpy.data.objects.new(name, meshes[id(part.form)])             # twenty guns, one gun
                bpy.context.scene.collection.objects.link(obj)
            else:
                obj = part.form.build({"trim": material}, layout, name=name)
                meshes[id(part.form)] = obj.data
            made[name] = obj
            if part.parent:
                obj.parent = made[part.parent]
            obj.matrix_local = Matrix(self.local(name).tolist())
        for line in self.lines:
            obj = line_band(line, *self._ends(line)).build({"trim": material}, layout, name=line.name)
            obj.parent = made[self.root]
            obj.matrix_local = Matrix((np.linalg.inv(self.where(self.root)) @ self._aim(line)).tolist())
            made[line.name] = obj
        if blend:
            save_blend(out / f"{stem}.blend")
        files = [export_gltf(out / f"{stem}.glb", glb=True)]
        for tag, form, on in (("collision", solid, None), ("far", far, far_material or material)):
            if form is None:
                continue
            aside = [o for o in bpy.context.scene.collection.all_objects]
            for obj in aside:
                obj.hide_viewport = True
            obj = form.build({"trim": on}, layout if on else None, name=form.name) if on else _bare(form)
            if tag == "far":
                low, high = np.min(obj.bound_box, axis=0), np.max(obj.bound_box, axis=0)
                # Every part's distance is to its own box, and the far mesh's is to the box of them all. A part is
                # never further than that and the box's diagonal, so drawn until then none goes before it is replaced.
                until = math.ceil(far_from + float(np.linalg.norm(high - low)))
                obj.data["flint_lod"] = {"near": float(far_from), "ref_min": [low[0], low[2], -high[1]], "ref_max": [high[0], high[2], -low[1]]}
            files.append(export_gltf(out / f"{stem}_{tag}.glb", glb=True, visible_only=True, extras=tag == "far"))
            bpy.data.objects.remove(obj)
            for obj in aside:
                obj.hide_viewport = False
        (out / f"{stem}.parts.toml").write_text(self.manifest(), encoding="utf-8")
        script = (Path(__file__).resolve().parent.parent / "scripts" / "flint" / "moving_parts.rhai").read_text(encoding="utf-8")
        (out / f"{stem}.rhai").write_text(script.replace("models/ASSET.parts.toml", f"models/{stem}.parts.toml"), encoding="utf-8")
        written = out / f"{stem}.prefab.toml"
        written.write_text(prefab or self.prefab(stem, solid=solid is not None, far=until), encoding="utf-8")
        return Shipped(spec, files[0], check_asset(files[0], spec), list(made.values()), None, [], written, files=files)

    def prefab(self, stem: str, *, solid: bool, far: float | None) -> str:
        """The model as a game would place it: drawn (its parts until ``far`` metres), walked on and worked."""
        lines = [f"# {stem}: written by ModelGen (modelgen/moving.py). Metres, Y up, -Z ahead.",
                 f"# Goes with models/{stem}*.glb, models/{stem}.parts.toml and scripts/{stem}.rhai.",
                 "[prefab]", f'name = "{stem}"', f'description = "{self.name}: {len(self.parts)} parts, worked by its script"', "",
                 f"[entities.{stem}]", f"[entities.{stem}.transform]", "position = [0, 0, 0]", f"[entities.{stem}.model]", f'asset = "{stem}"',
                 f"[entities.{stem}.script]", f'source = "{stem}.rhai"']
        if far:
            lines += [f"[entities.{stem}.lod]", f"draw_distance = {far:g}"]
        if solid:
            lines += [f"[entities.{stem}.rigidbody]",
                      'body_type = "static"        # "kinematic" for one that travels; but nobody can walk on it then (chrischaps/Flint#2447)', f"[entities.{stem}.collider]", 'shape = "mesh"', f'model = "{stem}_collision"', "friction = 0.8",
                      "double_sided = true        # one-sided, one ball in two dozen rolled out through a crease of the hold"]
        if far:
            lines += ["", f"[entities.{stem}_far]", f'parent = "{stem}"', f"[entities.{stem}_far.transform]", "position = [0, 0, 0]", f"[entities.{stem}_far.model]", f'asset = "{stem}_far"',
                      f"[entities.{stem}_far.lod]", "draw_distance = 0          # no limit; unsaid, it is the limit of what it hangs on"]
        for name, part in self.parts.items():
            if part.kind == "lantern":
                p = engine(_apply(self.where(name), [part.points["flame"]])[0])
                lines += ["", f"[entities.{stem}_light_{name}]", f'parent = "{stem}"', f"[entities.{stem}_light_{name}.transform]", f"position = [{p[0]:g}, {p[1]:g}, {p[2]:g}]",
                          f"[entities.{stem}_light_{name}.light]", 'type = "point"', "color = [1.0, 0.62, 0.28]", "intensity = 7.0", "range = 14.0"]
        return "\n".join(lines) + "\n"

    def _ends(self, line: Line) -> tuple[np.ndarray, np.ndarray]:
        return tuple(_apply(self.where(end), [p])[0] for end, p in (line.start, line.end))

    def _aim(self, line: Line) -> np.ndarray:
        """A frame at the line's first end whose +Y (the engine's -Z) looks down it."""
        a, b = self._ends(line)
        to = _unit(b - a)
        ahead = np.array([0.0, 1.0, 0.0])
        axis, c = np.cross(ahead, to), float(ahead @ to)
        out = np.eye(4)
        out[:3, 3] = a
        if np.linalg.norm(axis) > 1e-9:
            out[:3, :3] = Joint("hinge", tuple(axis), (-180, 180)).move(math.degrees(math.acos(max(-1.0, min(1.0, c)))))[:3, :3]
        elif c < 0:
            out[:3, :3] = np.diag([-1.0, -1.0, 1.0])
        return out


def _bare(form: Form):
    """Triangles and nothing else: what a body stands on needs no picture."""
    import bpy

    mesh = bpy.data.meshes.new(form.name)
    used = sorted({v for f in form.faces for v in f.verts})
    new = {v: i for i, v in enumerate(used)}
    mesh.from_pydata([tuple(form.points[v]) for v in used], [], [[new[v] for v in f.verts] for f in form.faces])
    obj = bpy.data.objects.new(form.name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj
