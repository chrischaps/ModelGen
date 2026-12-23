"""Build history — the modelling session as a filmstrip.

A generator is a sequence of artist verbs (select, extrude, inset, mirror...).
:class:`BuildHistory` records that sequence while a generator runs: it wraps
the verbs the generator *module* imported and keeps a snapshot of the mesh
after each one, selection flags included. Play the snapshots back and you
watch the model being made; lay them side by side and you see every decision.

    with BuildHistory().record(stick_figure) as history:
        stick_figure.build_stick_figure()
    history.verbs()            # ["select_faces_by_normal", "extrude_faces", ...]
    history.new_faces(5)       # what step 5 just created

Generators import their verbs by name (``from modelgen.scene import
extrude_faces``), so the patch goes on the generator module, and
:meth:`BuildHistory.record` puts the originals back on exit. A verb that calls
other verbs internally (``open_mirror_seam`` selects, then deletes) is one
step, because its inner calls go through ``modelgen.scene`` itself.

Snapshots are copied out of the edit mesh with ``bmesh`` (no operator copies
an edit-mode mesh without leaving edit mode) and are plain ``bpy.data.meshes``
datablocks owned by the history until :meth:`BuildHistory.clear`.
"""

from __future__ import annotations

import contextlib
import functools
from dataclasses import dataclass

import bmesh
import bpy

from modelgen.materials import MaterialSpec, make_material_from_spec
from modelgen.scene import ensure_object_mode

CLAY = MaterialSpec((0.62, 0.58, 0.53, 1.0), roughness=0.5)
# Blender's own edit-mode face-select orange: "the artist just acted here".
SELECTED = MaterialSpec((1.0, 0.42, 0.06, 1.0), roughness=0.4, emission=0.8)

# The vocabulary worth recording: verbs that change the mesh or what is selected
# on it. Context bookkeeping (ensure_edit_mode, select_only...) is left out.
VERBS: tuple[str, ...] = (
    "select_faces_by_normal",
    "select_faces_where",
    "select_edges_where",
    "select_verts_where",
    "select_saved",
    "extrude_faces",
    "extrude_to",
    "extrude_along_normals",
    "shrink_fatten",
    "fit_selection",
    "round_selection",
    "grab",
    "bridge_selected_loops",
    "subdivide_edges",
    "mark_seam",
    "scale_selection",
    "translate_selection",
    "rotate_selection",
    "inset_faces",
    "bevel_edges",
    "subdivide_selection",
    "to_sphere",
    "poke_selected_faces",
    "delete_selected_faces",
    "open_mirror_seam",
    "flatten_boundary_to_mirror",
    "add_modifier",
    "apply_modifier",
)


@dataclass(frozen=True)
class Step:
    """One recorded verb and the mesh as it stood afterwards. ``evaluated`` is
    True when the snapshot was taken in object mode with modifiers applied (a
    Mirror or Subdivision Surface step shows its result)."""

    index: int
    verb: str
    mesh: bpy.types.Mesh
    evaluated: bool

    @property
    def selected_faces(self) -> list[int]:
        return [p.index for p in self.mesh.polygons if p.select]


class BuildHistory:
    def __init__(self) -> None:
        self.steps: list[Step] = []

    # --- recording ---------------------------------------------------------

    @contextlib.contextmanager
    def record(self, module, verbs=VERBS):
        """Wrap each name in ``verbs`` that ``module`` defines so every call
        appends a :class:`Step`; restore the originals on exit, even if the
        build raises."""
        originals = {n: getattr(module, n) for n in verbs if callable(getattr(module, n, None))}
        if not originals:
            raise ValueError(f"{module.__name__} imports none of the recorded verbs")
        for name, fn in originals.items():
            setattr(module, name, self._wrap(name, fn))
        try:
            yield self
        finally:
            for name, fn in originals.items():
                setattr(module, name, fn)

    def _wrap(self, name, fn):
        @functools.wraps(fn)
        def recorded(*args, **kwargs):
            result = fn(*args, **kwargs)
            self.snapshot(name)
            return result

        return recorded

    def snapshot(self, verb: str) -> Step | None:
        """Copy the active mesh object as it stands now. In edit mode the edit
        mesh is copied (selection included); in object mode the evaluated mesh
        is, so modifier steps show their effect."""
        obj = bpy.context.active_object
        if obj is None or obj.type != "MESH":
            return None
        name = f"{obj.name}_step{len(self.steps):02d}_{verb}"
        if obj.mode == "EDIT":
            bm = bmesh.from_edit_mesh(obj.data).copy()
            mesh = bpy.data.meshes.new(name)
            bm.to_mesh(mesh)
            bm.free()
            evaluated = False
        else:
            depsgraph = bpy.context.evaluated_depsgraph_get()
            mesh = bpy.data.meshes.new_from_object(obj.evaluated_get(depsgraph))
            mesh.name = name
            evaluated = True
        step = Step(len(self.steps), verb, mesh, evaluated)
        self.steps.append(step)
        return step

    # --- reading -----------------------------------------------------------

    def __len__(self) -> int:
        return len(self.steps)

    def __getitem__(self, i: int) -> Step:
        return self.steps[i]

    def verbs(self) -> list[str]:
        return [s.verb for s in self.steps]

    def new_faces(self, i: int, *, places: int = 4) -> list[int]:
        """Faces of step ``i`` that the verb created or moved: those whose centre
        is not a face centre of step ``i - 1``. (Face *indices* won't do —
        ``extrude_region`` hands an old index to one of the new side walls.)
        Every face is new at step 0."""
        mesh = self.steps[i].mesh
        if i == 0:
            return [p.index for p in mesh.polygons]
        before = {_key(p.center, places) for p in self.steps[i - 1].mesh.polygons}
        return [p.index for p in mesh.polygons if _key(p.center, places) not in before]

    def summary(self) -> str:
        """One line per step: index, verb, face count, selected count."""
        return "\n".join(
            f"[{s.index:02d}] {s.verb:28s} faces={len(s.mesh.polygons):5d} "
            f"selected={len(s.selected_faces):4d}{'  (evaluated)' if s.evaluated else ''}"
            for s in self.steps
        )

    # --- showing -----------------------------------------------------------

    def place(self, i: int, *, location=(0.0, 0.0, 0.0), highlight: str = "new", name: str | None = None):
        """Put step ``i`` in the scene as its own object: clay, with the faces
        the artist just worked on in Blender's selection orange. ``highlight``
        is ``"new"`` (created or moved by this verb, plus the selection),
        ``"selected"`` (the selection only) or ``"none"``. Returns the object."""
        if highlight not in ("new", "selected", "none"):
            raise ValueError(f"highlight must be 'new', 'selected' or 'none', not {highlight!r}")
        step = self.steps[i]
        lit = set()
        if highlight != "none":
            lit.update(step.selected_faces)
        if highlight == "new" and i > 0 and not step.evaluated:  # at step 0 all is new; show the pick
            lit.update(self.new_faces(i))
        mesh = step.mesh.copy()
        mesh.name = name or step.mesh.name
        mesh.materials.clear()
        mesh.materials.append(make_material_from_spec("HistoryClay", CLAY))
        mesh.materials.append(make_material_from_spec("HistorySelected", SELECTED))
        for p in mesh.polygons:
            p.material_index = 1 if p.index in lit else 0
        # Object > Add > Mesh would make a new mesh; we want this one, so add an
        # empty mesh object with the operator and hand it the snapshot data.
        ensure_object_mode()
        bpy.ops.object.add(type="MESH", location=location)
        obj = bpy.context.active_object
        old = obj.data
        obj.data = mesh
        bpy.data.meshes.remove(old)
        obj.name = mesh.name
        return obj

    # --- housekeeping ------------------------------------------------------

    def clear(self) -> None:
        """Free every snapshot mesh."""
        for s in self.steps:
            if s.mesh.users == 0:
                bpy.data.meshes.remove(s.mesh)
        self.steps.clear()


def _key(v, places: int) -> tuple[float, float, float]:
    return (round(v.x, places), round(v.y, places), round(v.z, places))
