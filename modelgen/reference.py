"""Reference imports — calibration meshes that inform a build but never ship.

:func:`import_reference` pulls an external STL/glb into the scene, tidies it the
same way :func:`modelgen.generators.starthing.build_starthing` tidies its source
(apply transforms, weld, stand on the floor) and prints its bounds so unknown
units are the first thing you see. Callers render comparisons against it and
must remove it (or simply never save/export) — tests assert no ``Reference``
object survives into any deliverable scene.
"""

from __future__ import annotations

from pathlib import Path

import bpy

from modelgen.scene import ensure_object_mode, select_only


def import_reference(filepath: str | Path, *, name: str = "Reference",
                     scale_to_height: float | None = None):
    """Import ``filepath`` (.stl or .glb/.gltf), tidy it, and return the object.

    ``scale_to_height`` uniformly rescales so the mesh's Z extent matches (STL
    files carry no units — always check the printed bounds first).
    """
    filepath = Path(filepath).resolve()
    if not filepath.exists():
        raise FileNotFoundError(filepath)
    ensure_object_mode()
    bpy.ops.object.select_all(action="DESELECT")
    suffix = filepath.suffix.lower()
    if suffix == ".stl":
        bpy.ops.wm.stl_import(filepath=str(filepath))
    elif suffix in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=str(filepath))
    else:
        raise ValueError(f"unsupported reference format {suffix!r}")
    meshes = [o for o in bpy.context.selected_objects if o.type == "MESH"]
    if len(meshes) != 1:
        raise ValueError(f"expected one mesh in {filepath.name}, found {len(meshes)}")
    obj = meshes[0]
    obj.name = name
    obj.data.name = name

    select_only(obj)
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.remove_doubles(threshold=1e-4)
    bpy.ops.object.mode_set(mode="OBJECT")

    lo = [min(v.co[i] for v in obj.data.vertices) for i in range(3)]
    hi = [max(v.co[i] for v in obj.data.vertices) for i in range(3)]
    if scale_to_height is not None:
        extent = hi[2] - lo[2]
        if extent <= 0:
            raise ValueError("reference has no vertical extent to scale")
        factor = scale_to_height / extent
        bpy.ops.transform.resize(value=(factor,) * 3, center_override=(0.0, 0.0, 0.0))
        bpy.ops.object.transform_apply(scale=True)
        lo = [v * factor for v in lo]
        hi = [v * factor for v in hi]
    # Stand it on the floor at the origin.
    bpy.ops.transform.translate(value=(-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2]))
    bpy.ops.object.transform_apply(location=True)

    size = [h - l for h, l in zip(hi, lo)]
    print(f"[modelgen] reference {filepath.name}: size "
          f"{size[0]:.3f} x {size[1]:.3f} x {size[2]:.3f} (after tidy)")
    return obj
