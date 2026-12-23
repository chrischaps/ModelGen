"""Look at an exported asset in the engine it is for.

    python tools/flint_lab.py lantern                       # day and dusk, one level a frame
    python tools/flint_lab.py keeper --clip WalkCycle --at 0,0.25,0.5,0.75
    python tools/flint_lab.py keeper --light dusk --clip RaiseLight --at 2.3 --with lantern@-0.35,1.1,-0.5,20

Blender shows what was modelled; this shows what was *shipped*. The first
character to be looked at here was solid blue metal, in a file every check had
passed. It writes a small scene round ``output/<name>.glb``, renders it with
``flint render`` and prints where the pictures are. Plain Python, no Blender.

It needs a ``flint`` build ($FLINT, else the one on PATH) and the engine's schemas
($FLINT_HOME, else ../Flint).
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
OUTPUT = REPO_ROOT / "output"
LAB = OUTPUT / "flint"

LIGHT = {
    "day": dict(sun=(-0.45, 0.75, -0.6), colour=(1.0, 0.95, 0.88), power=2.6, exposure=1.05, ground=(0.36, 0.35, 0.33),
                sky=((0.22, 0.36, 0.56), (0.80, 0.80, 0.78)), haze=(0.85, 0.92, 0.98, 0.6), cloud=(1.0, 1.0, 1.0, 0.85), stars=0.0),
    "dusk": dict(sun=(-0.6, 0.35, -0.3), colour=(0.45, 0.55, 0.85), power=0.35, exposure=1.25, ground=(0.16, 0.16, 0.17),
                 sky=((0.006, 0.010, 0.030), (0.050, 0.052, 0.090)), haze=(0.14, 0.09, 0.10, 0.35), cloud=(0.05, 0.055, 0.09, 0.7),
                 stars=0.8),
}


def flint() -> str:
    found = os.environ.get("FLINT") or shutil.which("flint")
    if not found:
        raise SystemExit("no flint build: set FLINT or put it on PATH")
    return found


def engine_home() -> Path:
    return Path(os.environ.get("FLINT_HOME") or REPO_ROOT.parent / "Flint")


def surroundings(light: str) -> str:
    look = LIGHT[light]
    vec = lambda v: "[" + ", ".join(f"{c:g}" for c in v) + "]"                    # noqa: E731
    r, g, b = look["ground"]
    return f"""[scene]
name = "ModelGen lab"
version = "1.0"

[post_process]
exposure = {look['exposure']}
bloom_enabled = true
bloom_intensity = 0.05
bloom_threshold = 1.2
ssao_enabled = true
ssao_radius = 0.25
ssao_intensity = 0.7

[entities.sky.sky]
zenith_color = {vec((*look['sky'][0], 1.0))}
horizon_color = {vec((*look['sky'][1], 1.0))}
haze_color = {vec(look['haze'])}
cloud_tint = {vec(look['cloud'])}
star_opacity = {look['stars']}

[entities.sun.light]
type = "directional"
direction = {vec(look['sun'])}
color = {vec(look['colour'])}
intensity = {look['power']}

[entities.ground.transform]
position = [0, -0.05, 0]
[entities.ground.bounds]
min = [-20, 0, -20]
max = [20, 0.05, 20]
[entities.ground.material]
base_color_r = {r}
base_color_g = {g}
base_color_b = {b}
roughness = 0.95
"""


def beside(placed: str) -> str:
    """Another asset set down in the scene: ``name@x,y,z`` or ``name@x,y,z,yaw``, metres
    in the engine's axes. How a thing gets into a hand: the engine has no way to hang
    one entity from another's bone."""
    name, _, where = placed.partition("@")
    x, y, z, turn = (*(float(c) for c in where.split(",")), 0.0)[:4] if where else (0.0, 0.0, 0.0, 0.0)
    shutil.copy2(OUTPUT / f"{name}.glb", LAB / "models" / f"{name}.glb")
    prefab = OUTPUT / f"{name}.prefab.toml"
    body = prefab.read_text(encoding="utf-8") if prefab.exists() else f"[entities.{name}.transform]\nposition = [0, 0, 0]\n[entities.{name}.model]\nasset = \"{name}\"\n"
    return "\n" + body[body.index("[entities."):].replace("position = [0, 0, 0]", f"position = [{x:g}, {y:g}, {z:g}]\nrotation = [0, {turn:g}, 0]", 1)


def stage(name: str, light: str, *, clip: str | None = None, turn: float = 0.0, others=()) -> Path:
    """A scene with the asset at the origin: its prefab's entities when it has one
    (so the light and the pivot are looked at too), else the bare model."""
    (LAB / "models").mkdir(parents=True, exist_ok=True)
    (LAB / "scenes").mkdir(exist_ok=True)
    shutil.copy2(OUTPUT / f"{name}.glb", LAB / "models" / f"{name}.glb")
    prefab = OUTPUT / f"{name}.prefab.toml"
    text = surroundings(light)
    if prefab.exists():
        body = prefab.read_text(encoding="utf-8")
        text += "\n" + body[body.index("[entities."):]
        if turn:
            text = re.sub(r"(\[entities\.\w+\.transform\]\nposition = \[0, 0, 0\])", rf"\1\nrotation = [0, {turn}, 0]", text, count=1)
    else:
        text += f"\n[entities.subject.transform]\nposition = [0, 0, 0]\nrotation = [0, {turn}, 0]\n[entities.subject.model]\nasset = \"{name}\"\n"
        if clip:
            text += f"[entities.subject.skeleton]\n[entities.subject.animator]\nclip = \"{clip}\"\nplaying = true\nautoplay = true\nloop = true\n"
    text += "".join(beside(o) for o in others)
    path = LAB / "scenes" / f"{name}_{light}.scene.toml"
    path.write_text(text, encoding="utf-8")
    return path


def shoot(scene: Path, picture: str, *, target, distance: float, yaw: float, pitch: float, fov: float = 35.0,
          size=(900, 900), extra=()) -> Path:
    out = LAB / "renders" / f"{picture}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    command = [flint(), "render", str(scene), "--schemas", str(engine_home() / "schemas"), "--output", str(out),
               "--target", ",".join(f"{c:g}" for c in target), "--distance", f"{distance:g}", "--yaw", f"{yaw:g}",
               "--pitch", f"{pitch:g}", "--fov", f"{fov:g}", "--width", str(size[0]), "--height", str(size[1]),
               "--msaa", "4", "--no-grid", *extra]
    done = subprocess.run(command, cwd=LAB, capture_output=True, text=True, encoding="utf-8", errors="replace")
    for line in (done.stdout + done.stderr).splitlines():
        if re.search(r"warn|error|not found", line, re.I):
            print("  flint:", line[:300])
    if done.returncode or not out.exists():
        raise SystemExit(f"flint render failed ({done.returncode})\n{(done.stdout + done.stderr)[-1500:]}")
    return out


def height_of(name: str) -> tuple[float, float]:
    """(height, widest half extent) of the exported file, from its accessors."""
    import json
    import struct

    data = (OUTPUT / f"{name}.glb").read_bytes()
    gltf = json.loads(data[20: 20 + struct.unpack_from("<I", data, 12)[0]])
    boxes = [gltf["accessors"][p["attributes"]["POSITION"]] for m in gltf["meshes"] for p in m["primitives"]]
    lo = [min(b["min"][k] for b in boxes) for k in range(3)]
    hi = [max(b["max"][k] for b in boxes) for k in range(3)]
    return hi[1] - lo[1], max(hi[0] - lo[0], hi[2] - lo[2]) / 2


def main() -> None:
    p = argparse.ArgumentParser(description="Render an exported asset in Flint.")
    p.add_argument("name", help="output/<name>.glb")
    p.add_argument("--light", action="append", choices=sorted(LIGHT), help="repeatable (default: day and dusk)")
    p.add_argument("--yaw", default="150,215", help="camera angles; 180 looks at an asset's front")
    p.add_argument("--pitch", type=float, default=14.0)
    p.add_argument("--far", type=float, default=1.0, help="stand this many times further back")
    p.add_argument("--clip", help="play this animation")
    p.add_argument("--at", default="0", help="seconds into the clip, comma separated")
    p.add_argument("--with", dest="others", action="append", default=[], metavar="NAME@X,Y,Z[,YAW]", help="set another asset beside it")
    args = p.parse_args()
    tall, wide = height_of(args.name)
    distance = max(tall, wide * 2) * 2.1 * args.far
    for light in args.light or ["day", "dusk"]:
        scene = stage(args.name, light, clip=args.clip, others=args.others)
        for yaw in (float(y) for y in args.yaw.split(",")):
            for at in args.at.split(",") if args.clip else [None]:
                tag = f"{args.name}_{light}_{yaw:.0f}" + (f"_{args.clip}_{at}" if at else "")
                extra = ("--anim-time", at) if at else ()
                print(shoot(scene, tag, target=(0, tall * 0.5, 0), distance=distance, yaw=yaw, pitch=args.pitch, extra=extra))


if __name__ == "__main__":
    main()
