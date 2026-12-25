"""Look at an exported asset in the engine it is for.

    python tools/flint_lab.py lantern                       # day and dusk, one level a frame
    python tools/flint_lab.py keeper --clip WalkCycle --at 0,0.25,0.5,0.75
    python tools/flint_lab.py keeper --clip WalkCycle --face Happy --at 0.3
    python tools/flint_lab.py keeper --light dusk --clip RaiseLight --at 2.3 --with lantern@0.053,1.014,-0.642,-118
    python tools/flint_lab.py quay --sea -1.45 --settle 4 --with lantern@-1,0.6,0     # does the ground hold it up?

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

# ``shade`` is what the sky and the ground give where no lamp reaches. It is written on the sky, which has the last word:
# a sky that says nothing gives every hour the same grey, and ``[environment]`` is not heard over it.
# ``more`` are the parts of a sky bright enough to see in a face. Flint's shade has colour and no shine, and shine is
# half of what is seen of very dark skin, so without a low sun's afterglow the darkest faces were lost at dusk.
LIGHT = {
    "day": dict(sun=(-0.45, 0.75, -0.6), colour=(1.0, 0.95, 0.88), power=2.4, exposure=0.95, shade=((0.36, 0.40, 0.46), (0.19, 0.18, 0.17)), more={}, ground=(0.36, 0.35, 0.33), sea=(0.030, 0.085, 0.095),
                sky=((0.22, 0.36, 0.56), (0.80, 0.80, 0.78)), haze=(0.85, 0.92, 0.98, 0.6), cloud=(1.0, 1.0, 1.0, 0.85), stars=0.0),
    "dusk": dict(sun=(-0.6, 0.35, -0.3), colour=(0.45, 0.55, 0.85), power=0.35, exposure=1.25, shade=((0.12, 0.13, 0.18), (0.06, 0.05, 0.04)),
                 more={"afterglow": ((0.95, 0.14, -0.10), (1.0, 0.50, 0.30), 1.8), "zenith": ((-0.35, 0.55, -0.75), (0.45, 0.55, 0.95), 0.5)}, ground=(0.16, 0.16, 0.17), sea=(0.055, 0.080, 0.130),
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


def surroundings(light: str, sea: float | None = None) -> str:
    look = LIGHT[light]
    vec = lambda v: "[" + ", ".join(f"{c:g}" for c in v) + "]"                    # noqa: E731
    r, g, b = look["ground"] if sea is None else look["sea"]
    # ``color`` and not ``base_color_*``: those tint a model, and a bare box ignores them.
    level, rough, reach = (-0.05, 0.95, 20) if sea is None else (sea - 0.05, 0.22, 300)
    more = "".join(f"\n[entities.{name}.light]\ntype = \"directional\"\ndirection = {vec(at)}\ncolor = {vec(colour)}\nintensity = {power}\n"
                   for name, (at, colour, power) in look["more"].items())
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
ambient_sky = {vec((*look['shade'][0], 1.0))}
ambient_ground = {vec((*look['shade'][1], 1.0))}

[entities.sun.light]
type = "directional"
direction = {vec(look['sun'])}
color = {vec(look['colour'])}
intensity = {look['power']}
{more}
[entities.ground.transform]
position = [0, {level:g}, 0]
[entities.ground.bounds]
min = [-{reach}, 0, -{reach}]
max = [{reach}, 0.05, {reach}]
[entities.ground.material]
color = [{r}, {g}, {b}]
roughness = {rough}
"""


def animator(entity: str, name: str, clip: str | None, face: str | None = None) -> str:
    """What plays on somebody: a clip, and a face laid over it, which keys the face and nothing below."""
    if not clip and not face:
        return ""
    text = f"[entities.{entity}.skeleton]\n[entities.{entity}.animator]\nclip = \"{full_clip(name, clip or face)}\"\nplaying = true\nautoplay = true\nloop = true\n"
    return text + (f"layers = [{{ clip = \"{full_clip(name, face)}\", mode = \"override\", weight = 1.0 }}]\n" if face else "")


def beside(placed: str, copy: int = 0) -> str:
    """Another asset set down in the scene: ``name@x,y,z`` or ``name@x,y,z,yaw``, metres
    in the engine's axes, and ``:Clip`` after it to play one, or ``:Clip+Face``. How a thing gets into a
    hand: the engine has no way to hang one entity from another's bone. ``copy`` is how
    many of the same are there already; the next one's entities are renamed."""
    placed, _, clip = placed.partition(":")
    name, _, where = placed.partition("@")
    x, y, z, turn = (*(float(c) for c in where.split(",")), 0.0)[:4] if where else (0.0, 0.0, 0.0, 0.0)
    shutil.copy2(OUTPUT / f"{name}.glb", LAB / "models" / f"{name}.glb")
    prefab = OUTPUT / f"{name}.prefab.toml"
    body = prefab.read_text(encoding="utf-8") if prefab.exists() else f"[entities.{name}.transform]\nposition = [0, 0, 0]\n[entities.{name}.model]\nasset = \"{name}\"\n"
    clip, _, face = clip.partition("+")
    body += animator(name, name, clip, face)
    if copy:
        body = re.sub(r"(\[entities\.\w+|parent = \"\w+)", rf"\1_{copy + 1}", body)
    return "\n" + body[body.index("[entities."):].replace("position = [0, 0, 0]", f"position = [{x:g}, {y:g}, {z:g}]\nrotation = [0, {turn:g}, 0]", 1)


def stage(name: str, light: str, *, clip: str | None = None, face: str | None = None, turn: float = 0.0, others=(), sea: float | None = None) -> Path:
    """A scene with the asset at the origin: its prefab's entities when it has one
    (so the light and the pivot are looked at too), else the bare model."""
    (LAB / "models").mkdir(parents=True, exist_ok=True)
    (LAB / "scenes").mkdir(exist_ok=True)
    shutil.copy2(OUTPUT / f"{name}.glb", LAB / "models" / f"{name}.glb")
    prefab = OUTPUT / f"{name}.prefab.toml"
    text = surroundings(light, sea)
    if prefab.exists():
        body = prefab.read_text(encoding="utf-8")
        text += "\n" + body[body.index("[entities."):]
        if turn:
            text = re.sub(r"(\[entities\.\w+\.transform\]\nposition = \[0, 0, 0\])", rf"\1\nrotation = [0, {turn}, 0]", text, count=1)
    else:
        text += f"\n[entities.subject.transform]\nposition = [0, 0, 0]\nrotation = [0, {turn}, 0]\n[entities.subject.model]\nasset = \"{name}\"\n"
        text += animator("subject", name, clip, face)
    here: list[str] = []
    for other in others:
        kind = re.split("[@:]", other)[0]
        text += beside(other, here.count(kind))
        here.append(kind)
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


def settle(scene: Path, watch, seconds: float) -> dict[str, list[float]]:
    """Play the scene with nobody at the controls and return where each entity in
    ``watch`` is at the end: does the ground hold what is put on it?"""
    import json

    command = [flint(), "playtest", str(scene), "--schemas", str(engine_home() / "schemas"), "--exit-after", f"{seconds:g}", "--json"]
    for name in watch:
        command += ["--dump", name]
    done = subprocess.run(command, cwd=LAB, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if done.returncode:
        raise SystemExit(f"flint playtest failed ({done.returncode})\n{(done.stdout + done.stderr)[-1500:]}")
    report = json.loads(done.stdout)
    (LAB / "settle.json").write_text(done.stdout, encoding="utf-8")
    return {name: _position(report, name) for name in watch}


def _position(report, name: str) -> list[float]:
    found = report.get("dump", report.get("entities", {}))
    found = found[name] if isinstance(found, dict) else next(e for e in found if e.get("name") == name)
    return found.get("components", found)["transform"]["position"]


def contents(name: str) -> dict:
    import json
    import struct

    data = (OUTPUT / f"{name}.glb").read_bytes()
    return json.loads(data[20: 20 + struct.unpack_from("<I", data, 12)[0]])


def full_clip(name: str, clip: str) -> str:
    """``Watch`` for ``Keeper_Watch``: the file's clips carry their owner's name."""
    have = [a.get("name", "") for a in contents(name).get("animations", [])]
    found = [c for c in have if c == clip or c.endswith(f"_{clip}")]
    if len(found) != 1:
        raise SystemExit(f"{name}.glb has no one clip {clip!r}; it has {', '.join(have) or 'none'}")
    return found[0]


def height_of(name: str) -> tuple[float, float]:
    """(height, widest half extent) of the exported file, from its accessors."""
    gltf = contents(name)
    boxes = [gltf["accessors"][p["attributes"]["POSITION"]] for m in gltf["meshes"] for p in m["primitives"]]
    lo = [min(b["min"][k] for b in boxes) for k in range(3)]
    hi = [max(b["max"][k] for b in boxes) for k in range(3)]
    return hi[1] - lo[1], max(hi[0] - lo[0], hi[2] - lo[2]) / 2


def main() -> None:
    global OUTPUT, LAB
    p = argparse.ArgumentParser(description="Render an exported asset in Flint.")
    p.add_argument("name", help="output/<name>.glb")
    p.add_argument("--light", action="append", choices=sorted(LIGHT), help="repeatable (default: day and dusk)")
    p.add_argument("--yaw", default="150,215", help="camera angles; 180 looks at an asset's front")
    p.add_argument("--pitch", type=float, default=14.0)
    p.add_argument("--far", type=float, default=1.0, help="stand this many times further back")
    p.add_argument("--clip", help="play this animation")
    p.add_argument("--face", help="lay this one over it: Happy, Sad, Angry, Afraid or Surprised")
    p.add_argument("--at", default="0", help="seconds into the clip, comma separated")
    p.add_argument("--with", dest="others", action="append", default=[], metavar="NAME@X,Y,Z[,YAW][:CLIP[+FACE]]", help="set another asset beside it")
    p.add_argument("--sea", type=float, help="water at this height instead of ground at 0")
    p.add_argument("--look", help="aim at x,y,z (engine axes) instead of the asset's middle")
    p.add_argument("--distance", type=float, help="metres from there")
    p.add_argument("--size", default="900x900")
    p.add_argument("--from", dest="folder", type=Path, default=OUTPUT, metavar="DIR", help="where the exported files are, if not in output/")
    p.add_argument("--settle", type=float, metavar="SECONDS", help="play the scene this long and say where each --with came to rest; no pictures")
    args = p.parse_args()
    OUTPUT, LAB = args.folder.resolve(), args.folder.resolve() / "flint"
    tall, wide = height_of(args.name)
    distance = args.distance or max(tall, wide * 2) * 2.1 * args.far
    target = tuple(float(c) for c in args.look.split(",")) if args.look else (0, tall * 0.5, 0)
    if args.settle:
        kinds = [re.split("[@:]", o)[0] for o in args.others]
        names = [k if not kinds[:n].count(k) else f"{k}_{kinds[:n].count(k) + 1}" for n, k in enumerate(kinds)]
        for name, at in settle(stage(args.name, "day", others=args.others, sea=args.sea), names, args.settle).items():
            print(f"{name}: at rest at ({', '.join(f'{c:.3f}' for c in at)})")
        return
    for light in args.light or ["day", "dusk"]:
        scene = stage(args.name, light, clip=args.clip, face=args.face, others=args.others, sea=args.sea)
        for yaw in (float(y) for y in args.yaw.split(",")):
            for at in args.at.split(",") if args.clip or args.face or any(":" in o for o in args.others) else [None]:
                tag = f"{args.name}_{light}_{yaw:.0f}" + (f"_{'_'.join(filter(None, (args.clip, args.face))) or 'scene'}_{at}" if at else "")
                extra = ("--anim-time", at) if at else ()
                print(shoot(scene, tag, target=target, distance=distance, yaw=yaw, pitch=args.pitch, extra=extra,
                            size=tuple(int(c) for c in args.size.split("x"))))


if __name__ == "__main__":
    main()
