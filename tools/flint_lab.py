"""Look at an exported asset in the engine it is for.

    python tools/flint_lab.py lantern                       # day and dusk, one level a frame
    python tools/flint_lab.py keeper --clip WalkCycle --at 0,0.25,0.5,0.75
    python tools/flint_lab.py keeper --clip WalkCycle --face Happy --at 0.3
    python tools/flint_lab.py keeper --light dusk --clip RaiseLight --at 2.3 --with lantern@0.053,1.014,-0.642,-118
    python tools/flint_lab.py queenannesrevenge --sea 0 --do MainBraces=port_tack,ForeSheets=furled      # work its parts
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
    deliver(name)
    prefab = OUTPUT / f"{name}.prefab.toml"
    body = prefab.read_text(encoding="utf-8") if prefab.exists() else f"[entities.{name}.transform]\nposition = [0, 0, 0]\n[entities.{name}.model]\nasset = \"{name}\"\n"
    clip, _, face = clip.partition("+")
    body += animator(name, name, clip, face)
    if copy:
        body = re.sub(r"(\[entities\.\w+|parent = \"\w+)", rf"\1_{copy + 1}", body)
    return "\n" + body[body.index("[entities."):].replace("position = [0, 0, 0]", f"position = [{x:g}, {y:g}, {z:g}]\nrotation = [0, {turn:g}, 0]", 1)


def deliver(name: str) -> None:
    """Everything the asset was written as, where a project keeps it: the model, its collider and
    far level, and for one made of moving parts the manifest and the script that works it."""
    for folder in ("models", "scripts", "scenes"):
        (LAB / folder).mkdir(parents=True, exist_ok=True)
    for path in (*OUTPUT.glob(f"{name}.glb"), *OUTPUT.glob(f"{name}_*.glb"), *OUTPUT.glob(f"{name}.parts.toml")):
        shutil.copy2(path, LAB / "models" / path.name)
    if (OUTPUT / f"{name}.rhai").exists():
        shutil.copy2(OUTPUT / f"{name}.rhai", LAB / "scripts" / f"{name}.rhai")


def orders(does: str) -> str:
    """An entity whose script gives the orders once: ``Whipstaff=to_port,MainSheets=furled,GunUpper1_S=0.5``."""
    calls = []
    for order in does.split(","):
        part, _, to = order.partition("=")
        to = to if re.fullmatch(r"-?[\d.]+", to) else f'"{to}"'
        calls.append(f'    fire_event_data("part_set", #{{ part: "{part.strip()}", to: {to} }});')
    (LAB / "scripts" / "lab_orders.rhai").write_text("let said = 0;\nfn on_update() {\n    said += 1;\n    if said != 2 { return; }\n" + "\n".join(calls) + "\n}\n", encoding="utf-8")
    return '\n[entities.lab_orders.transform]\nposition = [0, 0, 0]\n[entities.lab_orders.script]\nsource = "lab_orders.rhai"\n'


def stage(name: str, light: str, *, clip: str | None = None, face: str | None = None, turn: float = 0.0, others=(), sea: float | None = None, does: str | None = None) -> Path:
    """A scene with the asset at the origin: its prefab's entities when it has one
    (so the light and the pivot are looked at too), else the bare model."""
    (LAB / "models").mkdir(parents=True, exist_ok=True)
    (LAB / "scenes").mkdir(exist_ok=True)
    deliver(name)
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
    if does:
        text += orders(does)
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


def drop(name: str, *, high: float = 0.5, size: float = 0.24) -> tuple[str, dict[str, tuple]]:
    """A ball let go over every point the manifest names on the outermost part. What a deck is
    for is to be stood on: (entities for the scene, what each fell from)."""
    import tomllib

    book = tomllib.loads((OUTPUT / f"{name}.parts.toml").read_text(encoding="utf-8"))
    root = next(part for part in book["parts"].values() if "parent" not in part)
    text, spots = "", {f"ball_{k}": tuple(v) for k, v in root["points"].items()}
    for ball, (x, y, z) in spots.items():
        text += (f'\n[entities.{ball}.transform]\nposition = [{x:g}, {y + high:g}, {z:g}]\n[entities.{ball}.rigidbody]\nbody_type = "dynamic"\nlinear_damping = 0.6\nangular_damping = 4.0\n'
                 f'[entities.{ball}.collider]\nshape = "sphere"\nsize = [{size}, {size}, {size}]\n')
    return text, spots


TALL, EYE = 1.65, 1.53       # who walks about: under the beams between decks, just. Flint puts the eye 0.85 x `height` above
                             # the middle of the body, not its feet: say 1.65 there and they look out through the deck above
KEYS = {"lab_climb": "KeyC", "lab_place": "KeyT", "lab_outside": "KeyV"}


def walk(name: str, light: str, *, sea: float | None = None, does: str | None = None) -> list[str]:
    """Set somebody down aboard, and return the command that opens the window. They start at the
    first place the manifest names, with a way up every ladder and round every place in it."""
    import tomllib

    scene = stage(name, light, sea=sea, does=does)
    book = tomllib.loads((OUTPUT / f"{name}.parts.toml").read_text(encoding="utf-8"))
    root = next(part for part in book["parts"].values() if "parent" not in part)
    x, y, z = next(iter(root.get("points", {}).values()), (0.0, 0.0, 0.0))
    tall, wide = height_of(name)
    script = (Path(__file__).resolve().parent.parent / "scripts" / "flint" / "aboard.rhai").read_text(encoding="utf-8")
    for word, value in {"models/ASSET.parts.toml": f"models/{name}.parts.toml", "LOOK_Y": f"{tall * 0.36:.3f}", "LOOK_FAR": f"{max(tall, wide * 2) * 1.35:.3f}", "STAND": f"{TALL / 2 + 0.02:.3f}"}.items():
        script = script.replace(word, value)
    (LAB / "scripts" / "aboard.rhai").write_text(script, encoding="utf-8")
    scene.write_text(scene.read_text(encoding="utf-8").replace("[scene]\n", '[scene]\ninput_config = "input.toml"\n', 1) + f"""
[entities.player.transform]
position = [{x + 0.8:g}, {y + TALL / 2 + 0.05:g}, {z:g}]
[entities.player.character_controller]
height = {(EYE - TALL / 2) / 0.85:.3f}
move_speed = 2.6
jump_force = 4.0
start_yaw = 180
[entities.player.rigidbody]
body_type = "kinematic"
[entities.player.collider]
shape = "capsule"
size = [0.4, {TALL}, 0.4]
[entities.aboard.script]
source = "aboard.rhai"
""", encoding="utf-8")
    keys = "version = 1\ngame_id = \"modelgen_lab\"\n" + "".join(f'[actions.{action}]\nkind = "button"\n[[actions.{action}.bindings]]\ntype = "key"\ncode = "{key}"\n' for action, key in KEYS.items())
    for at in (LAB, scene.parent):                       # looked for from the working directory, or beside the scene
        (at / "input.toml").write_text(keys, encoding="utf-8")
    return [flint(), "play", str(scene), "--schemas", str(engine_home() / "schemas"), "--msaa", "4"]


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
    p.add_argument("--do", dest="does", metavar="PART=STATE,...", help="for a model of moving parts: give these orders first")
    p.add_argument("--after", type=float, default=8.0, help="and look this many seconds later")
    p.add_argument("--fov", type=float, default=35.0)
    p.add_argument("--tag", default="", help="added to the picture's name")
    p.add_argument("--sea", type=float, help="water at this height instead of ground at 0")
    p.add_argument("--look", help="aim at x,y,z (engine axes) instead of the asset's middle")
    p.add_argument("--distance", type=float, help="metres from there")
    p.add_argument("--size", default="900x900")
    p.add_argument("--walk", action="store_true", help="for a model of moving parts: open a window and walk about on it")
    p.add_argument("--drop", action="store_true", help="with --settle, for a model of moving parts: let a ball go over each named place and say whether it is held up")
    p.add_argument("--from", dest="folder", type=Path, default=OUTPUT, metavar="DIR", help="where the exported files are, if not in output/")
    p.add_argument("--settle", type=float, metavar="SECONDS", help="play the scene this long and say where each --with came to rest; no pictures")
    args = p.parse_args()
    OUTPUT, LAB = args.folder.resolve(), args.folder.resolve() / "flint"
    tall, wide = height_of(args.name)
    distance = args.distance or max(tall, wide * 2) * 2.1 * args.far
    target = tuple(float(c) for c in args.look.split(",")) if args.look else (0, tall * 0.5, 0)
    if args.walk:
        raise SystemExit(subprocess.run(walk(args.name, (args.light or ["day"])[0], sea=args.sea, does=args.does), cwd=LAB).returncode)
    if args.settle:
        kinds = [re.split("[@:]", o)[0] for o in args.others]
        names = [k if not kinds[:n].count(k) else f"{k}_{kinds[:n].count(k) + 1}" for n, k in enumerate(kinds)]
        scene, spots = stage(args.name, "day", others=args.others, sea=args.sea, does=args.does), {}
        if args.drop:
            balls, spots = drop(args.name)
            scene.write_text(scene.read_text(encoding="utf-8") + balls, encoding="utf-8")
        fell = 0
        for name, at in settle(scene, [*names, *spots], args.settle).items():
            sunk = spots[name][1] - at[1] if name in spots else 0.0
            fell += sunk > 0.15
            print(f"{name}: at rest at ({', '.join(f'{c:.3f}' for c in at)}){f'  FELL THROUGH, {sunk:.2f} m' if sunk > 0.15 else ''}")
        raise SystemExit(1 if fell else 0)
    for light in args.light or ["day", "dusk"]:
        scene = stage(args.name, light, clip=args.clip, face=args.face, others=args.others, sea=args.sea, does=args.does)
        worked = ("--script-time", f"{args.after if args.does else 0.1:g}", "--strict-scripts") if (OUTPUT / f"{args.name}.rhai").exists() else ()
        for yaw in (float(y) for y in args.yaw.split(",")):
            for at in args.at.split(",") if args.clip or args.face or any(":" in o for o in args.others) else [None]:
                tag = f"{args.name}_{light}_{yaw:.0f}" + (f"_{'_'.join(filter(None, (args.clip, args.face))) or 'scene'}_{at}" if at else "")
                extra = (*worked, *(("--anim-time", at) if at else ()))
                tag += f"_{args.tag}" if args.tag else ""
                print(shoot(scene, tag, target=target, distance=distance, yaw=yaw, pitch=args.pitch, fov=args.fov, extra=extra,
                            size=tuple(int(c) for c in args.size.split("x"))))


if __name__ == "__main__":
    main()
