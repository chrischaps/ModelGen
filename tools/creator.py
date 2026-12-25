"""The creator: shape somebody in a browser, then build them.

    python tools/creator.py                    # opens a page on this computer; Ctrl+C stops it
    python tools/creator.py --no-browser --port 8321

The page is ``tools/creator_page/``: a turntable, sliders, and a face that can be pulled about by hand.
Python keeps the shape (the page is sent the mesh that ships, never a stand-in) and everybody
is one small recipe (:mod:`modelgen.recipe`), kept in ``~/ModelGen/characters`` and never in this repo: who somebody makes
is their own. ``MODELGEN_CHARACTERS`` or ``--characters`` keeps them elsewhere, in a game's own repo say. Build runs Blender for the painted textures, checks the
file and photographs it in Flint, if there is one to do it with.

Somebody can be described in words too (:mod:`modelgen.describe`), if the ``claude`` command is
here: those words, and the recipe of whoever is on the turntable, go to Claude. Nothing else leaves this computer.

It answers this computer alone, and only its own page: it can write recipes and start Blender, so
a web site open in the next tab must not be able to ask it to. Needs numpy, and nothing else.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import struct
import subprocess
import sys
import threading
import time
import webbrowser
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402

from modelgen import cast  # noqa: E402
from modelgen.describe import EFFORT, EFFORTS, MODEL, MODELS, Claude, Unheard, describe, program  # noqa: E402
from modelgen.face import BROAD, CONTROLS, GROUPS  # noqa: E402
from modelgen.feeling import FEELINGS  # noqa: E402
from modelgen.generators.keeper import BODY, SKIN, KeeperSpec  # noqa: E402
from modelgen.parts import CLOTHES, SHELF, Wears, dressed_as, key_of, wears_of  # noqa: E402
from modelgen.recipe import COLOURS, PLAIN, Recipe, RecipeError, hexed  # noqa: E402
from modelgen.sculpt import Grips, eased, faults, like, pull  # noqa: E402
from modelgen.sitting import MADE, Sitter, dress_of, plan, sit, where  # noqa: E402

PAGE = Path(__file__).resolve().parent / "creator_page"
FILES = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"), "/stage.js": ("stage.js", "text/javascript"),
         "/style.css": ("style.css", "text/css")}
SWATCHES = {"skin": cast.SKINS, "hair": cast.HAIRS + cast.GREYS, "iris": cast.IRISES, "cap": cast.KNITS, "sweater": cast.KNITS, "coat": cast.COATS,
            "trousers": cast.CLOTHS, "boots": cast.RUBBERS, "frames": cast.FRAMES}
BIGGEST = 1 << 20          # bytes a page may send: a recipe is under two thousand


class Refused(Exception):
    """An answer in words for the page, with the status to send it under."""

    def __init__(self, status: int, message: str, **more):
        super().__init__(message)
        self.status, self.more = status, more


# --- What is sent --------------------------------------------------------------------------------


def packed(head: dict, arrays: dict[str, np.ndarray]) -> bytes:
    """A small header in JSON and then the numbers as they are: a face has eleven thousand."""
    where_, body = {}, b""
    for name, a in arrays.items():
        a = np.asarray(a)
        a = a.astype({"f": "<f4", "i": "<u4", "u": "u1", "b": "u1"}[a.dtype.kind])
        where_[name] = [a.dtype.str.strip("<|"), len(body), int(a.size)]
        body += a.tobytes() + b"\0" * (-a.nbytes % 4)
    text = json.dumps({**head, "arrays": where_}, ensure_ascii=False).encode()
    text += b" " * (-len(text) % 4)
    return struct.pack("<I", len(text)) + text + body


def drawn(sitter: Sitter, tag: str = "") -> dict[str, np.ndarray]:
    return {f"points{tag}": sitter.felt.ravel(), f"still{tag}": sitter.points.ravel(), f"marks{tag}": sitter.marks.ravel(), f"paint{tag}": sitter.paint.ravel(), f"blink{tag}": sitter.blink.ravel()}


def _sat(plain: dict, bare: bool) -> Sitter:
    spec = Recipe.of(plain).spec
    return sit(spec, dress_of(spec, bare))


def _relative(work) -> tuple[dict, Sitter]:
    plain, seed, wild, bare = work
    recipe = Recipe.of(plain)
    recipe = replace(recipe, spec=replace(recipe.spec, face=like(recipe.spec.face, seed, wild=wild, locked=recipe.locked)))
    return recipe.plain(), sit(recipe.spec, dress_of(recipe.spec, bare))


def _seat(work) -> Sitter:
    return _sat(*work)


def _nothing(_=None) -> None:
    """Wakes a worker, so that its imports are done before anybody is waiting."""


# --- Building -------------------------------------------------------------------------------------------


def blender() -> str | None:
    """The same Blender ``run_blender.ps1`` picks: ``BLENDER``, else the newest installed."""
    if os.environ.get("BLENDER"):
        return os.environ["BLENDER"]
    found = {tuple(int(n) for n in re.findall(r"\d+", p.parent.name)): p for p in Path("C:/Program Files/Blender Foundation").glob("Blender */blender.exe")}
    if found:
        return str(found[max(found)])
    import shutil

    return shutil.which("blender")


class Builder:
    """One build at a time, in the background, watched by asking."""

    def __init__(self, out: Path):
        self.out, self.lock = out, threading.Lock()
        self.now: dict = {"state": "idle"}
        self.pictures: list[Path] = []
        self.running: subprocess.Popen | None = None

    def begin(self, recipe: Recipe, path: Path) -> dict:
        program = blender()
        if not program:
            raise Refused(503, "Blender isn't installed where I look for it. Set BLENDER to blender.exe and start the creator again.")
        if (self.out / f"{recipe.stem}.glb").exists() and not (self.out / f"{recipe.stem}.recipe.toml").exists():
            raise Refused(409, f"output/{recipe.stem}.glb is something else, made another way. Give them a different name and it will be left alone.")
        with self.lock:
            if self.now["state"] == "working":
                raise Refused(409, f"{self.now['name']} is still being built.")
            self.now = {"state": "working", "name": recipe.name, "step": "Painting and baking in Blender", "began": time.time(), "report": []}
            self.pictures = []
        threading.Thread(target=self._work, args=(program, recipe, path), daemon=True).start()
        return self.status()

    def status(self) -> dict:
        now = dict(self.now)
        if "began" in now:
            now["seconds"] = round(now.pop("ended", time.time()) - now.pop("began"))
        return {**now, "pictures": len(self.pictures)}

    def stop(self) -> None:
        if self.running and self.running.poll() is None:
            self.running.terminate()

    def _run(self, command: list[str]) -> tuple[int, list[str]]:
        self.running = subprocess.Popen(command, cwd=REPO_ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        lines = [line.rstrip() for line in self.running.stdout]
        return self.running.wait(), lines

    def _work(self, program: str, recipe: Recipe, path: Path) -> None:
        try:
            code, lines = self._run([program, "--background", "--python-exit-code", "3", "--python", str(REPO_ROOT / "scripts" / "generate_keeper.py"),
                                     "--", "--recipe", str(path), "--out", str(self.out)])
            said = [line.removeprefix("[modelgen] ") for line in lines if line.startswith("[modelgen]") and " flipped " not in line]
            if code:
                wrong = said[-4:] or [line for line in lines if line.strip()][-6:]
                self.now |= {"state": "failed", "step": "Blender stopped before the file was ready", "report": wrong, "ended": time.time()}
                return
            self.now |= {"step": "Photographing them in Flint", "report": said, "file": str(self.out / f"{recipe.stem}.glb")}
            self.pictures, trouble = self._photograph(recipe)
            self.now |= {"state": "done", "step": f"Built and checked, but Flint could not photograph them: {trouble}" if trouble else "Built and checked", "ended": time.time()}
        except Exception as wrong:  # noqa: BLE001  whatever it was, the page has to hear of it
            self.now |= {"state": "failed", "step": f"The build went wrong: {wrong}", "ended": time.time()}

    def _photograph(self, recipe: Recipe) -> tuple[list[Path], str]:
        """Pictures of the file that was just made, and what went wrong if they are not all there."""
        spots = sit(recipe.spec, dress_of(recipe.spec)).spots
        (_, y, eyes), tall = spots["between"], spots["top"][2]
        face = 0.55 * eyes + 0.45 * spots["chin"][2]
        lab = [sys.executable, str(REPO_ROOT / "tools" / "flint_lab.py"), recipe.stem, "--from", str(self.out), "--light"]
        close = ["--look", f"0,{face:.3f},{-y:.3f}", "--distance", f"{0.95 * recipe.spec.head * recipe.spec.height:.2f}", "--pitch", "3", "--size", "720x860"]
        found = []
        for args in (["day", "--yaw", "205", *close], ["dusk", "--yaw", "160", *close], ["day", "--yaw", "200", "--pitch", "6", "--size", "720x860"]):
            code, lines = self._run(lab + args)
            made = [Path(line) for line in lines if line.endswith(".png") and Path(line).exists()]
            if code or not made:
                return found, next((line for line in reversed(lines) if line.strip()), "it said nothing")
            kept = self.out / f"{recipe.stem}_flint{len(found)}.png"           # the lab gives every distance one name
            kept.write_bytes(made[-1].read_bytes())
            found.append(kept)
        return found, ""


# --- The studio ----------------------------------------------------------------------------------------------


class Studio:
    """Everything the page can ask for. ``workers`` 0 does it all in this process."""

    def __init__(self, folder: Path, out: Path, workers: int = 0, claude: Claude | None = None):
        self.folder, self.out, self.builder, self.claude = folder, out, Builder(out), claude or Claude()
        self.asks = {"model": self.claude.model, "effort": self.claude.effort, "models": list(dict.fromkeys((*MODELS, self.claude.model))), "efforts": list(EFFORTS)}
        self.pool = None
        if workers:
            from concurrent.futures import ProcessPoolExecutor

            self.pool = ProcessPoolExecutor(workers)
            for _ in range(workers):
                self.pool.submit(_nothing)
        self._grips: Grips | None = None
        self._measuring = threading.Lock()

    @property
    def grips(self) -> Grips:
        with self._measuring:
            if self._grips is None:
                self._grips = Grips.kept(self.out / "creator", run=self.each)
            return self._grips

    def each(self, work, things):
        return list((self.pool.map if self.pool else map)(work, things))

    # --- asked for once ---

    def start(self, _=None) -> dict:
        control = lambda c: {"name": c.name, "group": c.group, "less": c.less, "more": c.more, "low": c.low, "high": c.high, "rest": round(c.rest, 4)}      # noqa: E731
        return {"controls": [control(c) for c in CONTROLS.values()], "body": [control(c) for c in BODY.values()], "skin": [control(c) for c in SKIN.values()], "feelings": list(FEELINGS), "broad": BROAD, "groups": [g for g in GROUPS if g != "person"],
                "shelf": {kind: {name: style.say for name, style in shelf.items()} for kind, shelf in SHELF.items()}, "clothes": CLOTHES, "wears": {k: getattr(PLAIN.wears, k) for k in SHELF},
                "colours": {c: hexed(getattr(PLAIN, c)) for c in COLOURS}, "swatches": SWATCHES, "first": Recipe("", KeeperSpec()).plain(),
                "can_build": bool(blender()), "can_describe": bool(program()), "asks": self.asks}

    def plan(self, asked: dict) -> bytes:
        p = plan(self._dress(asked))
        return packed({"regions": p.regions, "made": [MADE.get(r, "cloth") for r in p.regions], "points": p.points, "groups": int(p.smooth.max()) + 1},
                      {"triangles": p.triangles.ravel(), "vertex": p.vertex, "smooth": p.smooth, "region": p.region.astype(np.uint8), "lids": p.lids,
                       "held": np.array([h is not None for h in p.handles], np.uint8)})

    def reach(self, asked: dict) -> bytes:
        """How strongly each control is felt at each point, for the page to light up."""
        g = self.grips
        at = np.array([-1 if h is None else g.handles[h] for h in plan(self._dress(asked)).handles])
        felt = np.where(at >= 0, g.share[:, np.maximum(at, 0)], 0)
        return packed({"names": g.names}, {"felt": np.round(255 * np.clip(felt, 0, 1)).astype(np.uint8)})

    # --- asked for all the time ---

    def shape(self, asked: dict) -> bytes:
        recipe, bare = self._recipe(asked), bool(asked.get("bare"))
        dress = dress_of(recipe.spec, bare)
        feeling = asked.get("feeling") or ""
        if feeling and (not isinstance(feeling, str) or feeling not in FEELINGS):
            raise Refused(400, f"nobody here can feel {str(feeling)[:40]!r}; they can feel {', '.join(FEELINGS)}")
        sitter = sit(recipe.spec, dress, feeling)
        return packed({"spots": sitter.spots, "dress": key_of(dress)}, drawn(sitter))

    def pull(self, asked: dict) -> bytes:
        recipe, bare = self._recipe(asked), bool(asked.get("bare"))
        spec = recipe.spec
        dress = dress_of(spec, bare)
        point = asked.get("point")
        handles = plan(dress).handles
        if not isinstance(point, int) or not 0 <= point < len(handles) or handles[point] is None:
            raise Refused(400, "there is nothing to take hold of there")
        to, facing = (self._three(asked, k) for k in ("to", "facing"))
        scale = sit(spec, dress).scale
        turns = min(3, max(1, int(asked.get("turns", 1))))
        face, moved, off = pull(spec.face, handles[point], to / scale, where(spec, dress, point), self.grips, facing=facing, locked=recipe.locked, turns=turns)
        recipe = replace(recipe, spec=replace(spec, face=face))
        sitter = sit(recipe.spec, dress)
        return packed({"spots": sitter.spots, "dress": key_of(dress), "recipe": recipe.plain(), "moved": moved, "off": round(off * scale, 5)}, drawn(sitter))

    def check(self, asked: dict) -> dict:
        recipe = self._recipe(asked)
        return {"faults": faults(recipe.spec.face), "recipe": recipe.plain()}

    def ease(self, asked: dict) -> dict:
        recipe = self._recipe(asked)
        return {"recipe": replace(recipe, spec=replace(recipe.spec, face=eased(recipe.spec.face, recipe.locked))).plain()}

    # --- others ---

    def like(self, asked: dict) -> bytes:
        recipe, seed = self._recipe(asked), int(asked.get("seed", 0))
        plain, bare = recipe.plain(), bool(asked.get("bare"))
        wild = min(1.0, max(0.05, float(asked.get("wild", 0.5))))
        made = self.each(_relative, [(plain, seed * 9 + k, wild, bare) for k in range(9)])
        arrays = {k: a for i, (_, s) in enumerate(made) for k, a in drawn(s, str(i)).items()}
        return packed({"recipes": [p for p, _ in made], "spots": [s.spots for _, s in made], "dress": key_of(dress_of(recipe.spec, bare))}, arrays)

    def somebody(self, asked: dict) -> dict:
        """A stranger, except for whatever is locked."""
        kept, seed = self._recipe(asked), int(asked.get("seed", 0))
        face = cast.anybody(seed)
        spec = cast.dressed(face, seed)
        for name in kept.locked:
            if name in CONTROLS:
                face = face.but(**{name: kept.spec.face[name]})
            elif name in SHELF:
                spec = replace(spec, wears=wears_of({name: getattr(kept.spec.wears, name)}, spec.wears))
            else:
                spec = replace(spec, **{name: getattr(kept.spec, name)})
        return {"recipe": Recipe("", replace(spec, face=eased(face, kept.locked)), kept.locked).plain()}

    def describe(self, asked: dict) -> dict:
        """Somebody from words: ``who`` is new, the same with something changed, or for Claude to tell from the words."""
        recipe, words, who, last = self._recipe(asked), asked.get("words"), asked.get("who"), asked.get("last")
        if not isinstance(words, str) or who not in (None, "new", "same"):
            raise Refused(400, "that is not a description")
        model, effort = asked.get("model") or self.asks["model"], asked.get("effort") or self.asks["effort"]
        if model not in self.asks["models"] or effort not in self.asks["efforts"]:       # these become part of a command
            raise Refused(400, "there is no such model or effort")
        if not isinstance(last, dict) or len(json.dumps(last)) > 6000:
            last = None
        try:
            got = describe(words, recipe, who=who, last=last, ask=lambda told: self.claude(told, model=model, effort=effort))
        except Unheard as wrong:
            raise Refused(503, str(wrong)) from wrong
        return {"recipe": got.recipe.plain(), "who": got.who, "said": got.said, "missing": got.missing, "chosen": got.chosen, "softened": got.softened}

    def hush(self, _=None) -> dict:
        self.claude.stop()
        return {}

    def people(self, _=None) -> dict:
        """Saved people first, newest first; then the cast to start from."""
        yours, broken = [], []
        for path in sorted(self.folder.glob("*.toml"), key=lambda p: -p.stat().st_mtime) if self.folder.exists() else []:
            try:
                yours.append({"key": path.stem, "recipe": Recipe.read(path).plain()})
            except (RecipeError, OSError) as wrong:
                broken.append(str(wrong))
        start = [{"key": None, "recipe": Recipe(name.capitalize(), cast.member(name)).plain()} for name in cast.CAST]
        return {"yours": yours, "cast": start, "broken": broken}

    def seat(self, asked: dict) -> bytes:
        """Several people at once, for the row of portraits."""
        plains = asked.get("recipes")
        if not isinstance(plains, list) or len(plains) > 24:
            raise Refused(400, "that is not a list of up to 24 people")
        them = [Recipe.of(p) for p in plains]
        made = self.each(_seat, [(r.plain(), False) for r in them])
        return packed({"spots": [s.spots for s in made], "dress": [key_of(r.spec.wears) for r in them]}, {k: a for i, s in enumerate(made) for k, a in drawn(s, str(i)).items()})

    # --- kept ---

    def save(self, asked: dict) -> dict:
        recipe = self._recipe(asked)
        path = self.folder / f"{recipe.stem}.toml"
        if path.exists() and asked.get("over") != recipe.stem:
            raise Refused(409, f"There is already somebody saved as {path.name}.", stem=recipe.stem)
        recipe.write(self.folder)
        return {"stem": recipe.stem, "file": str(path)}

    def build(self, asked: dict) -> dict:
        recipe = self._recipe(asked)
        wrong = faults(recipe.spec.face)
        if wrong:
            raise Refused(409, "Their skin folds somewhere, and the game would show it. Ease the face back first.", faults=wrong)
        self.save(asked)
        return self.builder.begin(recipe, self.folder / f"{recipe.stem}.toml")

    @staticmethod
    def _dress(asked: dict) -> Wears:
        try:
            return dressed_as(asked.get("dress"))
        except KeyError as wrong:
            raise Refused(400, str(wrong.args[0])) from wrong

    @staticmethod
    def _recipe(asked: dict) -> Recipe:
        return Recipe.of(asked.get("recipe") or {})

    @staticmethod
    def _three(asked: dict, name: str) -> np.ndarray:
        try:
            v = np.array([float(c) for c in asked[name]])
        except (KeyError, TypeError, ValueError):
            v = np.array([])
        if v.shape != (3,) or not np.isfinite(v).all():
            raise Refused(400, f"{name} should be three numbers")
        return v


ASKED = ("start", "plan", "reach", "shape", "pull", "check", "ease", "like", "somebody", "people", "seat", "save", "build", "describe", "hush")


def handler(studio: Studio):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "ModelGen"

        def log_message(self, *_):
            pass

        def _allowed(self) -> bool:
            """Only this computer's own page. A site elsewhere can send a browser here, but it cannot
            make it say the page came from here, and a borrowed name still shows in Host."""
            port = self.server.server_address[1]
            hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
            origin = self.headers.get("Origin")
            return self.headers.get("Host") in hosts and (origin is None or origin in {f"http://{h}" for h in hosts})

        def _send(self, status: int, body: bytes, kind: str) -> None:
            self.send_response(status)
            for name, value in (("Content-Type", kind), ("Content-Length", str(len(body))), ("Cache-Control", "no-store"), ("X-Content-Type-Options", "nosniff"),
                                ("Content-Security-Policy", "default-src 'self'; img-src 'self' data: blob:; frame-ancestors 'none'")):
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(body)

        def _say(self, status: int, answer: dict) -> None:
            self._send(status, json.dumps(answer, ensure_ascii=False).encode(), "application/json")

        def do_GET(self):  # noqa: N802
            path = self.path.split("?")[0]
            if not self._allowed():
                return self._say(403, {"error": "this page is only for this computer"})
            if path in FILES:
                name, kind = FILES[path]
                return self._send(200, (PAGE / name).read_bytes(), kind + "; charset=utf-8")
            if path == "/building":
                return self._say(200, studio.builder.status())
            shot = re.fullmatch(r"/picture/(\d)", path)
            if shot and int(shot[1]) < len(studio.builder.pictures):
                return self._send(200, studio.builder.pictures[int(shot[1])].read_bytes(), "image/png")
            return self._say(404, {"error": "there is nothing here"})

        def do_POST(self):  # noqa: N802
            size = self.headers.get("Content-Length", "")
            if not size.isdigit() or int(size) > BIGGEST:
                self.close_connection = True
                return self._say(413, {"error": "that is too much to send"})
            body = self.rfile.read(int(size))
            if not self._allowed() or self.headers.get("Content-Type", "").split(";")[0] != "application/json":
                return self._say(403, {"error": "this page is only for this computer"})
            name = self.path.lstrip("/")
            if name not in ASKED:
                return self._say(404, {"error": "there is nothing here"})
            try:
                asked = json.loads(body or b"{}")
                if not isinstance(asked, dict):
                    raise ValueError("not a table")
                answer = getattr(studio, name)(asked)
            except Refused as no:
                return self._say(no.status, {"error": str(no), **no.more})
            except (RecipeError, KeyError, ValueError, TypeError) as wrong:
                return self._say(400, {"error": str(wrong)})
            except Exception as wrong:  # noqa: BLE001  a fault here should be read on the page, not lost in a console
                print(f"creator: {name} failed: {wrong!r}", file=sys.stderr)
                return self._say(500, {"error": f"{name} went wrong: {wrong}"})
            if isinstance(answer, bytes):
                return self._send(200, answer, "application/octet-stream")
            return self._say(200, answer)

    return Handler


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False                              # on Windows it lets two servers share a port

    def handle_error(self, request, client_address):
        if not isinstance(sys.exception(), ConnectionError):          # a closed tab is not news
            super().handle_error(request, client_address)


def kept() -> Path:
    """Where recipes live when nobody says otherwise: with their maker, outside this repo."""
    return Path(os.environ.get("MODELGEN_CHARACTERS") or Path.home() / "ModelGen" / "characters").expanduser()


def serve(studio: Studio, port: int) -> Server:
    """On this computer alone, at ``port`` or, when that is taken, at any that is free."""
    try:
        return Server(("127.0.0.1", port), handler(studio))
    except OSError:
        return Server(("127.0.0.1", 0), handler(studio))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", type=int, default=8321)
    p.add_argument("--no-browser", action="store_true")
    p.add_argument("--characters", type=Path, default=kept(), help="where recipes are kept (default: $MODELGEN_CHARACTERS, else ~/ModelGen/characters)")
    p.add_argument("--out", type=Path, default=REPO_ROOT / "output")
    p.add_argument("--workers", type=int, default=min(6, max(1, (os.cpu_count() or 2) - 2)))
    p.add_argument("--model", default=MODEL, help="which Claude is asked when somebody is described (default: %(default)s)")
    p.add_argument("--effort", default=EFFORT, choices=EFFORTS, help="and how hard it thinks (default: %(default)s)")
    args = p.parse_args()
    studio = Studio(args.characters.resolve(), args.out.resolve(), args.workers, Claude(args.model, args.effort))
    server = serve(studio, args.port)
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"The creator is at {url}  (Ctrl+C stops it)\nPeople are kept in {studio.folder}", flush=True)
    threading.Thread(target=lambda: (studio.grips, [plan(cast.member(n).wears) for n in cast.CAST]), daemon=True).start()
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        studio.builder.stop()
        studio.claude.stop()
        if studio.pool:
            studio.pool.shutdown(wait=False, cancel_futures=True)


if __name__ == "__main__":
    main()