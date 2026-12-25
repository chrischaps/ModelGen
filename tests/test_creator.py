"""The creator's server: it answers its own page, and nobody else's."""

import http.client
import importlib.util
import json
import struct
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from modelgen.cast import CAST, dressed, member
from modelgen.feeling import FEELINGS
from modelgen.generators.keeper import SKIN
from modelgen.recipe import Recipe

HERE = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("creator", HERE / "tools" / "creator.py")
creator = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(creator)


class CreatorTests(unittest.TestCase):
    def setUp(self):
        self._folder = tempfile.TemporaryDirectory()
        self.addCleanup(self._folder.cleanup)
        self.people, self.out = Path(self._folder.name) / "characters", Path(self._folder.name) / "output"
        self.out.mkdir()
        self.studio = creator.Studio(self.people, self.out)
        self.server = creator.serve(self.studio, 0)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)

    def ask(self, name, body=None, *, method="POST", **headers):
        line = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
        kind = {"Content-Type": "application/json"} if method == "POST" else {}
        line.request(method, f"/{name}", json.dumps(body or {}) if method == "POST" else None, {**kind, **{k.replace("_", "-"): v for k, v in headers.items()}})
        got = line.getresponse()
        data = got.read()
        line.close()
        return got.status, (json.loads(data) if got.headers["Content-Type"].startswith("application/json") else data)

    def test_only_its_own_page_is_answered(self):
        self.assertEqual(self.ask("people")[0], 200)
        for headers in ({"Origin": "https://example.com"}, {"Origin": "null"}, {"Host": "example.com"}, {"Host": f"example.com:{self.port}"},
                        {"Content_Type": "text/plain"}, {"Content_Type": "application/x-www-form-urlencoded"}):
            self.assertEqual(self.ask("people", **headers)[0], 403, headers)
        self.assertEqual(self.ask("", method="GET", Host="example.com")[0], 403)
        self.assertEqual(self.server.server_address[0], "127.0.0.1")

    def test_only_the_page_is_served(self):
        self.assertIn(b"<canvas", self.ask("", method="GET")[1])
        for path in ("../README.md", "%2e%2e/README.md", "creator.py", "picture/0", "picture/../../x"):
            self.assertEqual(self.ask(path, method="GET")[0], 404, path)
        self.assertEqual(self.ask("_recipe")[0], 404)

    def test_the_page_fetches_nothing_from_elsewhere(self):
        for path in (HERE / "tools" / "creator_page").iterdir():
            self.assertNotRegex(path.read_text(encoding="utf-8").replace("http://www.w3.org/", ""), r"https?://", path.name)

    def test_a_face_can_be_tried_on_and_no_other_word_does_it(self):
        nan = Recipe("Nan", member("nan")).plain()
        begin = self.ask("start")[1]
        self.assertEqual(([c["name"] for c in begin["skin"]], begin["feelings"]), (list(SKIN), list(FEELINGS)))
        faces = {how: self.ask("shape", {"recipe": nan, "feeling": how}) for how in ("", *FEELINGS)}
        self.assertEqual({status for status, _ in faces.values()}, {200})
        self.assertEqual(len({said for _, said in faces.values()}), 1 + len(FEELINGS))
        self.assertEqual(faces[""][1], self.ask("shape", {"recipe": nan})[1])
        for wrong in ("smug", ["happy"], 3):
            self.assertEqual(self.ask("shape", {"recipe": nan, "feeling": wrong})[0], 400, wrong)

    def test_somebody_is_saved_opened_and_not_lost(self):
        nan = Recipe("Old Nan", dressed(CAST["nan"], 1)).plain()
        status, said = self.ask("save", {"recipe": nan})
        self.assertEqual((status, said["stem"]), (200, "oldnan"))
        self.assertEqual(Recipe.read(self.people / "oldnan.toml").plain(), nan)
        pip = {**Recipe("Pip", dressed(CAST["pip"], 2)).plain(), "name": "old nan"}
        self.assertEqual(self.ask("save", {"recipe": pip})[0], 409)                      # somebody else has that name
        self.assertEqual(Recipe.read(self.people / "oldnan.toml").plain(), nan)
        self.assertEqual(self.ask("save", {"recipe": pip, "over": "oldnan"})[0], 200)
        self.assertEqual(Recipe.read(self.people / "oldnan.toml").plain(), pip)

    def test_people_are_kept_outside_the_repo(self):
        with mock.patch.dict(creator.os.environ):
            creator.os.environ.pop("MODELGEN_CHARACTERS", None)
            self.assertFalse(creator.kept().resolve().is_relative_to(HERE))
            creator.os.environ["MODELGEN_CHARACTERS"] = str(self.people)
            self.assertEqual(creator.kept(), self.people)

    def test_a_bad_file_does_not_hide_the_others(self):
        self.ask("save", {"recipe": {"name": "Good"}})
        (self.people / "bad.toml").write_text("name = ", encoding="utf-8")
        status, said = self.ask("people")
        self.assertEqual(status, 200)
        self.assertIn("Good", json.dumps(said))
        self.assertIn("bad.toml", json.dumps(said))

    def test_a_shape_is_the_numbers_the_header_promises(self):
        status, data = self.ask("shape", {"recipe": Recipe("", dressed(CAST["nan"], 1)).plain()})
        self.assertEqual(status, 200)
        n = struct.unpack_from("<I", data)[0]
        arrays = json.loads(data[4: 4 + n])["arrays"]
        kind, at, size = arrays["points"]
        self.assertEqual((kind, size % 3), ("f4", 0))
        self.assertLessEqual(4 + n + at + 4 * size, len(data))
        self.assertEqual(self.ask("shape", {"recipe": {"face": {"wings": 1}}})[0], 400)
        self.assertEqual(self.ask("pull", {"recipe": {}, "point": 10 ** 9})[0], 400)

    def test_somebody_else_keeps_what_is_locked(self):
        mine = {"name": "", "locked": ["hat", "beard", "cap", "age"], "face": {"age": 51}, "wears": {"hat": "souwester", "beard": "chops"}, "colours": {"cap": "#c69a3f"}}
        seen = set()
        for seed in range(8):
            other = self.ask("somebody", {"recipe": mine, "seed": seed})[1]["recipe"]
            self.assertEqual((other["wears"]["hat"], other["wears"]["beard"], other["colours"]["cap"], other["face"]["age"]), ("souwester", "chops", "#c69a3f", 51))
            seen.add(other["wears"].get("haircut"))
        self.assertGreater(len(seen), 2)

    def test_somebody_is_described_and_what_is_locked_stays(self):
        said = {"who": "same", "name": "", "said": "Older now.", "missing": "a parrot", "face": {"age": 80, "nose_length": 1}, "body": {}, "wears": {"hat": "straw"}, "colours": {}}
        nan = Recipe("Nan", member("nan"), ("nose_length",)).plain()
        with mock.patch.object(self.studio, "claude", return_value=said) as claude:
            status, got = self.ask("describe", {"recipe": nan, "words": "older, in a straw hat", "who": None, "last": {"asked": "a nan"}})
        self.assertEqual((status, got["who"], got["said"], got["missing"], sorted(got["chosen"])), (200, "same", "Older now.", "a parrot", ["age", "hat"]))
        self.assertEqual((got["recipe"]["face"]["age"], got["recipe"]["wears"]["hat"]), (80, "straw"))
        self.assertEqual(got["recipe"]["face"].get("nose_length"), nan["face"].get("nose_length"))
        self.assertIn("a nan", claude.call_args.args[0])

    def test_model_and_effort_are_chosen_from_a_list(self):
        _, begin = self.ask("start")
        self.assertEqual((begin["asks"]["model"], begin["asks"]["effort"]), (creator.MODEL, creator.EFFORT))
        asked = {"recipe": Recipe("Nan", member("nan")).plain(), "words": "older"}
        said = {"who": "same", "name": "", "said": "", "missing": "", "face": {"age": 90}, "body": {}, "wears": {}, "colours": {}}
        with mock.patch.object(self.studio, "claude", return_value=said) as claude:
            for given, used in (({}, {"model": creator.MODEL, "effort": creator.EFFORT}), ({"model": "haiku", "effort": "high"}, {"model": "haiku", "effort": "high"})):
                self.assertEqual(self.ask("describe", {**asked, **given})[0], 200)
                self.assertEqual(claude.call_args.kwargs, used)
            claude.reset_mock()
            for wrong in ({"model": "opus & calc"}, {"model": "--help"}, {"effort": "enormous"}, {"model": ["opus"]}, {"effort": {}, "model": 3}):
                self.assertEqual(self.ask("describe", {**asked, **wrong})[0], 400, wrong)
            claude.assert_not_called()

    def test_a_description_that_comes_to_nothing_says_why(self):
        nan = Recipe("Nan", member("nan")).plain()
        with mock.patch.object(self.studio, "claude", side_effect=creator.Unheard("Claude took too long.")):
            self.assertEqual(self.ask("describe", {"recipe": nan, "words": "older"}), (503, {"error": "Claude took too long."}))
        for asked in ({"words": 7}, {"words": "older", "who": "both"}, {}):
            self.assertEqual(self.ask("describe", {"recipe": nan, **asked})[0], 400)
        self.assertEqual(self.ask("hush")[0], 200)

    def test_an_outfit_nobody_sells_is_refused(self):
        for dress in ("none-short-full-plain-none-gansey-none-trousers-seaboots", "crown-short-full-plain-none", "../x", None, 4):
            self.assertEqual(self.ask("plan", {"dress": dress})[0], 200 if dress == "none-short-full-plain-none-gansey-none-trousers-seaboots" else 400, dress)

    def test_an_unfinished_draft_is_made_whole(self):
        status, said = self.ask("check", {"recipe": {"face": {"age": 70}}})
        self.assertEqual((status, set(said["recipe"])), (200, {"name", "locked", "face", "body", "skin", "wears", "colours"}))
        self.assertEqual(self.ask("check", {"recipe": {"face": {"a_control_long_gone": 1}}})[0], 400)

    def test_a_build_leaves_other_peoples_files_alone(self):
        (self.out / "boy.glb").write_bytes(b"made another way")
        with mock.patch.object(creator, "blender", return_value="blender"), mock.patch.object(creator.Builder, "_work") as work:
            status, said = self.ask("build", {"recipe": {"name": "Boy"}})
            self.assertEqual(status, 409)
            self.assertIn("something else", said["error"])
            work.assert_not_called()
            (self.out / "boy.recipe.toml").write_text("", encoding="utf-8")               # now it is one of ours
            self.assertEqual(self.ask("build", {"recipe": {"name": "Boy"}, "over": "boy"})[0], 200)
            self.assertEqual(self.ask("build", {"recipe": {"name": "Girl"}})[0], 409)        # one at a time


if __name__ == "__main__":
    unittest.main()
