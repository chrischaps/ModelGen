"""Somebody in words: whatever comes back from Claude, only a sound person comes out. Nothing here asks Claude itself."""

import json
import os
import random
import sys
import tempfile
import threading
import time
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

from modelgen import describe
from modelgen.cast import member
from modelgen.describe import Claude, Unheard, brief, made, question, schema
from modelgen.face import CONTROLS, Face
from modelgen.generators.keeper import BODY, SKIN
from modelgen.parts import SHELF
from modelgen.recipe import COLOURS, Recipe
from modelgen.sculpt import faults

BLANK = {"who": "same", "name": "", "said": "", "missing": "", "face": {}, "body": {}, "wears": {}, "colours": {}}
BAKER = {**BLANK, "who": "new", "name": "Walter", "said": "This is Walter.", "face": {"age": 61, "rugged": 0.8, "nose_width": 0.8, "mouth_corners": 0.6}, "body": {"girth": 1.2, "belly": 0.7},
         "wears": {"hat": "none", "over": "apron", "beard": "none"}, "colours": {"coat": "#e0d6c2"}}


def answer(**parts):
    return {**BLANK, **parts}


class MadeTests(unittest.TestCase):
    def setUp(self):
        self.boxer = Recipe.of(Recipe("Boxer", member("boxer")).plain())            # as a page or a file would send them

    def changed(self, after, before=None):
        a, b = after.spec, (before or self.boxer).spec
        return ({n for n in CONTROLS if a.face[n] != b.face[n]} | {n for n in (*BODY, *SKIN) if getattr(a, n) != getattr(b, n)} | {n for n in COLOURS if getattr(a, n) != getattr(b, n)}
                | {n for n in SHELF if getattr(a.wears, n) != getattr(b.wears, n)})

    def test_somebody_new_is_who_was_described(self):
        got = made(BAKER, self.boxer)
        self.assertEqual((got.recipe.name, got.recipe.spec.face["nose_width"], got.recipe.spec.wears.over, got.recipe.plain()["colours"]["coat"]), ("Walter", 0.8, "apron", "#e0d6c2"))
        self.assertEqual(got.recipe.spec.face["nose_crook"], 0, "nothing of whoever was there before is left")
        self.assertEqual(got.recipe, made(BAKER, Recipe()).recipe, "the same answer makes the same person")

    def test_a_change_changes_only_that(self):
        got = made(answer(face={"age": 68, "mouth_corners": 0.7}, wears={"hat": "straw"}), self.boxer)
        self.assertEqual(self.changed(got.recipe), {"age", "mouth_corners", "hat"})
        self.assertEqual((set(got.chosen), got.recipe.name), ({"age", "mouth_corners", "hat"}, "Boxer"))

    def test_what_is_locked_stays_whoever_comes(self):
        held = ("age", "mouth_corners", "girth", "belly", "hat", "beard", "over", "skin", "coat")
        boxer = replace(self.boxer, locked=held)
        for said in (BAKER, {**BAKER, "who": "same"}):
            got = made(said, boxer)
            self.assertFalse(self.changed(got.recipe, boxer) & set(held), said["who"])
            self.assertFalse(set(got.chosen) & set(held))
            self.assertEqual(got.recipe.locked, held)
            self.assertIn("nose_width", got.chosen)

    def test_nonsense_is_left_out_and_the_rest_is_held_to_its_ends(self):
        got = made(answer(face={"age": 4000, "nose_length": -9, "wings": 1, "brow_height": "high", "eye_size": float("nan"), "chin_out": True, "jowls": None}, body={"height": 9, "head": "big"},
                          wears={"hat": "crown", "over": "apron", "cape": "red"}, colours={"skin": "blue", "hair": "#aabbcc", "tail": "#ffffff", "cap": 3}), self.boxer)
        self.assertEqual(self.changed(got.recipe), {"age", "nose_length", "height", "over", "hair"})
        self.assertEqual((got.recipe.spec.face["age"], got.recipe.spec.face["nose_length"], got.recipe.spec.height), (CONTROLS["age"].high, -1, BODY["height"].high))

    def test_an_answer_that_is_not_a_person_makes_nobody(self):
        for said in (None, [], "hello", {}, BLANK, answer(face=[1]), answer(face={"wings": 1}), answer(said=7)):
            with self.assertRaises(Unheard, msg=repr(said)):
                made(said, self.boxer)
        with self.assertRaisesRegex(Unheard, "no parrot"):
            made(answer(said="I have no parrot."), self.boxer)

    def test_everybody_who_comes_out_can_be_built(self):
        ends = ({n: random.Random(f"{seed} {n}").choice((c.low, c.high)) for n, c in CONTROLS.items()} for seed in range(60))
        far = next(face for face in ends if faults(Face.of(face)))                  # further than skin can bear
        got = made(answer(face=far), self.boxer)
        self.assertEqual((faults(got.recipe.spec.face), got.softened), ([], True))
        held = tuple(n for n in CONTROLS if got.recipe.spec.face[n] != far[n])[:2]     # two that easing would move
        self.assertEqual(len(held), 2)
        stubborn = replace(self.boxer, locked=held, spec=replace(self.boxer.spec, face=self.boxer.spec.face.but(**{n: far[n] for n in held})))
        got = made(answer(face=far), stubborn)
        self.assertEqual((faults(got.recipe.spec.face), got.softened), ([], True))
        self.assertFalse(self.changed(got.recipe, stubborn) & set(held))

    def test_a_child_is_built_as_one(self):
        for who in ("new", "same"):
            spec = made({**BAKER, "who": who, "face": {"age": 9}, "body": {"height": 0.75, "bust": 1, "hips": 1}}, Recipe("", member("singer"))).recipe.spec
            self.assertEqual((spec.bust, spec.hips, spec.height), (0, 0, 0.75), who)

    def test_the_asker_can_settle_whether_it_is_somebody_new(self):
        self.assertEqual(made({**BAKER, "who": "same"}, self.boxer, "new").who, "new")
        self.assertEqual(made(BAKER, self.boxer, "same").recipe.spec.face["nose_crook"], self.boxer.spec.face["nose_crook"])

    def test_they_can_be_given_another_name_and_nothing_else(self):
        got = made(answer(name="  Bess \n Crabbe "), self.boxer)
        self.assertEqual((got.recipe.name, self.changed(got.recipe)), ("Bess Crabbe", set()))


class ToldTests(unittest.TestCase):
    def test_claude_is_told_of_every_control_there_is(self):
        told = brief()
        for name in (*CONTROLS, *BODY, *SKIN, *SHELF):
            self.assertIn(f"\n- {name}: ", told)
        for c in (*CONTROLS.values(), *BODY.values(), *SKIN.values()):
            self.assertIn(f"{c.low:g} is {c.less}, {c.high:g} is {c.more}", told)
        for shelf in SHELF.values():
            for name in shelf:
                self.assertIn(f"{name} (", told)
        for name in COLOURS:
            self.assertIn(name, told.split('Under "colours"')[1].split("\n")[0])

    def test_an_answer_has_room_for_every_control_and_nothing_else(self):
        parts = schema()["properties"]
        for part, names in (("face", CONTROLS), ("body", BODY), ("skin", SKIN), ("wears", SHELF), ("colours", COLOURS)):
            self.assertEqual((set(parts[part]["properties"]), parts[part]["additionalProperties"]), (set(names), False))

    def test_who_there_is_now_is_told_in_full(self):
        asked = json.loads(question("older", Recipe("Nan", member("nan"), ("hat",)), "same", {"asked": "a nan"}))
        self.assertEqual((asked["asked"], asked["who"], asked["locked"], asked["asked just before"]), ("older", "same", ["hat"], {"asked": "a nan"}))
        self.assertEqual((set(asked["now"]["wears"]), set(asked["now"]["body"]), set(asked["now"]["skin"]), set(asked["now"]["colours"])), (set(SHELF), set(BODY), set(SKIN), set(COLOURS)))
        self.assertEqual(asked["now"]["face"]["age"], member("nan").face["age"])

    def test_the_same_words_are_not_always_the_same_person(self):
        thrown = {json.dumps(json.loads(question("a baker", Recipe(), dice=random.Random(n)))["thrown for"]) for n in range(20)}
        self.assertGreater(len(thrown), 15)


FAKE = """
import json, os, sys, time
from pathlib import Path
here = Path(__file__).parent
told = Path(sys.argv[sys.argv.index("--system-prompt-file") + 1])
(here / "heard.json").write_text(json.dumps({"args": sys.argv[1:], "asked": sys.stdin.buffer.read().decode("utf-8"), "folder": sorted(os.listdir()), "told": told.read_text(encoding="utf-8")}))
time.sleep(float((here / "wait").read_text()) if (here / "wait").exists() else 0)
sys.stdout.buffer.write((here / "say").read_bytes())
"""


class ClaudeTests(unittest.TestCase):
    """The command, stood in for by a script that writes down what it was given."""

    def setUp(self):
        kept = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(kept.cleanup)
        self.here = Path(kept.name)
        (self.here / "fake.py").write_text(FAKE)
        python = getattr(sys, "_base_executable", None) or sys.executable
        if "python" not in Path(python).name.lower():                    # inside Blender
            python = next(p for p in (Path(sys.prefix) / "bin" / "python.exe", Path(sys.prefix) / "bin" / f"python3.{sys.version_info[1]}") if p.exists())
        command = self.here / ("claude.cmd" if os.name == "nt" else "claude")
        command.write_text(f'@"{python}" "{self.here / "fake.py"}" %*\n' if os.name == "nt" else f'#!/bin/sh\nexec "{python}" "{self.here / "fake.py"}" "$@"\n')
        command.chmod(0o755)
        patch = mock.patch.object(describe, "program", return_value=str(command))
        patch.start()
        self.addCleanup(patch.stop)

    def say(self, said, **more):
        (self.here / "say").write_text(json.dumps({"type": "result", "structured_output": said, **more}), encoding="utf-8")

    def test_words_are_never_part_of_the_command(self):
        self.say(BAKER)
        words = 'a baker" & echo gone > here.txt & rem "  $(ls) `ls` %PATH% café --tools Bash'
        got = describe.describe(words)
        self.assertEqual(got.recipe.name, "Walter")
        heard = json.loads((self.here / "heard.json").read_text())
        self.assertEqual(json.loads(heard["asked"])["asked"], " ".join(words.split()))
        self.assertNotIn("baker", " ".join(heard["args"]))
        self.assertEqual((heard["told"], heard["folder"]), (brief(), ["brief.txt"]))

    def test_it_is_given_no_tools_and_leaves_nothing_behind(self):
        self.say(BAKER)
        Claude()("{}")
        args = json.loads((self.here / "heard.json").read_text())["args"]
        self.assertEqual(args[args.index("--tools") + 1], "")
        self.assertEqual(json.loads(args[args.index("--json-schema") + 1]), schema())
        self.assertLessEqual({"--safe-mode", "--strict-mcp-config", "--no-session-persistence"}, set(args))

    def test_no_answer_is_said_in_words(self):
        for said, why in ((json.dumps({"result": "Not logged in", "is_error": True}), "Not logged in"), ("Segmentation fault", "Segmentation fault"), ("", "said nothing"), ("[]", "couldn't answer")):
            (self.here / "say").write_text(said)
            with self.assertRaisesRegex(Unheard, why):
                Claude()("{}")
        with mock.patch.object(describe, "program", return_value=None), self.assertRaisesRegex(Unheard, "claude command"):
            Claude()("{}")

    def test_model_and_effort_are_the_askers_or_else_the_usual(self):
        self.say(BAKER)
        for given, used in (({}, ("opus", "low")), ({"model": "haiku", "effort": "max"}, ("haiku", "max")), ({"effort": "high"}, ("opus", "high"))):
            Claude()("{}", **given)
            args = json.loads((self.here / "heard.json").read_text())["args"]
            self.assertEqual((args[args.index("--model") + 1], args[args.index("--effort") + 1]), used)

    def test_it_can_be_stopped_and_asked_again(self):
        self.say(BAKER)
        claude, ended = Claude(), []

        def ask():
            try:
                ended.append(claude("{}"))
            except Unheard as why:
                ended.append(str(why))

        (self.here / "wait").write_text("20")
        begun, thread = time.monotonic(), threading.Thread(target=ask)
        thread.start()
        while not (self.here / "heard.json").exists() and time.monotonic() - begun < 10:       # it is well under way
            time.sleep(0.01)
        claude.stop()
        thread.join(12)
        self.assertEqual(ended, ["Stopped."])
        (self.here / "wait").unlink()
        self.assertEqual(claude("{}"), BAKER)

    def test_it_is_not_waited_for_for_ever(self):
        self.say(BAKER)
        (self.here / "wait").write_text("20")
        begun = time.monotonic()
        with mock.patch.dict(describe.EFFORTS, low=0.5), self.assertRaisesRegex(Unheard, "too long"):
            Claude()("{}")
        self.assertLess(time.monotonic() - begun, 12)

    def test_nothing_and_too_much_are_not_asked(self):
        for words in ("", "  \n ", "a baker " * 100):
            with self.assertRaises(Unheard):
                describe.describe(words, ask=lambda _: self.fail("asked"))


if __name__ == "__main__":
    unittest.main()
