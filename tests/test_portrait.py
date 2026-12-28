"""Exercise the public command without a character fixture or a running editor."""
from contextlib import redirect_stdout
import hashlib
from io import StringIO
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pipeline
from core import portrait


class Portrait(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        a, b = self.root / "a.PNG", self.root / "b.jpeg"
        a.write_bytes(b"front")
        b.write_bytes(b"profile")
        self.enterContext(patch.object(pipeline, "ROOT", self.root))
        self.enterContext(patch.object(pipeline, "CHARS", self.root / "characters"))
        self.enterContext(patch.object(sys, "argv", ["pipeline.py", "portrait", "Test",
                                                     "--front", str(a), "--profile", str(b)]))
        self.process = self.enterContext(patch.object(portrait.subprocess, "run"))
        self.process.return_value.returncode = 0

    def test_missing_dependencies_leave_no_character(self):
        with self.assertRaisesRegex(SystemExit, "setup incomplete"):
            pipeline.main()
        self.process.assert_not_called()
        self.assertFalse(pipeline.CHARS.exists())

    def test_photos_gate_unreal(self):
        self.process.return_value.returncode = 3
        with patch.object(portrait, "prerequisites", return_value=[]):
            self.assertEqual(pipeline.main(), 3)
        self.assertEqual(self.process.call_count, 1)
        first = self.process.call_args.args[0]
        self.assertEqual(first[1:3], ["stage", "check"])
        self.assertNotIn("--allow-editor", first)
        folder = pipeline.CHARS / first[3] / "reference"
        self.assertEqual((folder / "albedo_prop.png").read_bytes(), b"front")
        self.assertEqual((folder / "side_profile.jpeg").read_bytes(), b"profile")

    def test_full_workflow_preserves_audit_failure(self):
        def execute(argv, **kwargs):
            return Mock(returncode=int(argv[1] == self.root / "pipeline.py" and argv[2] == "check"))
        self.process.side_effect = execute
        with patch.object(portrait, "prerequisites", return_value=[]):
            self.assertEqual(pipeline.main(), 1)
        steps = [call.args[0][2] for call in self.process.call_args_list]
        self.assertEqual(steps, ["check", "read", "solve", "match", "wear", "pose", "skin",
                                 "hair", "lashes", "studio-live", "coat-live", "eyes-live",
                                 "strands", "gloss-live", "deliver", "check"])

    def test_same_input_fails_early(self):
        sys.argv[-1] = sys.argv[-3]
        with self.assertRaisesRegex(SystemExit, "separate"):
            pipeline.main()
        self.process.assert_not_called()

    def existing(self):
        home = pipeline.CHARS / "test_abcdef"
        ref = home / "reference"
        ref.mkdir(parents=True)
        (ref / "albedo_prop.jpg").write_bytes(b"original")
        (ref / "side_profile.jpg").write_bytes(b"side")
        (home / "recipe.json").write_text("{}")
        (home / "shape").mkdir()
        (home / "shape/head.npy").write_bytes(b"previous")
        (home / "outputs").mkdir()
        (home / "outputs/keep").write_bytes(b"package")
        sys.argv = ["pipeline.py", "portrait", home.name, "--rebuild"]
        self.enterContext(patch.object(portrait, "prerequisites", return_value=[]))
        return home

    def test_rebuild_from_originals_rolls_back_on_fit_failure(self):
        home = self.existing()
        def execute(argv, **kwargs):
            if argv[2] == "read":
                self.assertFalse((home / "shape/head.npy").exists())
                (home / "shape/head.npy").write_bytes(b"incomplete")
                return Mock(returncode=2)
            return Mock(returncode=0)
        self.process.side_effect = execute
        self.assertEqual(pipeline.main(), 2)
        self.assertEqual((home / "shape/head.npy").read_bytes(), b"previous")
        self.assertEqual((home / "outputs/keep").read_bytes(), b"package")

    def test_delivered_rebuild_kept_on_failed_audit(self):
        home = self.existing()
        def execute(argv, **kwargs):
            if argv[2] == "solve":
                (home / "shape/head.npy").write_bytes(b"current")
            return Mock(returncode=int(argv[1] == self.root / "pipeline.py" and argv[2] == "check"))
        self.process.side_effect = execute
        self.assertEqual(pipeline.main(), 1)
        self.assertEqual((home / "shape/head.npy").read_bytes(), b"current")
        self.assertEqual((home / "reference/albedo_prop.jpg").read_bytes(), b"original")
        self.assertEqual((home / "outputs/keep").read_bytes(), b"package")

    def test_rebuild_source_failure_preserves_fit(self):
        home = self.existing()
        sys.argv.append("--review-rejected")
        self.process.return_value = Mock(returncode=1, stdout="Internal error")
        self.assertEqual(pipeline.main(), 1)
        self.assertEqual(self.process.call_count, 1)
        self.assertEqual((home / "shape/head.npy").read_bytes(), b"previous")

    def test_explicit_review_keeps_source_rejection(self):
        self.existing()
        sys.argv.append("--review-rejected")
        self.process.side_effect = lambda argv, **kw: (Mock(returncode=1, stdout="REJECT: 1 failed")
                                                      if argv[1:3] == ["stage", "check"] else Mock(returncode=0))
        self.assertEqual(pipeline.main(), 1)
        self.assertEqual(self.process.call_args.args[0][1:3], [self.root / "pipeline.py", "check"])

    def fitted(self, *flags):
        home = self.existing()
        measurements = {}
        for view, stem in (("front", "albedo_prop"), ("side", "side_profile")):
            file = f"reference/{stem}.jpg"
            measurements[view] = {"photo": file, "sha1": hashlib.sha1((home / file).read_bytes()).hexdigest()}
        (home / "measured.json").write_text(json.dumps(measurements))
        for name in ("look/eyes.json", "hair/Lashes.glb", "hair/Hair.glb", "light/skin.png"):
            (home / name).parent.mkdir(exist_ok=True)
            (home / name).write_bytes(b"original")
        sys.argv = ["pipeline.py", "apply", home.name, *flags]
        return home

    def steps(self):
        return [call.args[0][2] for call in self.process.call_args_list]

    def test_apply_list_and_plan_are_offline_and_read_only(self):
        sys.argv = ["pipeline.py", "apply", "--list"]
        with redirect_stdout(StringIO()) as output:
            self.assertEqual(pipeline.main(), 0)
        self.assertIn("--jaw-front", output.getvalue())
        self.assertIn("eye-depth", output.getvalue().split("Report-only")[1])
        home = self.fitted("--eyes", "--lashes", "--dry-run")
        with redirect_stdout(StringIO()) as output:
            self.assertEqual(pipeline.main(), 0)
        self.assertIn("check → lashes → eyes-live → deliver → full audit", output.getvalue())
        self.assertFalse((self.root / "out").exists())
        self.assertEqual((home / "look/eyes.json").read_bytes(), b"original")
        self.process.assert_not_called()

    def test_invalid_apply_never_falls_back_to_rebuild(self):
        home = self.fitted()
        for flags in ([], [home.name, "--jaw"], [home.name, "--eye-depth"],
                      [home.name, "--hair-colour"], ["--list", "--lashes"], ["../test_abcdef"]):
            sys.argv = ["pipeline.py", "apply", *flags]
            with self.subTest(flags=flags), self.assertRaises(SystemExit):
                pipeline.main()
        self.process.assert_not_called()
        self.assertFalse((self.root / "out").exists())

    def test_apply_all_uses_the_rebuild_commands(self):
        home = self.existing()
        self.assertEqual(pipeline.main(), 0)
        rebuild = self.process.call_args_list.copy()
        self.process.reset_mock()
        sys.argv = ["pipeline.py", "apply", home.name]
        self.assertEqual(pipeline.main(), 0)
        self.assertEqual(self.process.call_args_list, rebuild)

    def test_jaw_reuses_measurements_and_rebuilds_all_dependents(self):
        home = self.fitted("--jaw-front", "--skin")
        page = (home / "measured.json").read_bytes()
        def execute(argv, **kwargs):
            if argv[2] == "solve":
                self.assertEqual((home / "measured.json").read_bytes(), page)
                self.assertFalse((home / "shape/head.npy").exists())
                self.assertFalse((home / "look/eyes.json").exists())
                (home / "shape/head.npy").write_bytes(b"refit")
            return Mock(returncode=0)
        self.process.side_effect = execute
        self.assertEqual(pipeline.main(), 0)
        self.assertEqual(self.steps(), ["check", "solve", "match", "wear", "pose", "skin", "hair", "lashes",
                                        "studio-live", "coat-live", "eyes-live", "strands", "gloss-live",
                                        "deliver", "check"])
        self.assertEqual((home / "shape/head.npy").read_bytes(), b"refit")
        self.assertEqual((home / "outputs/keep").read_bytes(), b"package")
        prior = next(self.root.glob("out/*/before-portrait-*"))
        self.assertEqual((prior / "shape/head.npy").read_bytes(), b"previous")

    def test_collar_uses_delivery_without_rebuilding_the_head(self):
        home = self.fitted("--collar")
        self.assertEqual(pipeline.main(), 0)
        self.assertEqual(self.steps(), ["check", "deliver", "check"])
        self.assertEqual((home / "shape/head.npy").read_bytes(), b"previous")

    def test_scalp_reprojects_and_regrows_once(self):
        self.fitted("--scalp", "--hair", "--collar")
        self.assertEqual(pipeline.main(), 0)
        self.assertEqual(self.steps(), ["check", "skin", "hair", "coat-live", "strands", "gloss-live",
                                        "deliver", "check"])

    def test_combine_fixes_in_pipeline_order_once(self):
        home = self.fitted("--hair-color", "--skin", "--chin", "--eyes", "--shoulder", "--skin")
        self.assertEqual(pipeline.main(), 0)
        self.assertEqual(self.steps(), ["check", "skin", "coat-live", "eyes-live", "strands",
                                        "gloss-live", "deliver", "check"])
        self.assertEqual(self.process.call_args.args[0], [sys.executable, self.root / "pipeline.py", "check", home.name])
        self.assertEqual((home / "shape/head.npy").read_bytes(), b"previous")

    def test_ears_rebuild_skin_once_without_refitting_head(self):
        self.fitted("--ears", "--skin")
        self.assertEqual(pipeline.main(), 0)
        self.assertEqual(self.steps(), ["check", "skin", "coat-live", "deliver", "check"])

    def test_hair_colour_reuses_groom(self):
        self.fitted("--hair-color")
        self.assertEqual(pipeline.main(), 0)
        self.assertEqual(self.steps(), ["check", "strands", "gloss-live", "deliver", "check"])
        self.assertIn("--allow-editor", self.process.call_args_list[2].args[0])

    def test_silver_fit_rebuilds_vertex_pigment_once(self):
        home = self.fitted("--hair-color")
        (home / "recipe.json").write_text('{"hair_traits":{"pattern":"coily","graying":{"ratio":0.1,"distribution":"temples"}}}')
        self.assertEqual(pipeline.main(), 0)
        self.assertEqual(self.steps(), ["check", "hair", "coat-live", "strands", "gloss-live", "deliver", "check"])

    def test_beard_colour_also_rebuilds_groom(self):
        home = self.fitted("--hair-color")
        (home / "recipe.json").write_text('{"beard_traits":{"pattern":"coily"}}')
        self.assertEqual(pipeline.main(), 0)
        self.assertEqual(self.steps(), ["check", "hair", "coat-live", "strands", "gloss-live", "deliver", "check"])

    def test_regrowth_refreshes_scalp_and_colour(self):
        self.fitted("--hair")
        self.assertEqual(pipeline.main(), 0)
        self.assertEqual(self.steps(), ["check", "hair", "coat-live", "strands", "gloss-live", "deliver", "check"])

    def test_related_diagnostics_share_one_repair_and_one_delivery(self):
        self.fitted("--nape", "--rear", "--ear-sweep", "--taper", "--locks", "--backing")
        self.assertEqual(pipeline.main(), 0)
        self.assertEqual(self.steps(), ["check", "skin", "hair", "coat-live", "strands",
                                        "gloss-live", "deliver", "check"])

    def test_outdoors_rebuilds_shape_scalp_and_collar_without_retracking(self):
        self.fitted("--outdoors", "--collar")
        self.assertEqual(pipeline.main(), 0)
        self.assertEqual(self.steps(), ["check", "solve", "match", "wear", "pose", "skin", "hair",
                                        "lashes", "studio-live", "coat-live", "eyes-live", "strands",
                                        "gloss-live", "deliver", "check"])

    def test_targeted_apply_requires_current_photos_and_measurements(self):
        home = self.fitted("--lashes")
        (home / "reference/side_profile.jpg").write_bytes(b"changed")
        with self.assertRaisesRegex(SystemExit, "measured"):
            pipeline.main()
        (home / "measured.json").unlink()
        with self.assertRaisesRegex(SystemExit, "measurements"):
            pipeline.main()
        self.process.assert_not_called()

    def test_incomplete_backup_leaves_live_fit_in_place(self):
        home = self.fitted("--skin")
        with patch.object(portrait.shutil, "copytree", side_effect=OSError("disk full")):
            with self.assertRaisesRegex(OSError, "disk full"):
                pipeline.main()
        self.assertEqual(self.steps(), ["check"])
        self.assertEqual((home / "look/eyes.json").read_bytes(), b"original")
        self.assertEqual((home / "light/skin.png").read_bytes(), b"original")

    def test_preset_hair_has_no_photographic_colour_fit(self):
        home = self.fitted("--hair-color")
        (home / "recipe.json").write_text('{"hair":{"preset":true,"style":"sample"}}')
        with self.assertRaisesRegex(SystemExit, "Preset hair"):
            pipeline.main()
        self.process.assert_not_called()

    def test_targeted_apply_restores_previous_fit_if_delivery_fails(self):
        home = self.fitted("--lashes", "--eyes")
        def execute(argv, **kwargs):
            if argv[2] == "lashes":
                (home / "hair/Lashes.glb").write_bytes(b"new")
            if argv[2] == "eyes-live":
                self.assertEqual((home / "look/eyes.json").read_bytes(), b"original")
                (home / "look/eyes.json").write_bytes(b"new")
            return Mock(returncode=3 if argv[2] == "deliver" else 0)
        self.process.side_effect = execute
        self.assertEqual(pipeline.main(), 3)
        self.assertEqual(self.steps(), ["check", "lashes", "eyes-live", "deliver"])
        for name in ("hair/Lashes.glb", "hair/Hair.glb", "look/eyes.json"):
            self.assertEqual((home / name).read_bytes(), b"original")
        failed = next(self.root.glob("out/*/before-portrait-*/incomplete"))
        self.assertEqual((failed / "hair/Lashes.glb").read_bytes(), b"new")
        self.assertFalse((failed / "hair/Hair.glb").exists())

    def test_targeted_apply_keeps_delivered_fit_and_failed_audit(self):
        home = self.fitted("--eyes")
        def execute(argv, **kwargs):
            if argv[2] == "eyes-live":
                (home / "look/eyes.json").write_bytes(b"new")
            return Mock(returncode=4 if argv[1:3] == [self.root / "pipeline.py", "check"] else 0)
        self.process.side_effect = execute
        self.assertEqual(pipeline.main(), 4)
        self.assertEqual(self.steps(), ["check", "eyes-live", "deliver", "check"])
        self.assertEqual((home / "look/eyes.json").read_bytes(), b"new")
        prior = next(self.root.glob("out/*/before-portrait-*"))
        self.assertEqual((prior / "look/eyes.json").read_bytes(), b"original")
        self.assertFalse((prior / "hair").exists())

    def test_targeted_review_keeps_source_rejection(self):
        self.fitted("--lashes", "--review-rejected")
        self.process.side_effect = lambda argv, **kw: (Mock(returncode=1, stdout="REJECT: 1 failed")
                                                      if argv[1:3] == ["stage", "check"] else Mock(returncode=0))
        self.assertEqual(pipeline.main(), 1)
        self.assertEqual(self.steps(), ["check", "lashes", "deliver", "check"])
