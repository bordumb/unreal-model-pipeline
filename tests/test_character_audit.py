"""A partial or blocked inspection cannot appear to be a full clean run."""
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from likeness.diagnostics.shared import audit


class Audit(TestCase):
    def setUp(self):
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name).resolve()
        self.home = self.root / "characters/person"
        self.home.mkdir(parents=True)
        self.enterContext(mock.patch.object(audit, "ROOT", self.root))
        self.process = self.enterContext(mock.patch.object(audit.subprocess, "run"))
        self.process.return_value.returncode = 0

    def report(self):
        return json.loads(next(self.root.glob("out/person/checks/*/report.json")).read_text())

    def test_all_collects_errors_and_missing_reviews(self):
        self.process.side_effect = [mock.Mock(returncode=1)] + [mock.Mock(returncode=0)] * 32
        self.assertEqual(audit.run(self.home, None), 1)
        result = self.report()
        self.assertEqual(result["scope"], "FULL")
        self.assertFalse(result["omitted"])
        self.assertEqual(result["checks"]["preflight"]["status"], "FAIL")
        self.assertEqual(result["checks"]["studio"]["status"], "BLOCKED")
        self.assertEqual(result["checks"]["clearance"]["status"], "PASS")
        self.assertEqual(result["checks"]["skin"]["status"], "REVIEW")
        self.assertCountEqual(result["slowest_first"], result["checks"])

    def test_legacy_roughness_requires_both_copies_and_all_current_inputs(self):
        from likeness.look import deliver

        review = self.home / "outputs/review_r01"
        rough = "light/skin_roughness.png"
        texture = "Unreal/Textures/01_skin_roughness.png"
        files = [texture, "images/front/studio.png", "images/profile/studio.png"]
        for path in [self.home / rough, *(review / name for name in files)]:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"same")
        manifest = dict(character=self.home.name, sources={},
                        inputs={rough: deliver.digest(self.home / rough), "shape": "current"},
                        files={name: deliver.digest(review / name) for name in files})
        (review / "manifest.json").write_text(json.dumps(manifest))
        with mock.patch.object(deliver, "references", return_value={}), mock.patch.object(
            deliver, "fitted_inputs", side_effect=lambda _: {"shape": "current"}
        ) as fitted:
            audit.validate(self.home, review)
            for path in [self.home / rough, review / texture]:
                path.write_bytes(b"changed")
                with self.assertRaises(ValueError):
                    audit.validate(self.home, review)
                path.write_bytes(b"same")
            fitted.side_effect = lambda _: {"shape": "different"}
            with self.assertRaises(ValueError):
                audit.validate(self.home, review)

    def test_targeted(self):
        self.assertEqual(audit.run(self.home, ["lashes"]), 0)
        self.assertEqual(self.process.call_count, 1)
        self.assertEqual(self.report()["scope"], "PARTIAL")
        self.assertIn("preflight", self.report()["omitted"])
        html = next(self.root.glob("out/person/checks/*/index.html")).read_text()
        self.assertIn("PARTIAL", html)
        self.assertIn('href="lashes.log"', html)
        self.assertNotIn('href="preflight.log"', html)

    def test_prerequisite(self):
        self.assertEqual(audit.run(self.home, ["backing"]), 1)
        self.assertEqual(list(self.report()["checks"]), ["skin", "backing"])

    def test_unknown_never_runs(self):
        with self.assertRaises(SystemExit):
            audit.run(self.home, ["eyelash_typo"])
        self.process.assert_not_called()

    def add_check(self, name):
        folder = self.root / "diagnostics"
        source = folder / name
        source.parent.mkdir(parents=True, exist_ok=True)
        source.touch()
        self.enterContext(mock.patch.object(audit, "DIAG", folder))
        self.enterContext(mock.patch.object(audit, "BIN", self.root / "build"))
        return source

    def test_discovered_in_full_run_and_gallery(self):
        self.add_check("hair/deep/new-example.check.mm")
        audit.run(self.home, None)
        result = self.report()
        self.assertEqual(result["checks"]["new-example"]["status"], "REVIEW")
        self.assertFalse(result["omitted"])
        cmd = self.process.call_args.args[0]
        self.assertEqual(cmd[:2], [audit.BIN / "new-example_check", self.home])
        self.assertEqual(cmd[2].name, "new-example")
        self.assertIn("new-example.log", next(self.root.glob("out/person/checks/*/index.html")).read_text())

    def test_build_failure_never_launches_old_binary(self):
        self.add_check("skin/testcase.check.cpp")
        self.process.side_effect = [mock.Mock(returncode=0), mock.Mock(returncode=1)]
        self.assertEqual(audit.run(self.home, ["testcase"]), 1)
        self.assertEqual(self.report()["checks"]["testcase"]["status"], "FAIL")
        self.assertEqual(self.process.call_args.args[0][-1], "testcase_check")
        self.assertEqual(self.process.call_count, 2)

    def test_unclassified_source_is_not_silently_skipped(self):
        self.add_check("eyes/missing.cpp")
        with self.assertRaisesRegex(SystemExit, "Unclassified"):
            audit.run(self.home, None)
        self.process.assert_not_called()

    def test_duplicate_cannot_shadow_existing_check(self):
        self.add_check("hair/skin.check.mm")
        with self.assertRaisesRegex(SystemExit, "Duplicate"):
            audit.run(None, None)

    def test_rear_is_default(self):
        self.assertIn("rear", [job[0] for job in audit.jobs(*[self.home] * 4)])
