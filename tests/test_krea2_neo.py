import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from tools import krea2_neo as neo


class NeoSetupTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.source = self.root / "Forge" / "webui"
        self.destination = self.root / "Neo"
        self.checkpoint = self.source / "models" / "Stable-diffusion" / neo.CHECKPOINT
        self.checkpoint.parent.mkdir(parents=True)
        self.checkpoint.write_bytes(b"GGUF")

    def test_validate_separate_paths(self):
        self.assertEqual(neo.validate_paths(self.source, self.destination),
                         (self.source, self.destination))

    def test_reject_same_and_nested_paths(self):
        for dest in (self.source, self.source / "Neo", self.source.parent):
            with self.subTest(dest=dest):
                with self.assertRaisesRegex(ValueError, "separate"):
                    neo.validate_paths(self.source, dest)

    def test_reject_invalid_gguf(self):
        self.checkpoint.write_bytes(b"invalid")
        with self.assertRaisesRegex(ValueError, "GGUF header"):
            neo.validate_paths(self.source, self.destination)

    def test_reject_missing_checkpoint(self):
        self.checkpoint.unlink()
        with self.assertRaises(FileNotFoundError):
            neo.validate_paths(self.source, self.destination)

    def make_checkout(self):
        self.destination.mkdir()
        (self.destination / ".git").mkdir()
        engine = self.destination / "backend" / "diffusion_engine" / "krea.py"
        engine.parent.mkdir(parents=True)
        engine.touch()

    def test_prepare_does_not_clone_over_existing_directory(self):
        self.destination.mkdir()
        with patch.object(neo.subprocess, "run") as run:
            with self.assertRaisesRegex(ValueError, "standalone Git clone"):
                neo.prepare_checkout(self.destination)
            run.assert_not_called()

    def test_existing_verified_checkout_is_reused(self):
        self.make_checkout()
        with patch.object(neo, "git_output", side_effect=[neo.NEO_URL, neo.NEO_SHA, ""]), \
             patch.object(neo.subprocess, "run") as run:
            neo.prepare_checkout(self.destination)
            run.assert_not_called()

    def test_reject_wrong_origin_or_revision_or_dirty_checkout(self):
        self.make_checkout()
        for outputs in (["https://example.com/other.git"], [neo.NEO_URL, "badsha"],
                        [neo.NEO_URL, neo.NEO_SHA, " M launch.py"]):
            with self.subTest(outputs=outputs):
                with patch.object(neo, "git_output", side_effect=outputs):
                    with self.assertRaises(ValueError):
                        neo.prepare_checkout(self.destination)

    def test_prepare_clones_pin_and_checks_revision(self):
        def fake_clone(*args, **kwargs):
            self.make_checkout()
        with patch.object(neo, "git_output", side_effect=[neo.NEO_URL, neo.NEO_SHA, ""]), \
             patch.object(neo.subprocess, "run", side_effect=fake_clone) as run:
            neo.prepare_checkout(self.destination)
            self.assertIn(neo.NEO_TAG, run.call_args.args[0])
            self.assertIn(str(self.destination), run.call_args.args[0])

    def test_launch_uses_new_venv_cuda_before_webui(self):
        self.destination.mkdir()
        with patch.object(neo.sys, "version_info", (3, 13, 12)), \
             patch.object(neo.subprocess, "run") as run:
            neo.launch_neo(self.source, self.destination)
            commands = [c.args[0] for c in run.call_args_list]
            self.assertEqual(len(commands), 4)
            self.assertIn("venv", commands[0])
            self.assertIn(neo.TORCH_PACKAGES[0], commands[1])
            self.assertIn(neo.CUDA_TEST, commands[2])
            self.assertIn("launch.py", commands[3])
            self.assertIn(str(self.source), commands[3])
            self.assertIn("--lowvram", commands[3])
            self.assertNotIn("--skip-torch-cuda-test", commands[3])
            self.assertNotIn("--listen", commands[3])
            self.assertEqual(run.call_args.kwargs["cwd"], self.destination)

    def test_cuda_failure_prevents_launch(self):
        self.destination.mkdir()
        with patch.object(neo.sys, "version_info", (3, 13, 12)), \
             patch.object(neo.subprocess, "run", side_effect=[
                 None, None, subprocess.CalledProcessError(1, ["cuda test"])
             ]) as run:
            with self.assertRaises(subprocess.CalledProcessError):
                neo.launch_neo(self.source, self.destination)
            self.assertEqual(len(run.call_args_list), 3)
            self.assertTrue(all("launch.py" not in c.args[0] for c in run.call_args_list))

    def test_wrong_python_does_not_install(self):
        with patch.object(neo.sys, "version_info", (3, 12, 0)), \
             patch.object(neo.subprocess, "run") as run:
            with self.assertRaisesRegex(ValueError, "Python 3.13"):
                neo.launch_neo(self.source, self.destination)
            run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
