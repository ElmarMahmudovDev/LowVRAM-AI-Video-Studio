import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from studio import runner, monitor

NORMAL = dict(ac=True, gpu_c=50, ram_pct=30, gpu_pct=0, vram_mib=200)


class Controls(unittest.TestCase):
    def test_start(self):
        self.assertIsNone(monitor.preflight(NORMAL))
        for change in (dict(ac=False), dict(gpu_c=75), dict(ram_pct=40)):
            self.assertTrue(monitor.preflight(NORMAL | change))

    def test_consecutive(self):
        for key, threshold in [('gpu_c', 90), ('ram_pct', 95)]:
            guard = monitor.Guard()
            sample = NORMAL | {key: threshold}
            self.assertIsNone(guard.check(sample, 0))
            self.assertIsNone(guard.check(NORMAL, 1))
            self.assertIsNone(guard.check(sample, 2))
            self.assertTrue(guard.check(sample, 3))

    def test_power(self):
        guard = monitor.Guard()
        battery = NORMAL | dict(ac=False)
        self.assertIsNone(guard.check(battery, 0))
        self.assertIsNone(guard.check(NORMAL, 4))
        self.assertIsNone(guard.check(battery, 6))
        self.assertIsNone(guard.check(battery, 10))
        self.assertEqual(guard.check(battery, 11), "AC power lost")

    @patch("studio.monitor.subprocess.run")
    def test_gpu_count(self, run):
        run.return_value.stdout = "60, 1024, 10\n65, 128, 10"
        with self.assertRaises(ValueError):
            monitor.sample()


class Jobs(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.home = Path(d.name).resolve()
        self.root = self.home / "output test"
        self.job = self.home / "clip.json"
        self.stub = self.home / "wgp.py"
        self.data = dict(model_type="ti2v_2_2_fastwan", resolution="704x1280", prompt="test")
        self.job.write_text(json.dumps(self.data))
        self.config = runner.plan(self.job)

    def run_stub(self, code, seconds=5):
        self.stub.write_text(code)
        runner.render(self.home, self.job, self.root, self.config, seconds, lambda: NORMAL)

    def test_profiles(self):
        self.assertEqual(self.config["profile"], 5)
        self.assertEqual(runner.plan(self.job, True)["tile"], 384)
        self.assertEqual(runner.plan(self.job, True, 128)["tile"], 128)
        self.assertEqual(runner.plan(Path("examples/lantern.json"))["profile"], 4)
        with self.assertRaises(ValueError):
            runner.plan(self.job, True, 512)

    def test_multi(self):
        for obj in ([self.data]*2, self.data | dict(batch_size=2),
                    self.data | dict(prompt="one\ntwo"), self.data | dict(repeat_generation=2)):
            self.job.write_text(json.dumps(obj))
            with self.assertRaises(ValueError):
                runner.plan(self.job, True)

    def test_checkpoint(self):
        self.run_stub("import sys,pathlib\nassert '--process' in sys.argv\n"
                      "(pathlib.Path(sys.argv[-1])/'test.mp4').write_bytes(b'fixture')")
        self.run_stub("raise SystemExit(1)")
        self.job.write_text(json.dumps(self.data | dict(prompt="changed")))
        with self.assertRaises(ValueError):
            self.run_stub("pass")

    def test_empty_output(self):
        with self.assertRaises(RuntimeError):
            self.run_stub("pass")
        self.assertFalse((self.root / "clip/done.json").exists())

    def test_timeout(self):
        with self.assertRaisesRegex(RuntimeError, 'timeout'):
            self.run_stub("import time; time.sleep(10)", .1)
        self.assertTrue((self.root / "STOP.flag").exists())

    def test_preexisting_stop(self):
        self.root.mkdir()
        (self.root / "STOP.flag").touch()
        with self.assertRaises(ValueError):
            self.run_stub("pass")

    def test_failed_worker(self):
        with self.assertRaises(RuntimeError):
            self.run_stub("import sys; sys.exit(2)")
        self.assertFalse((self.root / "clip/done.json").exists())
