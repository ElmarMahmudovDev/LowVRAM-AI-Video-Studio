"""Launch trusted WanGP settings in a fresh process per job."""
import argparse
import csv
import ctypes
import json
import hashlib
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from . import monitor


def plan(path, low_ram=False, tile=None):
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if isinstance(data, list) and len(data) == 1:
        data = data[0]
    if not isinstance(data, dict) or not isinstance(data.get("model_type"), str) or not data["model_type"]:
        raise ValueError("Expected one job with model_type.")
    prompt = data.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Expected a nonempty string prompt.")
    fast = data["model_type"].startswith("ti2v_2_2")
    if tile is not None and (not low_ram or tile not in (128, 384)):
        raise ValueError("Use --low-ram with tile 128 or 384.")
    if low_ram:
        if data["model_type"] != "ti2v_2_2_fastwan" or len(prompt.strip().splitlines()) != 1:
            raise ValueError("Low RAM requires FastWan and one prompt line.")
        if any(str(data.get(k, 1)) != "1" for k in ("repeat_generation", "batch_size")):
            raise ValueError("Low RAM requires a single generation.")
        if data.get("resolution") not in ("704x1280", "1280x704"):
            raise ValueError("Unsupported low-RAM resolution.")
    return dict(profile=5 if fast else 4, low_ram=low_ram,
                tile=(tile or 384) if low_ram else None)


def render(home, path, root, config, seconds, probe=monitor.sample):
    target = root / path.stem
    if (target / "done.json").exists():
        saved = json.loads((target / "done.json").read_text(encoding="utf8"))
        if (saved.get("config") == config and saved.get("job") == hashlib.sha256(path.read_bytes()).hexdigest()
                and saved.get("outputs") and all((target / f).is_file() and
                (target / f).stat().st_size for f in saved["outputs"])):
            print("Already completed:", path.name)
            return
    if target.exists():
        raise ValueError(f"Use a fresh output root or move the existing folder: {target}")
    if (root / "STOP.flag").exists():
        raise ValueError("STOP.flag exists")
    reason = monitor.preflight(probe())
    if reason:
        raise ValueError(reason)
    target.mkdir(parents=True)
    launcher = Path(__file__).with_name("low_ram.py") if config["low_ram"] else home / "wgp.py"
    cmd = [sys.executable, str(launcher), "--profile", str(config["profile"]),
           "--attention", "sdpa", "--process", str(path), "--output-dir", str(target)]
    env = dict(os.environ, STUDIO_TILE=str(config["tile"] or ""))
    guard = monitor.Guard()
    start = time.monotonic()
    peak = {}
    status = "interrupted"
    try:
        if os.name == "nt" and not ctypes.windll.kernel32.SetThreadExecutionState(0x80000001):
            raise RuntimeError("Could not inhibit idle sleep.")
        with (target / "console.log").open("wb") as log, (target / "samples.csv").open(
                "w", newline="", encoding="utf8") as stream:
            child = subprocess.Popen(cmd, cwd=home, stdout=log, stderr=subprocess.STDOUT, env=env)
            try:
                writer = None
                while child.poll() is None:
                    data = probe()
                    now = time.monotonic()
                    elapsed = now - start
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=["seconds", *data])
                        writer.writeheader()
                    writer.writerow(dict(seconds=round(elapsed, 2), **data))
                    stream.flush()
                    for key in ("ram_pct", "gpu_c", "gpu_pct", "vram_mib"):
                        peak[key] = max(peak.get(key, 0), data[key])
                    reason = guard.check(data, now)
                    if (root / "STOP.flag").exists():
                        reason = "manual stop"
                    if elapsed >= seconds:
                        reason = "timeout"
                    if reason:
                        (root / "STOP.flag").write_text(reason, encoding="utf8")
                        raise RuntimeError(reason)
                    try:
                        child.wait(timeout=min(1, seconds - elapsed))
                    except subprocess.TimeoutExpired:
                        pass
            finally:
                monitor.stop(child)
        outputs = [f.name for f in target.iterdir() if f.is_file() and f.stat().st_size
                   and f.suffix.lower() in (".mp4", ".png", ".jpg", ".webp", ".webm")]
        if child.returncode or not outputs:
            raise RuntimeError(f"Exit {child.returncode}, {len(outputs)} outputs. Check console.log.")
        record = dict(config=config, job=hashlib.sha256(path.read_bytes()).hexdigest(), outputs=outputs)
        (target / "done.json").write_text(json.dumps(record), encoding="utf8")
        status = "completed"
    except Exception as exc:
        status = str(exc)
        raise
    finally:
        if os.name == "nt":
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
        report = dict(status=status, peak=peak, seconds=round(time.monotonic()-start, 2))
        (target / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf8")
        print(path.name, report)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("jobs", nargs="+", type=Path)
    p.add_argument("--home", type=Path, help="Wan2GP directory containing wgp.py")
    p.add_argument("--out", type=Path, default=Path("runs"))
    p.add_argument("--minutes", type=float, default=45)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--low-ram", action="store_true", help="Experimental destructive in-process release")
    p.add_argument("--tile", type=int, choices=[128, 384])
    args = p.parse_args()
    try:
        if not math.isfinite(args.minutes) or args.minutes <= 0:
            raise ValueError("Expected positive minutes.")
        if len({j.stem.casefold() for j in args.jobs}) != len(args.jobs):
            raise ValueError("Use distinct job names.")
        queue = []
        for job in args.jobs:
            if job.suffix.lower() != ".json" or job.stem in (".", ".."):
                raise ValueError("Expected a .json job.")
            config = plan(job, args.low_ram, args.tile)
            queue.append((job.resolve(), config))
            print(job.name, config)
        if args.dry_run:
            return
        if not args.home or not (args.home / "wgp.py").is_file():
            raise ValueError("Set --home to a trusted Wan2GP directory.")
        root = args.out.resolve()
        root.mkdir(parents=True, exist_ok=True)
        lock = root / "runner.lock"
        with lock.open("x") as f:
            f.write(str(os.getpid()))
        try:
            for job, config in queue:
                render(args.home.resolve(), job, root, config, args.minutes*60)
        finally:
            lock.unlink(missing_ok=True)
    except (ValueError, RuntimeError, OSError, subprocess.SubprocessError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
