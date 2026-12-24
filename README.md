# LowVRAM AI Video Studio

Run a queue of local WanGP video jobs, log GPU and memory use, and inspect short clips. This experimental Python wrapper grew out of work on a laptop with a 4 GB NVIDIA GPU and 16 GB of RAM. It uses an existing Wan2GP installation. It ships no models, weights or proprietary media.

**Status** · CPU control tests pass with simulated sensors and a stand-in renderer. This portable edition still needs verification on Windows with a real GPU. The [historical measurements](docs/benchmarks.md) come from the original local scripts.

## Try it without a GPU

Use Python 3.10+ (3.11 recommended). From the repository root in Windows PowerShell:

```powershell
py -3.11 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
& $py -m studio.runner --dry-run examples/fastwan.json
& $py -m unittest discover -v
```

Expected plan: profile 5, low-RAM hooks off, no tile override. Dry run reads settings only. It cannot validate model availability or every WanGP option.

## Render a clip

1. Start with a working installation of Wan2GP on a Windows machine with one NVIDIA GPU. Verify that `nvidia-smi` works. Use the same Python interpreter that runs WanGP. Make sure it has psutil installed.
2. Export a known working single-job JSON from your installation. Use absolute paths for any inputs. Keep it outside the repository. The example JSON files illustrate structure only. The lantern example needs an image path.
3. Set the paths below to match your setup. Only use trusted scripts, model files and settings. The first run may trigger WanGP downloads.

```powershell
$wan = "D:\Apps\Wan2GP"
$py = Join-Path $wan ".venv\Scripts\python.exe"
$job = "D:\Jobs\scene01.json"
& $py -m studio.runner --home $wan --out "D:\Renders\trial01" --minutes 45 $job
```

Append additional JSON paths with unique file stems for sequential jobs. The runner selects profile 5 for ti2v_2_2 models and 4 otherwise, with SDPA attention. Run only one queue per GPU. A lock covers one output root. The runner cannot detect another queue using a different root.

### Controls and recovery

- Before each render the runner requires GPU temperature below 75 °C, system RAM below 40% and AC power when a battery is detected. These conservative project defaults can reject busy machines. A missing battery sensor is treated as AC.
- The runner requests idle sleep prevention on Windows. It samples approximately once per second plus query time. Two consecutive samples at 90 °C GPU or 95% RAM, five seconds of observed battery use, timeout or a manual `STOP.flag` in the output root stop the child process and attempt to stop its descendants. Sensor errors abort the job. Monitoring is best effort and cannot replace hardware protection.
- Review `console.log`, `metrics.json` and `samples.csv` under each job folder. A clean exit plus at least one nonempty media file creates `done.json`. Completion checks do not decode the output. Inspect the clip yourself.
- An unchanged job and matching runner settings reuse completed outputs. Changed models, code or external inputs require a new output root. Failed or incomplete directories are left intact. Resolve the cause before clearing a stop flag. After a crash confirm the old worker has ended before clearing a stale lock.
- Keep job files and output folders private. Logs can contain prompts and local paths. Never commit credentials, model caches or generated clips.

### Experimental memory release

Only for a **single** FastWan job using `ti2v_2_2_fastwan`, one plain prompt, no variations, no repeat, batch size 1 and 704×1280 or 1280×704. First check the plan:

```powershell
& $py -m studio.runner --dry-run --low-ram --tile 128 examples/fastwan.json
```

To try the hooks, add `--low-ram --tile 128` to a render command with a fresh output root. The default tile in this mode is 384. It only overrides a positive tile size already requested by the decoder. Larger tiles may increase memory pressure.

The worker wraps the text encoder and VAE decode methods in its own Python process. It can release CPU tensor storage after encoding and before decoding. This is irreversible for that worker. It relies on private mmgp and WanGP internals and can fail or crash if the model reuses those tensors. Do not use it for multi-pass jobs, prompt expansion or a persistent server. Remove both flags to return to ordinary WanGP execution.

### Optional clip analysis

Use a separate environment for OpenCV to avoid dependency conflicts with WanGP.

```powershell
py -3.11 -m venv .qa
$qa = ".\.qa\Scripts\python.exe"
& $qa -m pip install -r requirements-qa.txt
& $qa -m studio.evaluate "D:\Renders\clip.mp4" "D:\Renders\sheet.jpg"
```

Add `--reference source.png` to compare with a separate still. The evaluator loads the clip into RAM, so use short clips. It writes six preview frames and prints brightness variation, estimated camera motion, residual flow and structural similarity for matched bright regions. Missing matches return null. These diagnostics cannot judge artistic quality.

## Project layout

| File | Purpose |
| --- | --- |
| studio/runner.py | Plans jobs, handles checkpoints and starts isolated workers |
| studio/monitor.py | Samples the GPU, tracks RAM and power, stops owned jobs |
| studio/low_ram.py | Experimental in-process memory hooks |
| studio/evaluate.py | Optional visual diagnostics |
| docs/measurements.csv | Nine anonymized historical runs |

This edition combines monitoring with the runner, removes machine-specific paths and disables experimental hooks by default. It does not adopt external processes or read PID files to terminate jobs. It is an independent project. WanGP, models and other dependencies have their own licenses.
