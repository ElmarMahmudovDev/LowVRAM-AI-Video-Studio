# Local benchmark notes

Nine historical measurements from the original Windows workflow on a laptop with an RTX 3050 Laptop GPU (4 GB VRAM) and 16 GB system RAM. All clips use FastWan 5B and 121 frames. [CSV data](measurements.csv) contains numeric measurements with project and clip names removed.

## Two matched comparisons

Each pair used the same job and seed within that orientation. Speedup is baseline active time divided by the corresponding tile-384 time.

| Runs | Resolution | Tile 128 → 384 | Speedup | Peak system RAM | Peak VRAM (MiB) | PSNR / SSIM reported |
| --- | --- | --- | --- | --- | --- | --- |
| 6 → 7 | 1280×704 | 1,155 → 436 s | 2.65× | 85.1 → 85.7% | 2,757 → 2,777 | 43.9 dB / 0.990 |
| 8 → 9 | 704×1280 | 1,151 → 483 s | 2.38× | 80.0 → 83.1% | 2,759 → 2,771 | 42.8 dB / 0.986 |

The original notes report VAE times of 935 → 247 s and 948 → 272 s respectively. Larger tiles increased peak memory use in both comparisons. Each configuration was observed once per pair, with different starting RAM and temperatures. These timings do not establish a general speedup or equivalent image quality. Original media and the exact image comparison procedure are unavailable.

## Reading the data

- Run 1 used a different memory allocator. Run 2 excludes sleep intervals and included time on battery. Its active time is approximate. Runs 3–5 used different inputs. Blank tiles indicate an unrecorded setting. Run 9 started at approximately 36% RAM.
- These records predate the portable runner. Some would fail its stricter preflight. The measurements are not automated tests of this release.
- To compare on another machine, record the WanGP revision, model version, driver, resolution, seed and step count. Use a trusted short job, fresh output roots and the same inputs for both tile sizes. Repeat each run, record failures and compare median durations, peak memory and visible artifacts. Do not publish private prompts or input paths.
