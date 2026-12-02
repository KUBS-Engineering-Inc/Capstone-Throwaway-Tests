# FloWave.US cross-check

Checks `doppler_waveform`'s envelope against the method used by [FloWave.US](https://github.com/ccoolbaugh/FloWave.US), open-source MATLAB software for Doppler blood-flow analysis. It runs the Python port of FloWave in [`tools/flowave`](../flowave/README.md), which works on still screenshots and is calibrated from `doppler_waveform`'s ROI and `scale_ocr`'s velocity fit, and compares FloWave's traces with `doppler_waveform`'s envelope in cm/s. To get FloWave's output on its own, use `tools/flowave`.

## How to Run

From the repository root, with the virtual environment activated.

**One screenshot** (or a folder of them):

```bash
python tools/flowave_crosscheck/main.py path/to/frame_003000.jpg
```

It runs `doppler_waveform` and `scale_ocr` on the image itself, then the FloWave port, and writes to `data/flowave_crosscheck/output/frame_003000/`. The image must be a full Terason screenshot (1024 × 768 layout) with a spectral Doppler display. A folder is searched recursively, and each image in it is checked.

**A harness run** of the vessels pipeline:

```bash
python tools/flowave_crosscheck/main.py full_flat
```

The argument is a run id in `harness/output/runs/` or the path to a run folder, in either layout. It reads the run's `doppler_waveform` and `scale_ocr` results instead of running them again, and writes to `data/flowave_crosscheck/output/<run id>/`.

Options:

- `--out DIR`: the output folder.
- `--gray-thresh N`: FloWave's gray-pixel tolerance, the largest |R−G| and |G−B| a pixel can have. The default is 30, FloWave's starting value.
- `--previews N`: write overlays for the first N frames. The default is 5.

Only frames that have both an envelope and a velocity fit are checked. When a screenshot is missing either one, it says which.

## Output

| File | Contents |
|---|---|
| `flowave_columns.csv` | One row per column of the Doppler region: `image`, `x`, `detected`, `n_pixels`, `peak_y`, `wtmean_y`, FloWave's `max_cm_s`, `min_cm_s`, `mean_cm_s`, `wtmean_cm_s` and `envelope_cm_s`, and our `ours_y` and `ours_cm_s`. |
| `flowave_summary.csv` | One row per frame: time-averaged velocity from each trace, the mean absolute difference between ours and each FloWave trace, and the frame's peak velocity. The averages and differences use only columns where both methods found the waveform. |
| `{frame}_flowave.png` | The Doppler region at 2× size: our envelope (green), FloWave's peak trace (red) and its weighted mean (yellow). |

The run also prints the averages over all frames.

## FloWave's method

See [`tools/flowave`](../flowave/README.md#flowaves-method) for how FloWave extracts its traces and where the port differs. `flowave_peak_med5_cm_s` is the frame's peak after a 5-column median filter, our addition, because FloWave's max trace jumps on single bright specks.

FloWave.US is Copyright (c) 2015 Crystal Coolbaugh and released under the MIT License.
