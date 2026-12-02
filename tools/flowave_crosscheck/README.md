# FloWave.US cross-check

Checks `doppler_waveform`'s envelope against the method used by [FloWave.US](https://github.com/ccoolbaugh/FloWave.US), open-source MATLAB software for Doppler blood-flow analysis. `main.py` is a Python port of the "Raw" branch of FloWave's `SourceCode/PulseExtraction.m`. It runs on the frames of a harness run, so it needs no MATLAB.

FloWave is normally calibrated by clicking on the video. Here that calibration comes from the run instead: the Doppler region is `doppler_waveform`'s ROI, and pixel rows are converted to cm/s with `scale_ocr`'s fit.

## How to Run

From the repository root, with the virtual environment activated, after a harness run of the vessels pipeline:

```bash
python tools/flowave_crosscheck/main.py full_flat
```

The argument is a run id in `harness/output/runs/` or the path to a run folder. Runs in either layout work. Options:

- `--out DIR`: the output folder. The default is `data/flowave_crosscheck/output/<run id>/`.
- `--gray-thresh N`: FloWave's gray-pixel tolerance, the largest |R−G| and |G−B| a pixel can have. The default is 30, FloWave's starting value.
- `--previews N`: write overlays for the first N frames. The default is 5.

Only frames that have both an envelope and a velocity fit are checked.

## Output

| File | Contents |
|---|---|
| `flowave_columns.csv` | One row per column of the Doppler region: `image`, `x`, `detected`, `n_pixels`, `peak_y`, `wtmean_y`, FloWave's `max_cm_s`, `min_cm_s`, `mean_cm_s`, `wtmean_cm_s` and `envelope_cm_s`, and our `ours_y` and `ours_cm_s`. |
| `flowave_summary.csv` | One row per frame: time-averaged velocity from each trace, the mean absolute difference between ours and each FloWave trace, and the frame's peak velocity. The averages and differences use only columns where both methods found the waveform. |
| `{frame}_flowave.png` | The Doppler region at 2× size: our envelope (green), FloWave's peak trace (red) and its weighted mean (yellow). |

The run also prints the averages over all frames.

## FloWave's method

For each column, FloWave:

1. **Blanks the baseline:** sets the rows within 2 px of the zero-velocity line to black.
2. **Keeps gray pixels:** a pixel counts if its R, G and B are within `--gray-thresh` of each other and its brightness, (R+G+B)/3, is at least 10.
3. **Calculates velocities from the kept pixels:**
   - `max` is the peak envelope;
   - `min` is the lowest velocity;
   - `mean` is the plain mean;
   - `wtmean` is a brightness-weighted mean;
   - `envelope` is `max + min`, which FloWave passes on as its maximum velocity.

Where the port differs or FloWave has quirks:

- **`wtmean` weights list position, not row.** FloWave weights each kept pixel's position in the list of kept pixels (1, 2, 3, …), not its row, then takes the pixel at that position. Where a column's kept pixels have gaps, this differs from `doppler_waveform`'s true brightness-weighted mean row.
- **Empty columns are blank here.** FloWave writes 0 for `mean` and `wtmean`, and 200/−200 for `max`/`min`, so `envelope` comes out as 0.
- **The peak trace jumps on specks.** There's no noise filter, so a single bright speck sets the column's `max`. The summary therefore also gives the frame's peak after a 5-column median filter, `flowave_peak_med5_cm_s`. That column is our addition, not FloWave's.

FloWave.US is Copyright (c) 2015 Crystal Coolbaugh and released under the MIT License.
