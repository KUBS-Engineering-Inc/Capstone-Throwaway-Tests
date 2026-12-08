# FloWave.US

Runs the Doppler envelope extraction from [FloWave.US](https://github.com/ccoolbaugh/FloWave.US), open-source MATLAB software for Doppler blood-flow analysis, on Terason screenshots, and writes FloWave's traces in cm/s. `flowave.py` is a Python port of the "Raw" branch of FloWave's `SourceCode/PulseExtraction.m`. It works on still screenshots, so it needs no MATLAB and no video.

FloWave is normally calibrated by clicking on the video. Here the calibration comes from our own code instead: the Doppler region is the rectangle in `doppler_waveform`'s `config.py`, and the zero-velocity baseline and cm/s per pixel come from `scale_ocr`'s fit of the velocity labels. `doppler_waveform` itself is not run. To compare FloWave's traces with `doppler_waveform`'s envelope, use [`tools/flowave_crosscheck`](../flowave_crosscheck/README.md).

## How to Run

From the repository root, with the virtual environment activated.

**One screenshot** (or a folder of them):

```bash
python tools/flowave/main.py path/to/frame_003030.jpg
```

It runs `scale_ocr` on the image for the calibration, then the FloWave port, and writes to `data/flowave/output/frame_003030/`. The image must be a full Terason screenshot (1024 × 768 layout) with a spectral Doppler display. A folder is searched recursively, and each image in it is processed.

**A harness run** of the vessels pipeline:

```bash
python tools/flowave/main.py full_flat
```

The argument is a run id in `harness/output/runs/` or the path to a run folder, in either layout. It reads the run's `scale_ocr` results instead of running it again, and writes to `data/flowave/output/<run id>/`.

Options:

- `--out DIR`: the output folder.
- `--gray-thresh N`: FloWave's gray-pixel tolerance, the largest |R−G| and |G−B| a pixel can have. The default is 30, FloWave's starting value.
- `--previews N`: write overlays for the first N frames. The default is 5.

Only frames whose velocity axis `scale_ocr` could fit are processed.

## Output

| File | Contents |
|---|---|
| `flowave_columns.csv` | One row per column of the Doppler region: `image`, `x`, `detected`, `n_pixels` (kept pixels), `peak_y` and `wtmean_y` (pixel rows of the max and weighted-mean traces), and FloWave's `max_cm_s`, `min_cm_s`, `mean_cm_s`, `wtmean_cm_s` and `envelope_cm_s`. |
| `flowave_summary.csv` | One row per frame: `columns`, `detected_columns`, the calibration used (`zero_y`, `cm_s_per_px`), the time-averaged `mean`, `wtmean` and `max` velocities over the detected columns, the frame's `peak_cm_s`, and `peak_med5_cm_s` (see below). |
| `{frame}_flowave.png` | The Doppler region at 2× size with FloWave's max trace (red) and weighted mean (yellow). |

Coordinates are full-frame pixels. The run also prints the averages over all frames.

## FloWave's method

For each column, FloWave:

1. **Blanks the baseline:** sets the rows within 2 px of the zero-velocity line to black.
2. **Keeps gray pixels:** a pixel counts if its R, G and B are within `--gray-thresh` of each other and its brightness, (R+G+B)/3, is at least 10.
3. **Calculates velocities from the kept pixels:**
   - `max` is the highest velocity (the peak envelope);
   - `min` is the lowest velocity;
   - `mean` is the plain mean;
   - `wtmean` is a brightness-weighted mean;
   - `envelope` is `max + min`, which FloWave passes on as its maximum velocity.

Where the port differs or FloWave has quirks:

- **`wtmean` weights list position, not row.** FloWave weights each kept pixel's position in the list of kept pixels (1, 2, 3, …), not its row, then takes the pixel at that position. Where a column's kept pixels have gaps, this differs from a true brightness-weighted mean row.
- **Empty columns are blank here.** FloWave writes 0 for `mean` and `wtmean`, and 200/−200 for `max`/`min`, so `envelope` comes out as 0.
- **The peak trace jumps on specks.** There's no noise filter, so a single bright speck sets the column's `max`. The summary therefore also gives the frame's peak after a 5-column median filter, `peak_med5_cm_s`. That column is our addition, not FloWave's.
- **Inverted displays.** `max` is the highest *signed* velocity. When the spectrum is shown inverted (negative velocities above the baseline, positive `cm_s_per_px`), the flow is negative, so `max` follows the edge nearest the baseline and the true peak is `min`. The port keeps FloWave's definitions; check `cm_s_per_px` in the summary before reading `max` as the peak.

FloWave.US is Copyright (c) 2015 Crystal Coolbaugh and released under the MIT License.
