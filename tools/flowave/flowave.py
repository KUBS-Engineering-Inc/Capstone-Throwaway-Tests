"""FloWave.US's raw-spectrum envelope extraction, ported to Python, and the
calibration it needs.

FloWave.US (https://github.com/ccoolbaugh/FloWave.US) is open-source MATLAB
software for Doppler blood-flow analysis. pulse_extraction_raw() is a port of
the "Raw" branch of its SourceCode/PulseExtraction.m. FloWave's click-to-calibrate
setup is replaced by our own calibration: doppler_waveform's region of interest
(from its config.py) and scale_ocr's velocity fit.

For each column of the Doppler region, PulseExtraction (Raw):
  1. blanks the rows within 2 px of the zero-velocity baseline;
  2. keeps "gray" pixels, |R-G| <= GrayThresh and |G-B| <= GrayThresh, with
     intensity (R+G+B)/3 as their value, and of those the ones >= 10;
  3. converts each kept pixel's row to a velocity, (BaseY1 - row) * VelCon;
  4. reports, per column:
       max   highest velocity of a kept pixel (the peak envelope)
       min   lowest velocity of a kept pixel
       mean  plain mean velocity of the kept pixels
       wtmean  an intensity-weighted mean. Note FloWave weights each pixel's
             position in the list of kept pixels (1, 2, 3, ...), not its row,
             then takes the kept pixel at that position. Where a column's kept
             pixels have gaps this differs from a true weighted-mean row.
       envelope  max + min, which FloWave passes on as its "max" velocity.
FloWave marks an empty column 0 for mean/wtmean and 200/-200 for max/min (so
envelope = 0); here empty columns are left blank and `detected` is False.

Velocity uses scale_ocr's fit, v = cm_s_per_px * y + cm_s_at_y0, which is
FloWave's (BaseY1 - y) * VelCon with BaseY1 = zero_y and VelCon = -cm_s_per_px.

FloWave.US is Copyright (c) 2015 Crystal Coolbaugh, MIT License.
"""
import contextlib
import csv
import importlib.util
import math
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]  # tools/flowave/flowave.py -> repo root
RUNS = REPO / "harness" / "output" / "runs"

GRAY_THRESH = 30   # UsSetup.m's starting value; FloWave lets the user tune it
MIN_INTENSITY = 10  # PulseExtraction.m: RawData(:,i) >= 10
BASE_MASK = 2       # PulseExtraction.m: rows BaseY1-2 .. BaseY1+2 are blanked

sys.path.insert(0, str(REPO / "harness" / "src"))
from layout import assemble_stage, is_frame_layout, stage_dir  # noqa: E402


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_cfg = _load(REPO / "modules" / "doppler_waveform" / "src" / "config.py", "doppler_waveform_config")


# --- the FloWave port ---------------------------------------------------------

def waveform_roi(img):
    """doppler_waveform's region (x0, y0, x1, y1), scaled to the image like its scaled_roi()."""
    h, w = img.shape[:2]
    x0, y0, x1, y1 = _cfg.ROIS["waveform"]
    sx, sy = w / _cfg.REF_W, h / _cfg.REF_H
    return int(x0 * sx), int(y0 * sy), int(x1 * sx), int(y1 * sy)


def pulse_extraction_raw(img, roi, cm_s_per_px, cm_s_at_y0, zero_y, gray_thresh=GRAY_THRESH):
    """PulseExtraction.m's Raw branch on one BGR frame. Returns a list of dicts,
    one per column of `roi`, in full-frame pixel coordinates."""
    x0, y0, x1, y1 = roi
    rgb = img[y0:y1, x0:x1, ::-1].astype(np.float64).copy()

    base = int(math.floor(zero_y - y0 + 0.5))  # BaseY1 in ROI rows
    lo, hi = max(base - BASE_MASK, 0), min(base + BASE_MASK + 1, rgb.shape[0])
    if lo < hi:
        rgb[lo:hi] = 0

    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    gray = (np.abs(r - g) <= gray_thresh) & (np.abs(g - b) <= gray_thresh)
    raw = np.where(gray, (r + g + b) / 3, 0.0)

    rows = np.arange(y0, y1)
    velocity = cm_s_per_px * rows + cm_s_at_y0  # per ROI row
    out = []
    for j in range(raw.shape[1]):
        col = raw[:, j]
        idx = np.nonzero(col >= MIN_INTENSITY)[0]  # ascending, like MATLAB find()
        rec = {"x": x0 + j, "n_pixels": len(idx)}
        if len(idx) == 0:
            rec.update(detected=False, max_cm_s=None, min_cm_s=None, mean_cm_s=None,
                       wtmean_cm_s=None, envelope_cm_s=None, peak_y=None, wtmean_y=None)
            out.append(rec)
            continue
        weights = col[idx]
        k = np.arange(1, len(idx) + 1)
        wt_k = int(math.floor((k * weights).sum() / weights.sum() + 0.5))  # MATLAB round()
        v = velocity[idx]
        vmax, vmin = v.max(), v.min()
        rec.update(
            detected=True,
            max_cm_s=vmax,
            min_cm_s=vmin,
            mean_cm_s=v.mean(),
            wtmean_cm_s=velocity[idx[wt_k - 1]],
            envelope_cm_s=vmax + vmin,
            peak_y=int(rows[idx[np.argmax(v)]]),
            wtmean_y=int(rows[idx[wt_k - 1]]),
        )
        out.append(rec)
    return out


def peak_med5(cols):
    """Highest value of FloWave's max trace after a 5-column median filter, so a
    single bright speck can't set the frame's peak. Not part of FloWave."""
    vals = [c["max_cm_s"] for c in cols]
    smoothed = []
    for i in range(len(vals)):
        win = [v for v in vals[max(i - 2, 0):i + 3] if v is not None]
        if len(win) == 5:
            smoothed.append(float(np.median(win)))
    return max(smoothed, default=None)


# --- what to read: a harness run, or screenshots -------------------------------

def is_run(path):
    return path.is_dir() and (is_frame_layout(path) or stage_dir(path, "extract_frames") is not None)


def resolve_input(arg):
    """`arg` -> ("run", run folder) or ("images", image file or folder)."""
    p = Path(arg)
    if is_run(p):
        return "run", p.resolve()
    if is_run(RUNS / arg):
        return "run", (RUNS / arg).resolve()
    if p.is_file() or p.is_dir():
        return "images", p.resolve()
    raise SystemExit(f"Not an image, a folder or a run: {arg} (runs are looked for in {RUNS})")


def stage(run_dir, name, scratch):
    """Node `name`'s results in a harness run of either layout."""
    if is_frame_layout(run_dir):
        d = assemble_stage(run_dir, name, Path(scratch) / name)
    else:
        d = stage_dir(run_dir, name)
    if d is None:
        raise SystemExit(f"Run {run_dir.name} has no {name} results")
    return d


def run_stage(name, path, scratch):
    """Run modules/<name> on an image or folder of screenshots, quietly; returns its output folder."""
    from dag import load_stage  # harness/src is on sys.path
    out = Path(scratch) / name
    print(f"Running {name} on {path.name}...")
    with open(Path(scratch) / f"{name}.log", "w") as log, \
            contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        load_stage(name).run(path, out, save_previews=False)
    return out


def frames_folder(kind, src, scratch):
    """Where the images named in the CSVs live."""
    if kind == "run":
        return stage(src, "extract_frames", scratch)
    return src.parent if src.is_file() else src


def velocity_scales(kind, src, scratch):
    """{image: scale_ocr velocity_scale row}, read from a run or computed for screenshots."""
    folder = stage(src, "scale_ocr", scratch) if kind == "run" else run_stage("scale_ocr", src, scratch)
    return {r["image"]: r for r in read_rows(folder / "velocity_scale.csv")}


def calibration(scale_row):
    """(cm_s_per_px, cm_s_at_y0, zero_y) from a velocity_scale row."""
    return float(scale_row["cm_s_per_px"]), float(scale_row["cm_s_at_y0"]), float(scale_row["zero_y"])


# --- small helpers --------------------------------------------------------------

def read_rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def fnum(s):
    return float(s) if s not in ("", None) else None


def fmt(v, nd=3):
    return "" if v is None else (round(v, nd) if isinstance(v, float) else v)


def mean_or_none(vals):
    vals = [v for v in vals if v is not None]
    return sum(vals) / len(vals) if vals else None


def draw_trace(vis, points, color):
    """Draw a polyline through `points`, breaking it at None."""
    seg = []
    for p in points + [None]:
        if p is None:
            if len(seg) > 1:
                cv2.polylines(vis, [np.array(seg, np.int32)], False, color, 1)
            seg = []
        else:
            seg.append(p)


def overlay(img, roi, cols, zero_y, extra=None, label="FloWave peak (red), wtmean (yellow)"):
    """The Doppler region at 2x with FloWave's peak (red) and weighted mean
    (yellow); `extra` is an optional [(points, BGR colour)] drawn on top."""
    x0, y0, x1, y1 = roi
    vis = img.copy()
    cv2.rectangle(vis, (x0, y0), (x1, y1), (255, 255, 0), 1)
    if y0 <= zero_y <= y1:
        cv2.line(vis, (x0, int(round(zero_y))), (x1, int(round(zero_y))), (255, 0, 255), 1)
    draw_trace(vis, [(c["x"], c["peak_y"]) if c["detected"] else None for c in cols], (0, 0, 255))
    draw_trace(vis, [(c["x"], c["wtmean_y"]) if c["detected"] else None for c in cols], (0, 255, 255))
    for points, color in extra or []:
        draw_trace(vis, points, color)
    cv2.putText(vis, label, (x0, max(y0 - 6, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    crop = vis[max(y0 - 30, 0):min(y1 + 30, vis.shape[0]), max(x0 - 10, 0):min(x1 + 10, vis.shape[1])]
    return cv2.resize(crop, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
