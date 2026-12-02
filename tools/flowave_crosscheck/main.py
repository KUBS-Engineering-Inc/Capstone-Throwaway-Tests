"""Cross-check doppler_waveform's envelope against FloWave.US's raw-spectrum method.

FloWave.US (https://github.com/ccoolbaugh/FloWave.US) is open-source MATLAB
software for Doppler blood-flow analysis. This is a Python port of the "Raw"
branch of its SourceCode/PulseExtraction.m, run on the frames of a harness run.
FloWave's click-to-calibrate setup is replaced by our own calibration: the
doppler_waveform region of interest and scale_ocr's velocity fit.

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
The max trace jumps on single bright specks, so the summary also gives the
frame's peak after a 5-column median filter (our addition, not FloWave's).
FloWave marks an empty column 0 for mean/wtmean and 200/-200 for max/min (so
envelope = 0); here empty columns are left blank and `detected` is False.

Velocity uses scale_ocr's fit, v = cm_s_per_px * y + cm_s_at_y0, which is
FloWave's (BaseY1 - y) * VelCon with BaseY1 = zero_y and VelCon = -cm_s_per_px.

FloWave.US is Copyright (c) 2015 Crystal Coolbaugh, MIT License.

Usage, from the repository root:
    python tools/flowave_crosscheck/main.py <screenshot, folder or run> [--out DIR]
        [--gray-thresh 30] [--previews N]
Given a screenshot or a folder of screenshots, it first runs doppler_waveform
and scale_ocr on them itself; given a harness run, it reads their results.
"""
import argparse
import contextlib
import csv
import importlib.util
import math
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]  # tools/flowave_crosscheck/main.py -> repo root
RUNS = REPO / "harness" / "output" / "runs"
DEFAULT_OUT = REPO / "data" / "flowave_crosscheck" / "output"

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


# --- what to check: a harness run, or images ----------------------------------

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


def load_run(run_dir, scratch):
    """(frames folder, velocity_scale rows, envelope rows) from a harness run."""
    frames_dir = stage(run_dir, "extract_frames", scratch)
    scales = read_rows(stage(run_dir, "scale_ocr", scratch) / "velocity_scale.csv")
    envelope = read_rows(stage(run_dir, "doppler_waveform", scratch) / "envelope.csv")
    return frames_dir, scales, envelope


def load_images(path, scratch):
    """Run doppler_waveform and scale_ocr on an image or a folder of images (as
    full screenshots) and return the same as load_run()."""
    from dag import load_stage  # harness/src is on sys.path
    results = {}
    for name in ("doppler_waveform", "scale_ocr"):
        out = Path(scratch) / name
        print(f"Running {name} on {path.name}...")
        with open(Path(scratch) / f"{name}.log", "w") as log, \
                contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            load_stage(name).run(path, out, save_previews=False)
        results[name] = out
    frames_dir = path.parent if path.is_file() else path
    scales = read_rows(results["scale_ocr"] / "velocity_scale.csv")
    envelope = read_rows(results["doppler_waveform"] / "envelope.csv")
    return frames_dir, scales, envelope


def stage(run_dir, name, scratch):
    if is_frame_layout(run_dir):
        d = assemble_stage(run_dir, name, Path(scratch) / name)
    else:
        d = stage_dir(run_dir, name)
    if d is None:
        raise SystemExit(f"Run {run_dir.name} has no {name} results")
    return d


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


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("input", help="a screenshot, a folder of screenshots, or a harness run "
                                  "(run id in harness/output/runs/ or a run folder)")
    ap.add_argument("--out", type=Path,
                    help=f"output folder (default {DEFAULT_OUT.relative_to(REPO)}/<run id or image name>)")
    ap.add_argument("--gray-thresh", type=float, default=GRAY_THRESH,
                    help=f"FloWave's GrayThresh: max |R-G| and |G-B| for a gray pixel (default {GRAY_THRESH})")
    ap.add_argument("--previews", type=int, default=5, metavar="N",
                    help="write an overlay for the first N frames (default 5, 0 for none)")
    args = ap.parse_args(argv)

    kind, src = resolve_input(args.input)
    out = args.out or DEFAULT_OUT / (src.name if kind == "run" else src.stem)
    out.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="flowave-") as scratch:
        frames_dir, scale_rows, envelope_rows = (load_run if kind == "run" else load_images)(src, scratch)
        scales = {r["image"]: r for r in scale_rows}
        ours = defaultdict(dict)
        for r in envelope_rows:
            ours[r["image"]][int(r["x"])] = fnum(r["y"])

        images = sorted(set(scales) & set(ours))
        skipped = sorted(set(ours) - set(scales))
        if not images:
            raise SystemExit("No frame has both a doppler_waveform envelope and a scale_ocr velocity fit"
                             + ("" if kind == "run" else
                                f" (no waveform found: {sorted(set(scales) - set(ours))}; "
                                f"no velocity fit: {skipped})"))
        print(f"{len(images)} frame(s) with an envelope and a velocity fit"
              + (f"; {len(skipped)} without a velocity fit skipped" if skipped else ""))

        col_fields = ["image", "x", "detected", "n_pixels", "peak_y", "wtmean_y", "max_cm_s", "min_cm_s", "mean_cm_s",
                      "wtmean_cm_s", "envelope_cm_s", "ours_y", "ours_cm_s"]
        sum_fields = ["image", "columns", "both_detected",
                      "ours_tavg_cm_s", "flowave_mean_tavg_cm_s", "flowave_wtmean_tavg_cm_s", "flowave_max_tavg_cm_s",
                      "mae_vs_mean_cm_s", "mae_vs_wtmean_cm_s", "mae_vs_max_cm_s",
                      "ours_peak_cm_s", "flowave_peak_cm_s", "flowave_peak_med5_cm_s"]
        summaries = []
        with open(out / "flowave_columns.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=col_fields)
            writer.writeheader()
            for n, image in enumerate(images, 1):
                img = cv2.imread(str(frames_dir / image))
                if img is None:
                    print(f"  could not read {image}, skipped")
                    continue
                s = scales[image]
                a, b0, zero_y = float(s["cm_s_per_px"]), float(s["cm_s_at_y0"]), float(s["zero_y"])
                roi = waveform_roi(img)
                cols = pulse_extraction_raw(img, roi, a, b0, zero_y, args.gray_thresh)

                both = []
                for c in cols:
                    oy = ours[image].get(c["x"])
                    c["ours_y"] = oy
                    c["ours_cm_s"] = a * oy + b0 if oy is not None else None
                    writer.writerow({"image": image, **{k: fmt(c.get(k)) for k in col_fields[1:]}})
                    if c["detected"] and c["ours_cm_s"] is not None:
                        both.append(c)

                def mae(key):
                    return mean_or_none([abs(c["ours_cm_s"] - c[key]) for c in both])

                summaries.append({
                    "image": image, "columns": len(cols), "both_detected": len(both),
                    "ours_tavg_cm_s": mean_or_none([c["ours_cm_s"] for c in both]),
                    "flowave_mean_tavg_cm_s": mean_or_none([c["mean_cm_s"] for c in both]),
                    "flowave_wtmean_tavg_cm_s": mean_or_none([c["wtmean_cm_s"] for c in both]),
                    "flowave_max_tavg_cm_s": mean_or_none([c["max_cm_s"] for c in both]),
                    "mae_vs_mean_cm_s": mae("mean_cm_s"),
                    "mae_vs_wtmean_cm_s": mae("wtmean_cm_s"),
                    "mae_vs_max_cm_s": mae("max_cm_s"),
                    "ours_peak_cm_s": max((c["ours_cm_s"] for c in both), default=None),
                    "flowave_peak_cm_s": max((c["max_cm_s"] for c in both), default=None),
                    "flowave_peak_med5_cm_s": peak_med5(cols),
                })
                if n <= args.previews:
                    write_preview(out / (Path(image).stem + "_flowave.png"), img, roi, cols, zero_y)

        with open(out / "flowave_summary.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=sum_fields)
            writer.writeheader()
            writer.writerows({k: fmt(v) for k, v in s.items()} for s in summaries)

    print_overall(summaries)
    print(f"Wrote {out / 'flowave_columns.csv'} and {out / 'flowave_summary.csv'}")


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


def write_preview(path, img, roi, cols, zero_y):
    """The frame with our envelope (green), FloWave's peak (red) and its weighted mean (yellow)."""
    x0, y0, x1, y1 = roi
    vis = img.copy()
    cv2.rectangle(vis, (x0, y0), (x1, y1), (255, 255, 0), 1)
    if y0 <= zero_y <= y1:
        cv2.line(vis, (x0, int(round(zero_y))), (x1, int(round(zero_y))), (255, 0, 255), 1)

    def draw(points, color):
        seg = []
        for p in points + [None]:
            if p is None:
                if len(seg) > 1:
                    cv2.polylines(vis, [np.array(seg, np.int32)], False, color, 1)
                seg = []
            else:
                seg.append(p)

    draw([(c["x"], c["peak_y"]) if c["detected"] else None for c in cols], (0, 0, 255))
    draw([(c["x"], c["wtmean_y"]) if c["detected"] else None for c in cols], (0, 255, 255))
    draw([(c["x"], int(round(c["ours_y"]))) if c["ours_y"] is not None else None for c in cols], (0, 255, 0))
    cv2.putText(vis, "ours (green)  FloWave peak (red), wtmean (yellow)", (x0, max(y0 - 6, 12)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    crop = vis[max(y0 - 30, 0):min(y1 + 30, vis.shape[0]), max(x0 - 10, 0):min(x1 + 10, vis.shape[1])]
    cv2.imwrite(str(path), cv2.resize(crop, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))


def print_overall(summaries):
    def avg(key):
        return mean_or_none([s[key] for s in summaries])

    print("\nAverage over frames (cm/s):")
    print(f"  time-averaged velocity  ours {fmt(avg('ours_tavg_cm_s'), 2)}   "
          f"FloWave mean {fmt(avg('flowave_mean_tavg_cm_s'), 2)}   "
          f"wtmean {fmt(avg('flowave_wtmean_tavg_cm_s'), 2)}   max {fmt(avg('flowave_max_tavg_cm_s'), 2)}")
    print(f"  mean abs difference, ours vs FloWave  mean {fmt(avg('mae_vs_mean_cm_s'), 2)}   "
          f"wtmean {fmt(avg('mae_vs_wtmean_cm_s'), 2)}   max {fmt(avg('mae_vs_max_cm_s'), 2)}")
    print(f"  peak velocity in frame  ours {fmt(avg('ours_peak_cm_s'), 2)}   FloWave {fmt(avg('flowave_peak_cm_s'), 2)}"
          f"   FloWave after 5-column median {fmt(avg('flowave_peak_med5_cm_s'), 2)}")


if __name__ == "__main__":
    main()
