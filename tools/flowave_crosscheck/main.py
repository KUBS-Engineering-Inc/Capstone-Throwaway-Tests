"""Cross-check doppler_waveform's envelope against FloWave.US's raw-spectrum method.

Runs the FloWave port in tools/flowave (see flowave.py there for the method
and its calibration) and compares FloWave's traces, per column and per frame,
with doppler_waveform's envelope in cm/s. The max trace jumps on single bright
specks, so the summary also gives the frame's peak after a 5-column median
filter (our addition, not FloWave's).

Usage, from the repository root:
    python tools/flowave_crosscheck/main.py <screenshot, folder or run> [--out DIR]
        [--gray-thresh 30] [--previews N]
Given a screenshot or a folder of screenshots, it first runs doppler_waveform
and scale_ocr on them itself; given a harness run, it reads their results.
"""
import argparse
import csv
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "flowave"))
from flowave import (GRAY_THRESH, REPO, calibration, fmt, fnum, frames_folder, mean_or_none,  # noqa: E402
                     overlay, peak_med5, pulse_extraction_raw, read_rows, resolve_input, run_stage, stage,
                     velocity_scales, waveform_roi)

DEFAULT_OUT = REPO / "data" / "flowave_crosscheck" / "output"


def envelope_rows(kind, src, scratch):
    """doppler_waveform's envelope.csv rows, read from a run or computed for screenshots."""
    folder = stage(src, "doppler_waveform", scratch) if kind == "run" else run_stage("doppler_waveform", src, scratch)
    return read_rows(folder / "envelope.csv")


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
        frames_dir = frames_folder(kind, src, scratch)
        ours = defaultdict(dict)
        for r in envelope_rows(kind, src, scratch):
            ours[r["image"]][int(r["x"])] = fnum(r["y"])
        scales = velocity_scales(kind, src, scratch)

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
                a, b0, zero_y = calibration(s)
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
                    ours_pts = [(c["x"], int(round(c["ours_y"]))) if c["ours_y"] is not None else None for c in cols]
                    cv2.imwrite(str(out / (Path(image).stem + "_flowave.png")),
                                overlay(img, roi, cols, zero_y, extra=[(ours_pts, (0, 255, 0))],
                                        label="ours (green)  FloWave peak (red), wtmean (yellow)"))

        with open(out / "flowave_summary.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=sum_fields)
            writer.writeheader()
            writer.writerows({k: fmt(v) for k, v in s.items()} for s in summaries)

    print_overall(summaries)
    print(f"Wrote {out / 'flowave_columns.csv'} and {out / 'flowave_summary.csv'}")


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
