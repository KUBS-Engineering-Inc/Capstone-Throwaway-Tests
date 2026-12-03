"""Run FloWave.US's raw-spectrum envelope extraction on Terason screenshots.

Writes FloWave's per-column traces (max, min, mean, weighted mean, envelope)
in cm/s and a per-frame summary. See flowave.py for the method and the
calibration it uses.

Usage, from the repository root:
    python tools/flowave/main.py <screenshot, folder or run> [--out DIR]
        [--gray-thresh 30] [--previews N]
Given a screenshot or a folder of screenshots, it runs scale_ocr on them for
the velocity calibration; given a harness run, it reads scale_ocr's results.
"""
import argparse
import csv
import tempfile
from pathlib import Path

import cv2

from flowave import (GRAY_THRESH, REPO, calibration, fmt, frames_folder, mean_or_none, overlay, peak_med5,
                     pulse_extraction_raw, resolve_input, velocity_scales, waveform_roi)

DEFAULT_OUT = REPO / "data" / "flowave" / "output"

COLUMN_FIELDS = ["image", "x", "detected", "n_pixels", "peak_y", "wtmean_y",
                 "max_cm_s", "min_cm_s", "mean_cm_s", "wtmean_cm_s", "envelope_cm_s"]
SUMMARY_FIELDS = ["image", "columns", "detected_columns", "zero_y", "cm_s_per_px",
                  "mean_tavg_cm_s", "wtmean_tavg_cm_s", "max_tavg_cm_s",
                  "peak_cm_s", "peak_med5_cm_s"]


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

    summaries = []
    with tempfile.TemporaryDirectory(prefix="flowave-") as scratch:
        frames_dir = frames_folder(kind, src, scratch)
        scales = velocity_scales(kind, src, scratch)
        if not scales:
            raise SystemExit("No velocity scale could be read, so there is nothing to calibrate FloWave with")
        print(f"{len(scales)} frame(s) with a velocity fit")

        with open(out / "flowave_columns.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=COLUMN_FIELDS)
            writer.writeheader()
            for n, image in enumerate(sorted(scales), 1):
                img = cv2.imread(str(frames_dir / image))
                if img is None:
                    print(f"  could not read {image}, skipped")
                    continue
                a, b0, zero_y = calibration(scales[image])
                roi = waveform_roi(img)
                cols = pulse_extraction_raw(img, roi, a, b0, zero_y, args.gray_thresh)
                for c in cols:
                    writer.writerow({"image": image, **{k: fmt(c.get(k)) for k in COLUMN_FIELDS[1:]}})

                found = [c for c in cols if c["detected"]]
                summaries.append({
                    "image": image, "columns": len(cols), "detected_columns": len(found),
                    "zero_y": zero_y, "cm_s_per_px": a,
                    "mean_tavg_cm_s": mean_or_none([c["mean_cm_s"] for c in found]),
                    "wtmean_tavg_cm_s": mean_or_none([c["wtmean_cm_s"] for c in found]),
                    "max_tavg_cm_s": mean_or_none([c["max_cm_s"] for c in found]),
                    "peak_cm_s": max((c["max_cm_s"] for c in found), default=None),
                    "peak_med5_cm_s": peak_med5(cols),
                })
                if n <= args.previews:
                    cv2.imwrite(str(out / (Path(image).stem + "_flowave.png")), overlay(img, roi, cols, zero_y))

    with open(out / "flowave_summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows({k: fmt(v) for k, v in s.items()} for s in summaries)

    def avg(key):
        return fmt(mean_or_none([s[key] for s in summaries]), 2)

    print(f"\nFloWave, average over {len(summaries)} frame(s) (cm/s):")
    print(f"  time-averaged  mean {avg('mean_tavg_cm_s')}   wtmean {avg('wtmean_tavg_cm_s')}   "
          f"max {avg('max_tavg_cm_s')}")
    print(f"  peak  {avg('peak_cm_s')}   after 5-column median {avg('peak_med5_cm_s')}")
    print(f"Wrote {out / 'flowave_columns.csv'} and {out / 'flowave_summary.csv'}")


if __name__ == "__main__":
    main()
