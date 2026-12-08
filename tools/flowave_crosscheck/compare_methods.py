"""1-on-1 velocity error comparison between our 3 envelope methods and FloWave.

Usage, from the repository root:
    python tools/flowave_crosscheck/compare_methods.py data/doppler_waveform/input/waveform_good.png
"""
import argparse
import importlib.util
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
WAVE_SRC = REPO / "modules" / "doppler_waveform" / "src"

sys.path.insert(0, str(REPO / "tools" / "flowave"))

from flowave import calibration, resolve_input, velocity_scales  # noqa: E402


def _load_module(name: str, file_path: Path):
    """Load `file_path` without leaving its `config.py` cached in `sys.modules`."""
    module_dir = str(file_path.parent)
    inserted = False
    if module_dir not in sys.path:
        sys.path.insert(0, module_dir)
        inserted = True
    cached_config = sys.modules.pop("config", None)
    try:
        spec = importlib.util.spec_from_file_location(name, file_path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod
    finally:
        sys.modules.pop("config", None)
        if cached_config is not None:
            sys.modules["config"] = cached_config
        if inserted and module_dir in sys.path:
            sys.path.remove(module_dir)


_cmp_vel = _load_module("dw_compare_velocities", WAVE_SRC / "compare_velocities.py")
detect_cycles_from_doppler_fallback = _cmp_vel.detect_cycles_from_doppler_fallback
detect_cycles_from_ecg = _cmp_vel.detect_cycles_from_ecg

DEFAULT_FW_OUT = REPO / "data" / "flowave_crosscheck" / "output"
DEFAULT_WAVE_OUT = REPO / "data" / "doppler_waveform" / "output"


def calc_error_stats(ours: np.ndarray, ref: np.ndarray, label: str) -> dict:
    diff = ours - ref
    ref_mean = float(np.mean(ref))
    ours_mean = float(np.mean(ours))
    return {
        "comparison": label,
        "n_samples": int(len(diff)),
        "ours_mean_cm_s": round(ours_mean, 4),
        "flowave_mean_cm_s": round(ref_mean, 4),
        "signed_bias_cm_s": round(float(np.mean(diff)), 4),
        "mae_cm_s": round(float(np.mean(np.abs(diff))), 4),
        "rmse_cm_s": round(float(np.sqrt(np.mean(diff ** 2))), 4),
        "rel_pct_error": round(float(((ours_mean - ref_mean) / ref_mean) * 100.0), 2)
        if ref_mean != 0
        else np.nan,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "image",
        type=Path,
        help="Path to Doppler screenshot (e.g., data/doppler_waveform/input/waveform_good.png)",
    )
    ap.add_argument(
        "--fw-dir",
        type=Path,
        default=None,
        help="Directory containing flowave_columns.csv (default: data/flowave_crosscheck/output/<stem>)",
    )
    args = ap.parse_args()

    img_path = args.image.resolve()
    stem = img_path.stem
    fw_dir = args.fw_dir or (DEFAULT_FW_OUT / stem)
    fw_cols_csv = fw_dir / "flowave_columns.csv"

    if not fw_cols_csv.exists():
        raise SystemExit(
            f"Missing {fw_cols_csv}. Run first:\n"
            f"  python tools/flowave_crosscheck/main.py {args.image}"
        )

    # 1. Load FloWave per-column output
    fw_df = pd.read_csv(fw_cols_csv)
    fw_df = fw_df[fw_df["image"] == img_path.name].copy()
    if fw_df.empty:
        raise SystemExit(f"No rows for {img_path.name} inside {fw_cols_csv}")

    # 2. Load or generate our 3-envelope pixel CSV
    env_csv = DEFAULT_WAVE_OUT / "waveform_compare" / stem / "envelope_comparison.csv"
    if not env_csv.exists():
        subprocess.run([sys.executable, str(WAVE_SRC / "compare_envelopes.py")], check=True)
    if not env_csv.exists():
        raise SystemExit(f"Could not find {env_csv} even after running compare_envelopes.py")
    ours_df = pd.read_csv(env_csv)

    # 3. Get exact scale_ocr linear calibration (a * y + b0)
    kind, src = resolve_input(str(img_path))
    with tempfile.TemporaryDirectory(prefix="scale-") as scratch:
        scales = velocity_scales(kind, src, scratch)
    if img_path.name not in scales:
        raise SystemExit(f"scale_ocr failed to find velocity calibration for {img_path.name}")
    a, b0, _ = calibration(scales[img_path.name])

    # 4. Merge 1-on-1 by full-image pixel x-coordinate & calibrate
    df = pd.merge(fw_df, ours_df, on="x", how="inner")
    df["ours_weighted_cm_s"] = a * df["y_weighted"] + b0
    df["ours_midpoint_cm_s"] = a * df["y_midpoint"] + b0
    df["ours_max_cm_s"] = a * df["y_max"] + b0

    # --- LEVEL 1: Column-by-column 1-on-1 match (all overlapping valid columns) ---
    both = df[
        (df["detected"] == 1)
        & np.isfinite(df["ours_weighted_cm_s"])
        & np.isfinite(df["ours_midpoint_cm_s"])
        & np.isfinite(df["ours_max_cm_s"])
    ].copy()

    summary_rows = [
        calc_error_stats(
            both["ours_weighted_cm_s"].to_numpy(),
            both["wtmean_cm_s"].to_numpy(),
            "1. Weighted vs FW wtmean (per-col)",
        ),
        calc_error_stats(
            both["ours_midpoint_cm_s"].to_numpy(),
            both["mean_cm_s"].to_numpy(),
            "2. Midpoint vs FW mean (per-col)",
        ),
        calc_error_stats(
            both["ours_max_cm_s"].to_numpy(),
            both["max_cm_s"].to_numpy(),
            "3. Max (raw) vs FW max (per-col)",
        ),
    ]

    # --- LEVEL 2: Cardiac-cycle 1-on-1 match (complete beats, 1/2 applied after cycle avg) ---
    img = cv2.imread(str(img_path))
    cycles, seg_meta = detect_cycles_from_ecg(img)
    if not cycles:
        cycles, seg_meta = detect_cycles_from_doppler_fallback(
            df["x"].to_numpy(), df["ours_weighted_cm_s"].to_numpy()
        )

    cycle_rows = []
    for idx, (x0, x1) in enumerate(cycles, start=1):
        sub = df[(df["x"] >= x0) & (df["x"] < x1)]
        if sub.empty:
            continue
        valid_beat = (
            (sub["detected"] == 1)
            & np.isfinite(sub["ours_weighted_cm_s"])
            & np.isfinite(sub["ours_midpoint_cm_s"])
            & np.isfinite(sub["ours_max_cm_s"])
        )
        if not np.all(valid_beat):
            continue

        cycle_rows.append({
            "cycle": idx,
            "x_start": x0,
            "x_end": x1,
            "ours_weighted_cm_s": float(sub["ours_weighted_cm_s"].mean()),
            "fw_wtmean_cm_s": float(sub["wtmean_cm_s"].mean()),
            "ours_midpoint_cm_s": float(sub["ours_midpoint_cm_s"].mean()),
            "fw_mean_cm_s": float(sub["mean_cm_s"].mean()),
            "ours_max_half_cm_s": 0.5 * float(sub["ours_max_cm_s"].mean()),
            "fw_max_half_cm_s": 0.5 * float(sub["max_cm_s"].mean()),
        })

    cycles_df = pd.DataFrame(cycle_rows)
    if not cycles_df.empty:
        cycles_out = fw_dir / "three_methods_1to1_cycles.csv"
        cycles_df.to_csv(cycles_out, index=False)
        summary_rows.extend([
            calc_error_stats(
                cycles_df["ours_weighted_cm_s"].to_numpy(),
                cycles_df["fw_wtmean_cm_s"].to_numpy(),
                "1. Weighted vs FW wtmean (cycle)",
            ),
            calc_error_stats(
                cycles_df["ours_midpoint_cm_s"].to_numpy(),
                cycles_df["fw_mean_cm_s"].to_numpy(),
                "2. Midpoint vs FW mean (cycle)",
            ),
            calc_error_stats(
                cycles_df["ours_max_half_cm_s"].to_numpy(),
                cycles_df["fw_max_half_cm_s"].to_numpy(),
                "3. Max/2 vs FW max/2 (cycle)",
            ),
            calc_error_stats(
                cycles_df["ours_midpoint_cm_s"].to_numpy(),
                cycles_df["fw_wtmean_cm_s"].to_numpy(),
                "2b. Midpoint vs FW wtmean (cycle)",
            ),
            calc_error_stats(
                cycles_df["ours_max_half_cm_s"].to_numpy(),
                cycles_df["fw_wtmean_cm_s"].to_numpy(),
                "3b. Max/2 vs FW wtmean (cycle)",
            ),
        ])

    summary_df = pd.DataFrame(summary_rows)
    summary_out = fw_dir / "three_methods_1to1_errors.csv"
    summary_df.to_csv(summary_out, index=False)

    print(f"\n1-on-1 Error Summary for {img_path.name} (cycles via {seg_meta.get('method', 'unknown')}):")
    print(summary_df.to_string(index=False))
    print(f"\nSaved: {summary_out}")


if __name__ == "__main__":
    main()