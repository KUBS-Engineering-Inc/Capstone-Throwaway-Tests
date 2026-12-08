"""Cross-module velocity comparison harness for Doppler spectral envelope methods.

Compares time-averaged mean velocity (TAMean) across three Doppler envelope methods:
1. Intensity-weighted average (`y_weighted`)
2. Maximum peak excursion envelope (`y_max`, halved after cycle integration per Evans/Li et al.)
3. Midpoint envelope (`y_midpoint` = (max + min) / 2)

Cardiac cycle segmentation strategy:
- Primary: Uses `modules/ecg/src/ecg_extractor.py` to detect R-peaks in the green ECG trace
  and converts ECG ROI indices to full-image x-coordinates so they align directly with
  Doppler waveform x-coordinates. Requires at least 2 R-peaks in a contiguous non-NaN segment.
- Fallback (FloWave.US approach, Coolbaugh et al. 2016): If ECG is absent (`ecg_present=False`)
  or fewer than 2 valid R-peaks are detected, segments cardiac cycles directly from the Doppler
  waveform by finding systolic velocity peaks and tracing backward to the systolic foot
  (start of rapid systolic upstroke) before each peak.

Outputs to `data/doppler_waveform/output/velocity_compare/<image_stem>/`:
- `cycle_velocities.csv`: Beat-by-beat mean velocities, valid column %, and pairwise differences
- `velocity_summary.csv`: Multi-cycle time-averaged velocities, bias, RMSE, and % difference
- `cycle_segmentation_overlay.png`: Visual check showing detected cycle boundaries and method traces
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
import cv2
import numpy as np
from scipy.signal import find_peaks


def _load_module_from_path(module_name: str, file_path: Path):
    """Dynamically load a module from a specific file path without `config.py` collisions."""
    module_dir = str(file_path.parent)
    inserted = False
    if module_dir not in sys.path:
        sys.path.insert(0, module_dir)
        inserted = True
    try:
        cached_config = sys.modules.pop("config", None)
        spec = importlib.util.spec_from_file_location(module_name, str(file_path))
        if spec is None or spec.loader is None:
            raise ImportError(f"Could not load spec for {file_path}")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = mod
        spec.loader.exec_module(mod)
        return mod
    finally:
        sys.modules.pop("config", None)
        if cached_config is not None:
            sys.modules["config"] = cached_config
        if inserted and module_dir in sys.path:
            sys.path.remove(module_dir)


REPO_ROOT = Path(__file__).resolve().parents[3]
ECG_MOD = _load_module_from_path(
    "ecg_extractor_mod",
    REPO_ROOT / "modules" / "ecg" / "src" / "ecg_extractor.py",
)
DOPPLER_COMPARE_MOD = _load_module_from_path(
    "compare_envelopes_mod",
    REPO_ROOT / "modules" / "doppler_waveform" / "src" / "compare_envelopes.py",
)


def _max_nan_run(arr: np.ndarray) -> int:
    is_nan = ~np.isfinite(arr)
    if not np.any(is_nan):
        return 0
    edges = np.diff(np.r_[False, is_nan, False].astype(int))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    return int(np.max(ends - starts))


def detect_cycles_from_ecg(img: np.ndarray) -> tuple[list[tuple[int, int]], dict]:
    """Primary cycle detector: find R-peak x-coordinates in full-image pixel space.

    Note: `detect_r_peaks` returns indices relative to the ECG ROI (`0 .. width-1`),
    so we add `x_coords[0]` to map them into full-image x-coordinates matching Doppler `x`.
    """
    _, coords, y, _, coverage, ecg_present = ECG_MOD.extract_ecg(img)
    r_peak_indices = ECG_MOD.detect_r_peaks(y, ecg_present, img.shape[1])

    if not ecg_present or len(r_peak_indices) < 2:
        return [], {
            "method": "ecg",
            "ecg_present": bool(ecg_present),
            "coverage": float(coverage),
            "r_peaks_x": [],
        }

    r_peaks_x = coords[r_peak_indices, 0].astype(int)
    cycles: list[tuple[int, int]] = []

    # Reject an R-R interval only if a wide sweep-bar NaN gap (> 10 px) interrupts the ECG trace
    for idx_a, idx_b in zip(r_peak_indices[:-1], r_peak_indices[1:]):
        if _max_nan_run(y[idx_a : idx_b + 1]) <= 10:
            cycles.append((int(coords[idx_a, 0]), int(coords[idx_b, 0])))

    return cycles, {
        "method": "ecg",
        "ecg_present": bool(ecg_present),
        "coverage": float(coverage),
        "r_peaks_x": r_peaks_x.tolist(),
    }


def detect_cycles_from_doppler_fallback(
    xs: np.ndarray,
    velocity_series: np.ndarray,
    min_cycle_px: int = 45,
) -> tuple[list[tuple[int, int]], dict]:
    """Fallback cycle detector (FloWave.US style, Coolbaugh et al. 2016).

    When ECG is unavailable or has < 2 valid R-peaks, detects systolic peaks on the
    Doppler velocity curve within contiguous non-NaN segments and steps backward from
    each peak to locate the foot of systole (local nadir / onset of systolic upstroke).
    """
    finite = np.isfinite(velocity_series)
    if not np.any(finite):
        return [], {"method": "doppler_fallback", "systolic_peaks_x": [], "feet_x": []}

    padded = np.r_[False, finite, False]
    seg_starts = np.flatnonzero(padded[1:] & ~padded[:-1])
    seg_ends = np.flatnonzero(~padded[1:] & padded[:-1])

    all_peaks_x: list[int] = []
    all_feet_x: list[int] = []
    cycles: list[tuple[int, int]] = []

    for start, end in zip(seg_starts, seg_ends):
        seg_v = velocity_series[start:end]
        seg_x = xs[start:end]
        if len(seg_v) < min_cycle_px:
            continue

        # Smooth slightly to suppress speckle jitter before peak/foot search
        kernel = np.ones(5, dtype=float) / 5.0
        v_smooth = np.convolve(seg_v, kernel, mode="same")

        v_range = float(np.nanmax(v_smooth) - np.nanmin(v_smooth))
        if v_range <= 0:
            continue

        prominence = 0.35 * v_range
        peaks, _ = find_peaks(v_smooth, prominence=prominence, distance=min_cycle_px)
        if len(peaks) < 2:
            continue

        # Estimate dominant cardiac period in pixels (FloWave.US cardiac frequency window)
        median_period = int(np.median(np.diff(peaks)))
        lookback = max(10, int(0.35 * median_period))

        feet_indices: list[int] = []
        for pk in peaks:
            search_left = max(0, pk - lookback)
            window = v_smooth[search_left : pk + 1]
            # Foot of systole = minimum velocity right before the systolic upstroke
            foot_rel = int(np.argmin(window))
            feet_indices.append(search_left + foot_rel)

        # Deduplicate feet while preserving order
        feet_indices = sorted(set(feet_indices))
        all_peaks_x.extend(seg_x[peaks].astype(int).tolist())
        all_feet_x.extend(seg_x[feet_indices].astype(int).tolist())

        for f_start, f_end in zip(feet_indices[:-1], feet_indices[1:]):
            if (f_end - f_start) >= int(0.5 * min_cycle_px):
                cycles.append((int(seg_x[f_start]), int(seg_x[f_end])))

    return cycles, {
        "method": "doppler_fallback",
        "systolic_peaks_x": all_peaks_x,
        "feet_x": all_feet_x,
    }


def compute_cycle_velocities(
    xs: np.ndarray,
    v_weighted: np.ndarray,
    v_max: np.ndarray,
    v_midpoint: np.ndarray,
    cycles: list[tuple[int, int]],
    max_sweep_gap_px: int = 20,
) -> list[dict]:
    """Integrate (average) each velocity method over complete cardiac cycles.

    Rejects a cycle if it is interrupted by a wide sweep-bar NaN gap (> `max_sweep_gap_px`
    consecutive missing columns). For noisy/low-signal traces with minor diastolic dropout
    (<= `max_sweep_gap_px`), averages over the observed finite columns without fabricating
    interpolated values, and records `valid_pct` so cycle data quality is explicit.

    Per Evans (1985) and Li et al. (1993), the 1/2 factor for the maximum envelope
    method is applied AFTER time-averaging across each complete cardiac cycle.
    """
    rows: list[dict] = []
    for cycle_idx, (x_start, x_end) in enumerate(cycles, start=1):
        mask = (xs >= x_start) & (xs < x_end)
        if not np.any(mask):
            continue

        w_seg = v_weighted[mask]
        m_seg = v_max[mask]
        mid_seg = v_midpoint[mask]

        finite_mask = np.isfinite(w_seg) & np.isfinite(m_seg) & np.isfinite(mid_seg)
        if not np.any(finite_mask):
            continue

        # Reject cycles interrupted by a wide sweep-bar blank region
        if _max_nan_run(np.where(finite_mask, 0.0, np.nan)) > max_sweep_gap_px:
            continue

        valid_pct = float(np.mean(finite_mask) * 100.0)
        mean_w = float(np.mean(w_seg[finite_mask]))
        mean_max_raw = float(np.mean(m_seg[finite_mask]))
        mean_max_half = 0.5 * mean_max_raw
        mean_mid = float(np.mean(mid_seg[finite_mask]))

        rows.append({
            "cycle_idx": cycle_idx,
            "x_start": x_start,
            "x_end": x_end,
            "width_px": x_end - x_start,
            "valid_pct": valid_pct,
            "v_weighted_mean": mean_w,
            "v_max_raw_mean": mean_max_raw,
            "v_max_half_mean": mean_max_half,
            "v_midpoint_mean": mean_mid,
            "diff_max_half_vs_weighted": mean_max_half - mean_w,
            "diff_midpoint_vs_weighted": mean_mid - mean_w,
            "pct_err_max_half": ((mean_w - mean_max_half) / mean_w * 100.0) if mean_w != 0 else np.nan,
            "pct_err_midpoint": ((mean_w - mean_mid) / mean_w * 100.0) if mean_w != 0 else np.nan,
        })
    return rows


def save_cycle_overlay(
    img: np.ndarray,
    results: dict,
    cycles: list[tuple[int, int]],
    seg_meta: dict,
    out_path: Path,
):
    """Save diagnostic image showing the 3 Doppler envelopes + vertical cycle boundaries."""
    overlay = img.copy()
    xs = results["x"]

    curves = [
        ("Weighted Mean", results["weighted_y"], (255, 255, 0)),
        ("Max Peak Edge", results["max_y"], (0, 255, 255)),
        ("Midpoint", results["midpoint_y"], (255, 0, 255)),
    ]
    for _, ys, color in curves:
        DOPPLER_COMPARE_MOD._draw_polyline_with_nans(overlay, xs, ys, color=color, thickness=1)

    y_min_roi = int(np.nanmin(results["max_y"])) - 15 if np.any(np.isfinite(results["max_y"])) else 300
    y_max_roi = int(np.nanmax(results["midpoint_y"])) + 25 if np.any(np.isfinite(results["midpoint_y"])) else img.shape[0] - 20
    y_min_roi = max(0, y_min_roi)
    y_max_roi = min(img.shape[0] - 1, y_max_roi)

    # Draw vertical cycle boundary lines (green = ECG R-peaks, orange = Doppler fallback feet)
    boundary_color = (0, 255, 0) if seg_meta["method"] == "ecg" else (0, 165, 255)
    drawn_x = set()
    for idx, (x0, x1) in enumerate(cycles, start=1):
        for bx in (x0, x1):
            if bx not in drawn_x:
                cv2.line(overlay, (bx, y_min_roi), (bx, y_max_roi), boundary_color, 1, cv2.LINE_AA)
                drawn_x.add(bx)
        mid_x = (x0 + x1) // 2
        cv2.putText(
            overlay,
            f"C{idx}",
            (mid_x - 10, y_min_roi + 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            boundary_color,
            1,
            cv2.LINE_AA,
        )

    cv2.putText(
        overlay,
        f"Cycle source: {seg_meta['method']} ({len(cycles)} complete cycles)",
        (16, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        boundary_color,
        1,
        cv2.LINE_AA,
    )
    cv2.imwrite(str(out_path), overlay)


def run_velocity_comparison(
    image_path: Path,
    output_base_dir: Path,
    y_baseline: float,
    cm_per_px: float,
    max_sweep_gap_px: int = 20,
):
    """Run full cross-module velocity comparison for a single Terason screenshot."""
    image_path = Path(image_path)
    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    # 1. Extract the 3 unfiltered Doppler envelopes in full-image pixel coordinates
    roi, offset = DOPPLER_COMPARE_MOD.crop(img, "waveform")
    gray = DOPPLER_COMPARE_MOD.achromatic_gray(roi)
    gray_clean = DOPPLER_COMPARE_MOD.subtract_horizontal_axis(gray)
    _, raw_mask = cv2.threshold(gray_clean, DOPPLER_COMPARE_MOD.THRESHOLD, 255, cv2.THRESH_BINARY)
    mask = cv2.morphologyEx(raw_mask, cv2.MORPH_OPEN, np.ones((2, 2), dtype=np.uint8))

    # 1. Extract the 3 unfiltered Doppler envelopes via the shared canonical helper
    env, _, y_baseline = DOPPLER_COMPARE_MOD.compute_envelopes_for_image(
        img, y_baseline=y_baseline
    )
    xs = env["x"]

    # Convert pixel y-coordinates to instantaneous velocity (cm/s)
    v_weighted = (y_baseline - env["weighted_y"]) * cm_per_px
    v_max = (y_baseline - env["max_y"]) * cm_per_px
    v_midpoint = (y_baseline - env["midpoint_y"]) * cm_per_px

    # 2. Primary cycle detection via ECG R-peaks
    cycles, seg_meta = detect_cycles_from_ecg(img)

    # 3. Fallback to FloWave.US Doppler systolic foot detection if ECG failed or < 2 R-peaks
    if len(cycles) == 0:
        cycles, seg_meta = detect_cycles_from_doppler_fallback(xs, v_weighted)

    if len(cycles) == 0:
        raise RuntimeError(
            f"Could not detect any complete cardiac cycles in {image_path.name} "
            f"(tried ECG and Doppler fallback)."
        )

    # 4. Compute per-cycle and multi-cycle time-averaged velocities
    cycle_rows = compute_cycle_velocities(
        xs, v_weighted, v_max, v_midpoint, cycles, max_sweep_gap_px=max_sweep_gap_px
    )
    if not cycle_rows:
        raise RuntimeError(
            f"All detected cycles in {image_path.name} exceeded max_sweep_gap_px={max_sweep_gap_px}."
        )

    out_dir = Path(output_base_dir) / image_path.stem
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save diagnostic cycle overlay
    save_cycle_overlay(img, env, cycles, seg_meta, out_dir / "cycle_segmentation_overlay.png")

    # Save beat-by-beat CSV
    cycle_header = (
        "cycle_idx,x_start,x_end,width_px,valid_pct,v_weighted_mean,v_max_raw_mean,"
        "v_max_half_mean,v_midpoint_mean,diff_max_half_vs_weighted,"
        "diff_midpoint_vs_weighted,pct_err_max_half,pct_err_midpoint"
    )
    cycle_matrix = np.array(
        [[r[col] for col in cycle_header.split(",")] for r in cycle_rows],
        dtype=float,
    )
    np.savetxt(
        out_dir / "cycle_velocities.csv",
        cycle_matrix,
        delimiter=",",
        header=cycle_header,
        comments="",
        fmt=["%d", "%d", "%d", "%d", "%.1f", "%.4f", "%.4f", "%.4f", "%.4f", "%.4f", "%.4f", "%.2f", "%.2f"],
    )

    # Multi-cycle overall summary (time-weighted across total cycle pixels)
    widths = np.array([r["width_px"] for r in cycle_rows], dtype=float)
    w_means = np.array([r["v_weighted_mean"] for r in cycle_rows], dtype=float)
    max_half_means = np.array([r["v_max_half_mean"] for r in cycle_rows], dtype=float)
    mid_means = np.array([r["v_midpoint_mean"] for r in cycle_rows], dtype=float)

    overall_w = float(np.average(w_means, weights=widths))
    overall_max_half = float(np.average(max_half_means, weights=widths))
    overall_mid = float(np.average(mid_means, weights=widths))

    rmse_max_half = float(np.sqrt(np.mean((max_half_means - w_means) ** 2)))
    rmse_mid = float(np.sqrt(np.mean((mid_means - w_means) ** 2)))

    pct_diff_max_half = ((overall_w - overall_max_half) / overall_w * 100.0) if overall_w != 0 else np.nan
    pct_diff_mid = ((overall_w - overall_mid) / overall_w * 100.0) if overall_w != 0 else np.nan

    summary_lines = [
        "metric,value",
        f"image,{image_path.name}",
        f"cycle_detection_method,{seg_meta['method']}",
        f"complete_cycles_count,{len(cycle_rows)}",
        f"y_baseline_px,{y_baseline:.2f}",
        f"cm_per_px,{cm_per_px:.6f}",
        f"tamean_weighted_cm_s,{overall_w:.4f}",
        f"tamean_max_half_cm_s,{overall_max_half:.4f}",
        f"tamean_midpoint_cm_s,{overall_mid:.4f}",
        f"bias_max_half_vs_weighted_cm_s,{overall_max_half - overall_w:.4f}",
        f"bias_midpoint_vs_weighted_cm_s,{overall_mid - overall_w:.4f}",
        f"rmse_max_half_vs_weighted_cm_s,{rmse_max_half:.4f}",
        f"rmse_midpoint_vs_weighted_cm_s,{rmse_mid:.4f}",
        f"rel_pct_diff_max_half,{pct_diff_max_half:.2f}",
        f"rel_pct_diff_midpoint,{pct_diff_mid:.2f}",
    ]
    (out_dir / "velocity_summary.csv").write_text("\n".join(summary_lines) + "\n")

    print(f"[{image_path.name}] Cycles via {seg_meta['method']} ({len(cycle_rows)} cycles)")
    print(f"  TAMean Weighted: {overall_w:.2f} cm/s")
    print(f"  TAMean Max/2:    {overall_max_half:.2f} cm/s (Diff: {pct_diff_max_half:+.2f}%, RMSE: {rmse_max_half:.2f} cm/s)")
    print(f"  TAMean Midpoint: {overall_mid:.2f} cm/s (Diff: {pct_diff_mid:+.2f}%, RMSE: {rmse_mid:.2f} cm/s)")


def main():
    data_dir = REPO_ROOT / "data" / "doppler_waveform"
    input_dir = data_dir / "input"
    output_dir = data_dir / "output" / "velocity_compare"

    # Select input screenshot from `data/doppler_waveform/input/`
    target_filename = "waveform_sweepbar.png"

    # Replace with `scale_ocr` outputs for the target image:
    y_baseline = 556.0   # Pixel y-coordinate of the 0 cm/s baseline
    cm_per_px = 0.66     # Velocity scale factor (cm/s per vertical pixel)

    run_velocity_comparison(
        image_path=input_dir / target_filename,
        output_base_dir=output_dir,
        y_baseline=y_baseline,
        cm_per_px=cm_per_px,
    )


if __name__ == "__main__":
    main()