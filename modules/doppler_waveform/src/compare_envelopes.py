"""Compare three Doppler spectral envelope extraction methods on a Terason screenshot.

Methods compared (unfiltered, raw per-column values; no morphology, median filter, or gap-fill):
1. Intensity-weighted average (center of mass per column)
2. Maximum peak excursion envelope (pixel farthest from 0 cm/s baseline per column; 1/2 scaling applied downstream)
3. Midpoint envelope ((upper_min_y + lower_max_y) / 2 per column)

Outputs to `data/doppler_waveform/output/waveform_compare/<image_stem>/`:
- `envelope_comparison_overlay.png`: Thin color-coded overlay of all 3 envelopes
- `envelope_overlay_weighted.png`: Individual overlay for intensity-weighted mean
- `envelope_overlay_max.png`: Individual overlay for maximum peak edge
- `envelope_overlay_midpoint.png`: Individual overlay for midpoint (max + min) / 2
- `envelope_comparison.csv`: Combined per-column x, y_weighted, y_max, y_midpoint, valid
- `envelope_coordinates_weighted.csv`: (x, y) coordinates for weighted average
- `envelope_coordinates_max.csv`: (x, y) coordinates for maximum peak edge
- `envelope_coordinates_midpoint.csv`: (x, y) coordinates for midpoint
- `envelope_y.csv`: 1D y-series for all 3 methods plus validity mask
- `waveform_coordinates.csv`: All thresholded foreground (x, y) pixels
"""
from pathlib import Path
import cv2
import numpy as np

from config import THRESHOLD
from waveform_extractor import achromatic_gray, crop, subtract_horizontal_axis


def _detect_baseline_y(gray, y0):
    """Estimate the 0 cm/s baseline y-coordinate from the strongest horizontal axis row."""
    row_bg = np.percentile(gray, 25, axis=1)
    if row_bg.size == 0 or np.max(row_bg) <= THRESHOLD:
        return None
    axis_rows = np.flatnonzero(row_bg > THRESHOLD)
    if axis_rows.size == 0:
        return None
    return float(np.mean(axis_rows)) + y0


def extract_three_envelopes(mask, gray, offset, y_baseline=None):
    """Compute raw, unfiltered weighted-average, maximum-excursion, and midpoint envelopes.

    Expects `mask` and `gray` to already have horizontal axis lines removed (e.g. via
    `subtract_horizontal_axis`). When `y_baseline` is provided, `max_y` selects the
    foreground pixel with the largest |y - y_baseline| in each column so bidirectional /
    sub-baseline excursions are captured alongside upward peaks.
    All missing columns remain NaN (no interpolation or smoothing applied).
    """
    if mask.shape != gray.shape:
        raise ValueError(f"mask shape {mask.shape} does not match gray shape {gray.shape}")

    x0, y0 = offset
    _, width = mask.shape

    weighted_y = np.full(width, np.nan, dtype=float)
    max_y = np.full(width, np.nan, dtype=float)
    midpoint_y = np.full(width, np.nan, dtype=float)

    for x in range(width):
        foreground_y = np.flatnonzero(mask[:, x] > 0)
        if foreground_y.size:
            top_y = float(foreground_y.min())
            bottom_y = float(foreground_y.max())
            full_y = foreground_y.astype(float) + y0

            if y_baseline is not None:
                peak_idx = int(np.argmax(np.abs(full_y - y_baseline)))
                max_y[x] = full_y[peak_idx]
            else:
                max_y[x] = top_y + y0

            midpoint_y[x] = 0.5 * (top_y + bottom_y) + y0

            weights = gray[foreground_y, x].astype(float)
            weight_sum = weights.sum()
            if weight_sum > 0:
                weighted_y[x] = (np.dot(foreground_y, weights) / weight_sum) + y0

    valid = np.isfinite(max_y)
    if not np.any(valid):
        raise ValueError("No Doppler waveform detected: check ROI and threshold.")

    envelope_x = np.arange(width) + x0
    return {
        "x": envelope_x,
        "weighted_y": weighted_y,
        "max_y": max_y,
        "midpoint_y": midpoint_y,
        "valid": valid,
    }


def _draw_polyline_with_nans(canvas, xs, ys, color, thickness=1):
    """Draw continuous segments without connecting across NaN gaps."""
    finite = np.isfinite(ys)
    edges = np.diff(np.r_[False, finite, False].astype(int))
    for start, end in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
        if end - start >= 2:
            pts = np.column_stack((xs[start:end], np.round(ys[start:end]))).astype(np.int32)
            cv2.polylines(canvas, [pts], isClosed=False, color=color, thickness=thickness,
                          lineType=cv2.LINE_AA)
        elif end - start == 1:
            pt = (int(xs[start]), int(round(ys[start])))
            cv2.circle(canvas, pt, radius=0, color=color, thickness=-1)


def _render_overlay(img, xs, curves, out_path, thickness=1):
    """Render one or more envelope curves onto a copy of `img` with a legend."""
    overlay = img.copy()

    for _, ys, color in curves:
        _draw_polyline_with_nans(overlay, xs, ys, color=color, thickness=thickness)

    pad_x, pad_y = 16, 24
    for idx, (label, _, color) in enumerate(curves):
        y_pos = pad_y + idx * 24
        cv2.line(overlay, (pad_x, y_pos - 5), (pad_x + 24, y_pos - 5), color, 2)
        cv2.putText(
            overlay,
            label,
            (pad_x + 32, y_pos),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            1,
            cv2.LINE_AA,
        )

    cv2.imwrite(str(out_path), overlay)


def save_all_overlays(img, results, out_dir):
    """Save 1 thin combined comparison overlay and 3 individual overlays (4 PNGs total)."""
    xs = results["x"]

    # BGR colors: Cyan = Weighted Mean, Yellow = Max Peak Edge, Magenta = Midpoint
    curve_specs = [
        ("weighted", "Weighted Mean", results["weighted_y"], (255, 255, 0)),
        ("max", "Max Peak Edge", results["max_y"], (0, 255, 255)),
        ("midpoint", "Midpoint (Max+Min)/2", results["midpoint_y"], (255, 0, 255)),
    ]

    # 1. Combined overlay with 1px lines so curves do not cover each other
    combined_curves = [(label, ys, color) for _, label, ys, color in curve_specs]
    _render_overlay(
        img,
        xs,
        combined_curves,
        out_dir / "envelope_comparison_overlay.png",
        thickness=1,
    )

    # 2-4. Individual overlay PNG for each method
    for key, label, ys, color in curve_specs:
        _render_overlay(
            img,
            xs,
            [(label, ys, color)],
            out_dir / f"envelope_overlay_{key}.png",
            thickness=1,
        )


def compare_waveform_envelopes(image_path, output_base_dir, y_baseline=None):
    """Run all 3 unfiltered envelope methods on `image_path` and save 4 overlays + CSVs."""
    image_path = Path(image_path)
    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    roi, offset = crop(img, "waveform")
    x0, y0 = offset
    gray = achromatic_gray(roi)
    ref_baseline = y_baseline if y_baseline is not None else _detect_baseline_y(gray, y0)
    gray_clean = subtract_horizontal_axis(gray)
    _, raw_mask = cv2.threshold(gray_clean, THRESHOLD, 255, cv2.THRESH_BINARY)
    clean_mask = cv2.morphologyEx(raw_mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))

    ys, xs_fg = np.where(clean_mask > 0)
    waveform_coords = np.column_stack((xs_fg + x0, ys + y0)).astype(np.int32)

    results = extract_three_envelopes(
        clean_mask,
        gray_clean,
        offset,
        y_baseline=ref_baseline,
    )

    out_dir = Path(output_base_dir) / image_path.stem
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Save 4 overlay PNGs (1 combined + 3 individual, no mask saved)
    save_all_overlays(img, results, out_dir)

    xs = results["x"]
    valid_int = results["valid"].astype(int)

    # 2. Combined comparison CSV
    combined_data = np.column_stack((
        xs,
        results["weighted_y"],
        results["max_y"],
        results["midpoint_y"],
        valid_int,
    ))
    np.savetxt(
        out_dir / "envelope_comparison.csv",
        combined_data,
        delimiter=",",
        header="x,y_weighted,y_max,y_midpoint,valid",
        comments="",
        fmt=["%d", "%.4f", "%.4f", "%.4f", "%d"],
    )

    # 3. Individual (x, y) coordinate CSVs matching existing pipeline schema
    method_map = {
        "weighted": results["weighted_y"],
        "max": results["max_y"],
        "midpoint": results["midpoint_y"],
    }
    for method_name, ys in method_map.items():
        coords = np.column_stack((xs, ys))
        np.savetxt(
            out_dir / f"envelope_coordinates_{method_name}.csv",
            coords,
            delimiter=",",
            header="x,y",
            comments="",
            fmt=["%d", "%.4f"],
        )

    # 4. 1D envelope_y.csv (all methods + valid flag)
    y_only = np.column_stack((
        results["weighted_y"],
        results["max_y"],
        results["midpoint_y"],
        valid_int,
    ))
    np.savetxt(
        out_dir / "envelope_y.csv",
        y_only,
        delimiter=",",
        header="y_weighted,y_max,y_midpoint,valid",
        comments="",
        fmt=["%.4f", "%.4f", "%.4f", "%d"],
    )

    # 5. Foreground waveform pixel coordinates
    np.savetxt(
        out_dir / "waveform_coordinates.csv",
        waveform_coords,
        delimiter=",",
        header="x,y",
        comments="",
        fmt="%d",
    )

    print(f"Saved comparison outputs for {image_path.name} -> {out_dir}")


def main():
    repo_root = Path(__file__).resolve().parents[3]
    data_dir = repo_root / "data" / "doppler_waveform"
    input_dir = data_dir / "input"
    output_compare_dir = data_dir / "output" / "waveform_compare"

    # Select which PNG in `data/doppler_waveform/input/` to compare:
    # Options: "waveform_good.png", "waveform_bad_signal.png",
    #          "waveform_bad_streaks.png", "waveform_sweepbar.png"
    target_filename = "waveform_sweepbar.png"

    image_path = input_dir / target_filename
    compare_waveform_envelopes(image_path, output_compare_dir)


if __name__ == "__main__":
    main()