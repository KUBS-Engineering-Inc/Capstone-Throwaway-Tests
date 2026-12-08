"""Compare three Doppler spectral envelope extraction methods on Terason screenshots:
1. Intensity-weighted average (`weighted_y`)
2. Maximum peak excursion envelope (`max_y`, furthest displacement from 0 cm/s baseline)
3. Midpoint envelope (`midpoint_y` = (max + min) / 2)

Provides `compute_envelopes_for_image(img, y_baseline=None)` as the single source of truth
for both `compare_envelopes.py` and `compare_velocities.py`.

Outputs to `data/doppler_waveform/output/waveform_compare/<image_stem>/`:
- `envelope_comparison.csv`: x, y_weighted, y_max, y_midpoint, valid
- `envelope_y.csv`: x, y (weighted mean, matching main pipeline format)
- `envelope_coordinates_weighted.csv`: x, y for valid weighted envelope points
- `envelope_coordinates_max.csv`: x, y for valid max envelope points
- `envelope_coordinates_midpoint.csv`: x, y for valid midpoint envelope points
- `waveform_coordinates.csv`: x, y for all thresholded waveform pixels
- `envelope_comparison_overlay.png`: All 3 traces overlaid together
- `envelope_overlay_weighted.png`: Weighted mean trace
- `envelope_overlay_max.png`: Maximum peak excursion trace
- `envelope_overlay_midpoint.png`: Midpoint trace
"""
from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np

from config import ASSETS_DIR, OUTPUT_DIR, THRESHOLD
from waveform_extractor import achromatic_gray, crop, subtract_horizontal_axis


def _detect_baseline_y(gray: np.ndarray, y0: int) -> float:
    """Estimate the full-image y-coordinate of the 0 cm/s horizontal baseline."""
    row_means = np.mean(gray, axis=1)
    best_row = int(np.argmax(row_means))
    return float(y0 + best_row)


def extract_three_envelopes(
    mask: np.ndarray,
    gray_clean: np.ndarray,
    offset: tuple[int, int],
    y_baseline: float | None = None,
) -> dict[str, np.ndarray]:
    """Compute weighted mean, dominant-hemisphere max peak, and midpoint envelopes per column.

    Leaves missing columns as `np.nan` without interpolation.
    """
    x0, y0 = offset
    height, width = mask.shape
    if y_baseline is None:
        y_baseline = _detect_baseline_y(gray_clean, y0)

    # Determine dominant flow hemisphere across the full ROI (above vs below 0 cm/s baseline)
    fg_y_rel, fg_x_rel = np.where(mask > 0)
    if fg_y_rel.size > 0:
        all_full_y = fg_y_rel.astype(float) + y0
        all_weights = gray_clean[fg_y_rel, fg_x_rel].astype(float)
        above_energy = float(np.sum(all_weights[all_full_y < y_baseline]))
        below_energy = float(np.sum(all_weights[all_full_y > y_baseline]))
        dominant_above = above_energy >= below_energy
    else:
        dominant_above = True

    xs = np.arange(width, dtype=np.int32) + x0
    weighted_y = np.full(width, np.nan, dtype=float)
    max_y = np.full(width, np.nan, dtype=float)
    midpoint_y = np.full(width, np.nan, dtype=float)
    valid = np.zeros(width, dtype=bool)

    for col in range(width):
        fg_rows = np.flatnonzero(mask[:, col] > 0)
        if fg_rows.size == 0:
            continue

        valid[col] = True
        full_y = fg_rows.astype(float) + y0
        weights = gray_clean[fg_rows, col].astype(float)
        w_sum = float(np.sum(weights))

        if w_sum > 0:
            weighted_y[col] = float(np.sum(full_y * weights) / w_sum)
        else:
            weighted_y[col] = float(np.mean(full_y))

        top_y = float(np.min(full_y))
        bottom_y = float(np.max(full_y))
        midpoint_y[col] = 0.5 * (top_y + bottom_y)

        # Consistent outer edge in the dominant flow hemisphere
        max_y[col] = top_y if dominant_above else bottom_y

    return {
        "x": xs,
        "weighted_y": weighted_y,
        "max_y": max_y,
        "midpoint_y": midpoint_y,
        "valid": valid,
        "y_baseline": np.array([y_baseline], dtype=float),
    }

def compute_envelopes_for_image(
    img: np.ndarray,
    y_baseline: float | None = None,
) -> tuple[dict[str, np.ndarray], np.ndarray, float]:
    """Canonical clean extraction + 3-envelope calculation on a BGR screenshot.

    Shared directly by `compare_velocities.py` so both scripts operate on identical
    masks, baselines, and pixel coordinates.
    """
    roi, offset = crop(img, "waveform")
    x0, y0 = offset
    gray = achromatic_gray(roi)
    ref_baseline = float(y_baseline) if y_baseline is not None else _detect_baseline_y(gray, y0)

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
    return results, waveform_coords, ref_baseline


def _draw_polyline_with_nans(
    canvas: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    color: tuple[int, int, int],
    thickness: int = 1,
) -> None:
    """Draw contiguous non-NaN segments without bridging across missing gaps."""
    finite = np.isfinite(ys)
    edges = np.diff(np.r_[False, finite, False].astype(int))
    for start, end in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
        if end - start >= 2:
            pts = np.column_stack((xs[start:end], np.round(ys[start:end]))).astype(np.int32)
            cv2.polylines(
                canvas,
                [pts],
                isClosed=False,
                color=color,
                thickness=thickness,
                lineType=cv2.LINE_AA,
            )
        elif end - start == 1:
            pt = (int(xs[start]), int(round(ys[start])))
            cv2.circle(canvas, pt, radius=0, color=color, thickness=-1)


def _save_valid_coords_csv(path: Path, xs: np.ndarray, ys: np.ndarray) -> None:
    """Save contiguous (x, y) pairs for finite envelope points."""
    mask = np.isfinite(ys)
    coords = np.column_stack((xs[mask], ys[mask])) if np.any(mask) else np.empty((0, 2))
    np.savetxt(
        path,
        coords,
        delimiter=",",
        header="x,y",
        comments="",
        fmt=["%d", "%.4f"],
    )


def compare_waveform_envelopes(
    image_path: Path,
    output_base_dir: Path | None = None,
    y_baseline: float | None = None,
) -> dict[str, np.ndarray]:
    """Run envelope comparison on a single image and save CSVs + overlay plots."""
    image_path = Path(image_path)
    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    results, waveform_coords, _ = compute_envelopes_for_image(img, y_baseline=y_baseline)
    xs = results["x"]

    base_dir = Path(output_base_dir) if output_base_dir is not None else (Path(OUTPUT_DIR) / "waveform_compare")
    out_dir = base_dir / image_path.stem
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Combined comparison table
    matrix = np.column_stack((
        xs,
        results["weighted_y"],
        results["max_y"],
        results["midpoint_y"],
        results["valid"].astype(int),
    ))
    np.savetxt(
        out_dir / "envelope_comparison.csv",
        matrix,
        delimiter=",",
        header="x,y_weighted,y_max,y_midpoint,valid",
        comments="",
        fmt=["%d", "%.4f", "%.4f", "%.4f", "%d"],
    )

    # 2. Standard per-image CSVs matching original directory layout
    np.savetxt(
        out_dir / "envelope_y.csv",
        np.column_stack((xs, results["weighted_y"])),
        delimiter=",",
        header="x,y",
        comments="",
        fmt=["%d", "%.4f"],
    )
    np.savetxt(
        out_dir / "waveform_coordinates.csv",
        waveform_coords,
        delimiter=",",
        header="x,y",
        comments="",
        fmt="%d",
    )
    _save_valid_coords_csv(out_dir / "envelope_coordinates_weighted.csv", xs, results["weighted_y"])
    _save_valid_coords_csv(out_dir / "envelope_coordinates_max.csv", xs, results["max_y"])
    _save_valid_coords_csv(out_dir / "envelope_coordinates_midpoint.csv", xs, results["midpoint_y"])

    # 3. Overlays
    curves = [
        ("Weighted Mean", "weighted_y", (255, 255, 0), "envelope_overlay_weighted.png"),
        ("Max Peak Edge", "max_y", (0, 255, 255), "envelope_overlay_max.png"),
        ("Midpoint (Max+Min)/2", "midpoint_y", (255, 0, 255), "envelope_overlay_midpoint.png"),
    ]

    combined = img.copy()
    for idx, (label, key, color, filename) in enumerate(curves):
        single = img.copy()
        _draw_polyline_with_nans(single, xs, results[key], color=color, thickness=1)
        cv2.putText(single, label, (16, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
        cv2.imwrite(str(out_dir / filename), single)

        _draw_polyline_with_nans(combined, xs, results[key], color=color, thickness=1)
        cv2.putText(
            combined,
            label,
            (16, 24 + idx * 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            1,
            cv2.LINE_AA,
        )

    cv2.imwrite(str(out_dir / "envelope_comparison_overlay.png"), combined)
    print(f"Saved envelope comparison outputs to {out_dir}")
    return results


def main() -> None:
    input_dir = Path(ASSETS_DIR)
    output_dir = Path(OUTPUT_DIR) / "waveform_compare"
    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

    images = sorted(p for p in input_dir.iterdir() if p.suffix.lower() in image_exts)
    if not images:
        raise FileNotFoundError(f"No images found in {input_dir}")

    for img_path in images:
        compare_waveform_envelopes(img_path, output_base_dir=output_dir)


if __name__ == "__main__":
    main()