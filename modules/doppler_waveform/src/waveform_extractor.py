"""Find the white spectral Doppler waveform and its envelope in a full Terason screenshot.
Ported from scratch/waveform.ipynb; all coordinates are full-image pixels."""
import cv2
import numpy as np

from config import MAX_INTERPOLATION_GAP, MEDIAN_KERNEL, REF_H, REF_W, ROIS, THRESHOLD


def scaled_roi(img, name):
    h, w = img.shape[:2]
    x0, y0, x1, y1 = ROIS[name]
    sx, sy = w / REF_W, h / REF_H
    sx0, sy0, sx1, sy1 = int(x0 * sx), int(y0 * sy), int(x1 * sx), int(y1 * sy)

    # Extend waveform ROI to the bottom of the black spectral plot (0.845 * h = y=649 on 768p),
    # staying strictly above the "Spectral" UI label while capturing sub-baseline flow.
    if name == "waveform":
        sy1 = max(sy1, int(0.845 * h))

    return sx0, sy0, sx1, sy1


def crop(img, name):
    x0, y0, x1, y1 = scaled_roi(img, name)
    return img[y0:y1, x0:x1], (x0, y0)


def achromatic_gray(roi, max_chroma=20):
    """Convert BGR ROI to grayscale while suppressing any colored UI/trace pixels
    (both green ECG lines and orange/salmon baseline time ticks).

    Doppler spectral pixels are neutral grayscale (R ≈ G ≈ B), so their channel
    spread `max(B, G, R) - min(B, G, R)` is small.
    """
    b, g, r = cv2.split(roi)
    c_min = np.minimum(np.minimum(b, g), r)
    c_max = np.maximum(np.maximum(b, g), r)
    neutral = c_min.copy()
    neutral[(c_max.astype(np.int16) - c_min.astype(np.int16)) > max_chroma] = 0
    return neutral


def subtract_horizontal_axis(gray, percentile=25):
    """Remove static horizontal axis lines (0 cm/s baseline) via per-row percentile subtraction.

    Because the 0 cm/s axis line spans the full width at constant intensity while Doppler flow
    is intermittent across columns, subtracting each row's 25th-percentile intensity erases the
    entire thickness of the baseline without carving an artificial gap through bidirectional flow.
    """
    row_bg = np.percentile(gray, percentile, axis=1, keepdims=True)
    return np.clip(gray.astype(np.int16) - np.round(row_bg).astype(np.int16), 0, 255).astype(np.uint8)


def extract_waveform(img, threshold=THRESHOLD, y_baseline=None):
    """Return Doppler mask, grayscale ROI, and foreground (x,y) pixels in IMAGE coordinates."""
    roi, (x0, y0) = crop(img, "waveform")
    gray = achromatic_gray(roi)
    gray_clean = subtract_horizontal_axis(gray)

    _, mask = cv2.threshold(gray_clean, threshold, 255, cv2.THRESH_BINARY)

    # Remove isolated single-pixel speckles without erasing the thin waveform.
    mask = cv2.morphologyEx(
        mask, cv2.MORPH_OPEN, np.ones((2, 2), dtype=np.uint8)
    )

    ys, xs = np.where(mask > 0)
    waveform_coords = np.column_stack((xs + x0, ys + y0)).astype(np.int32)
    return mask, gray_clean, waveform_coords


def extract_envelope(mask, gray, offset, median_kernel=MEDIAN_KERNEL,
                     max_gap=MAX_INTERPOLATION_GAP):
    """Extract the intensity-weighted average y-position in original-image coordinates.

    Interpolate ONLY missing runs up to `max_gap` columns, bounded on
    BOTH sides by detected waveform pixels. Larger gaps and missing
    columns at the image edges remain NaN (not invented measurements).

    Parameters
    ----------
    mask : (H, W) uint8 binary mask of foreground Doppler pixels
    gray : (H, W) uint8 grayscale ROI matching `mask` dimensions
    offset : (x0, y0) top-left ROI offset in original image coordinates
    median_kernel : int, odd window size for median smoothing (1 to disable)
    max_gap : int, maximum missing column run length to linearly interpolate

    Returns
    -------
    envelope_coords : (W, 2) x,y image coordinates, with NaN for large gaps
    valid : (W,) True where the waveform was actually detected (not filled)
    """
    if mask.shape != gray.shape:
        raise ValueError(f"mask shape {mask.shape} does not match gray shape {gray.shape}")

    x0, y0 = offset
    _, width = mask.shape
    envelope_y = np.full(width, np.nan, dtype=float)

    for x in range(width):
        foreground_y = np.flatnonzero(mask[:, x] > 0)
        if foreground_y.size:
            weights = gray[foreground_y, x].astype(float)
            weight_sum = weights.sum()
            if weight_sum > 0:
                weighted_y = np.dot(foreground_y, weights) / weight_sum
                envelope_y[x] = weighted_y + y0

    valid = np.isfinite(envelope_y)
    if not np.any(valid):
        raise ValueError("No Doppler waveform detected: check ROI and threshold.")

    # Fill only short INTERNAL gaps. Do not extend the first/last observation.
    valid_indices = np.flatnonzero(valid)
    for left, right in zip(valid_indices[:-1], valid_indices[1:]):
        gap_length = right - left - 1
        if 0 < gap_length <= max_gap:
            envelope_y[left + 1:right] = np.linspace(
                envelope_y[left], envelope_y[right], gap_length + 2
            )[1:-1]

    # Optional median smoothing, independently within each continuous run.
    # A median filter must never smooth through a long missing (NaN) gap.
    if median_kernel > 1:
        if median_kernel % 2 != 1:
            raise ValueError("median_kernel must be odd")
        finite = np.isfinite(envelope_y)
        edges = np.diff(np.r_[False, finite, False].astype(int))
        for run_start, run_end in zip(np.flatnonzero(edges == 1),
                                      np.flatnonzero(edges == -1)):
            segment = envelope_y[run_start:run_end]
            pad = median_kernel // 2
            padded = np.pad(segment, pad, mode="edge")
            windows = np.lib.stride_tricks.sliding_window_view(padded, median_kernel)
            envelope_y[run_start:run_end] = np.median(windows, axis=1)

    envelope_x = np.arange(width) + x0
    envelope_coords = np.column_stack((envelope_x, envelope_y))
    return envelope_coords, valid