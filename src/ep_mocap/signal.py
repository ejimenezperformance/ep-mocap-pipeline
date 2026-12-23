"""Stage 3 - signal processing: gap detection, gap filling, low-pass filtering.

- Gaps up to `gap_fill_max_ms` are filled with a cubic spline; longer gaps stay NaN
  (filling them would invent motion).
- 4th-order Butterworth applied forward and backward (zero phase lag).
- Cutoff chosen per trial with Winter's residual analysis (Winter, Biomechanics and
  Motor Control of Human Movement, 4th ed., 2009, ch. 3), within a configured range.
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal import butter, filtfilt


def gaps(x: np.ndarray) -> list[tuple[int, int]]:
    """Interior NaN runs of a 1-D signal as (start, length). Leading/trailing NaN excluded."""
    isn = np.isnan(x)
    if isn.all() or not isn.any():
        return []
    valid = np.flatnonzero(~isn)
    out, i = [], valid[0]
    while i <= valid[-1]:
        if isn[i]:
            j = i
            while isn[j]:
                j += 1
            out.append((i, j - i))
            i = j
        else:
            i += 1
    return out


def longest_gap(x: np.ndarray) -> int:
    g = gaps(x)
    return max((n for _, n in g), default=0)


def fill_gaps(x: np.ndarray, max_frames: int) -> np.ndarray:
    y = x.copy()
    ok = ~np.isnan(x)
    if ok.sum() < 4:
        return y
    cs = CubicSpline(np.flatnonzero(ok), x[ok])
    for s, n in gaps(x):
        if n <= max_frames:
            idx = np.arange(s, s + n)
            y[idx] = cs(idx)
    return y


def _segments(x: np.ndarray):
    ok = ~np.isnan(x)
    edges = np.flatnonzero(np.diff(np.r_[0, ok.astype(int), 0]))
    return list(zip(edges[0::2], edges[1::2]))


def lowpass(x: np.ndarray, fc: float, fs: float, order: int = 4) -> np.ndarray:
    """Zero-lag Butterworth on each contiguous non-NaN segment long enough to filter."""
    # A 2nd-order filter run forward and backward = 4th order, zero lag. The double pass
    # lowers the -3 dB point, so the design cutoff is corrected by 0.802 (Winter 2009).
    n = max(1, order // 2)
    wn = min(0.99, (fc / 0.802) / (fs / 2))
    b, a = butter(n, wn)
    y = x.copy()
    pad = 3 * max(len(a), len(b))
    for s, e in _segments(x):
        if e - s > pad:
            y[s:e] = filtfilt(b, a, x[s:e])
    return y


def residual_cutoff(x: np.ndarray, fs: float, lo: float = 4, hi: float = 30, order: int = 4) -> float:
    """Winter residual analysis: the cutoff where the residual meets the noise line
    fitted to the high-frequency (linear) part of the residual curve."""
    x = x[~np.isnan(x)]
    if len(x) < 60:
        return float("nan")
    hi = min(hi, 0.45 * fs)
    fcs = np.arange(1.0, 0.45 * fs, 1.0)
    r = np.array([np.sqrt(np.mean((x - lowpass(x, f, fs, order)) ** 2)) for f in fcs])
    tail = fcs >= 0.6 * fcs[-1]
    slope, intercept = np.polyfit(fcs[tail], r[tail], 1)
    above = np.flatnonzero(r <= intercept)
    fc = fcs[above[0]] if len(above) else hi
    return float(np.clip(fc, lo, hi))


def process_marker(xyz: np.ndarray, fs: float, fc: float, max_gap_frames: int, order: int = 4) -> np.ndarray:
    out = np.empty_like(xyz)
    for k in range(3):
        out[:, k] = lowpass(fill_gaps(xyz[:, k], max_gap_frames), fc, fs, order)
    return out
