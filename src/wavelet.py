"""Causal rolling DWT features and signal reconstruction utilities."""
import numpy as np
import pandas as pd
import pywt


def dwt_decompose(signal, wavelet="db4", level=2):
    """Return multiresolution DWT coefficients for a finite 1-D signal."""
    # pandas rolling-window slices may expose read-only NumPy views. PyWavelets
    # uses writable memory views internally, so always make an owned copy.
    values = np.array(signal, dtype=np.float64, copy=True)
    if values.ndim != 1 or len(values) < 4 or not np.isfinite(values).all():
        raise ValueError("signal must be a finite 1-D array with at least 4 values")
    wave = pywt.Wavelet(wavelet)
    max_level = pywt.dwt_max_level(len(values), wave.dec_len)
    if max_level < 1:
        raise ValueError("signal is too short for the selected wavelet")
    return pywt.wavedec(values, wavelet, level=min(level, max_level), mode="symmetric")


def dwt_reconstruct(coefficients, wavelet="db4", length=None):
    """Reconstruct a signal from DWT coefficients (IDWT via waverec)."""
    reconstructed = pywt.waverec(coefficients, wavelet, mode="symmetric")
    return reconstructed[:length] if length is not None else reconstructed


def wavelet_denoise(signal, wavelet="db4", level=2):
    """Universal soft-threshold DWT denoising; returns original-length signal."""
    values = np.array(signal, dtype=np.float64, copy=True)
    coeffs = dwt_decompose(values, wavelet=wavelet, level=level)
    detail = coeffs[-1]
    sigma = np.median(np.abs(detail - np.median(detail))) / 0.6745
    threshold = sigma * np.sqrt(2.0 * np.log(max(len(values), 2)))
    filtered = [coeffs[0]] + [pywt.threshold(c, threshold, mode="soft") for c in coeffs[1:]]
    return dwt_reconstruct(filtered, wavelet=wavelet, length=len(values))


def rolling_wavelet_features(returns, window=32, wavelet="db4"):
    """Compute trailing-window DWT scale energies and denoised last return."""
    series = pd.Series(returns, dtype=float)
    result = pd.DataFrame(index=series.index)
    result["wavelet_denoised_return"] = np.nan
    result["wavelet_approx_energy"] = np.nan
    result["wavelet_detail_energy"] = np.nan
    for end in range(window - 1, len(series)):
        # Copy the trailing slice before any wavelet operation; pandas may
        # return a read-only view depending on its backing storage.
        sample = np.array(series.iloc[end - window + 1:end + 1], dtype=np.float64, copy=True)
        if not np.isfinite(sample).all():
            continue
        coeffs = dwt_decompose(sample, wavelet=wavelet, level=2)
        denoised = wavelet_denoise(sample, wavelet=wavelet, level=2)
        result.iloc[end, result.columns.get_loc("wavelet_denoised_return")] = denoised[-1]
        result.iloc[end, result.columns.get_loc("wavelet_approx_energy")] = float(np.mean(coeffs[0] ** 2))
        details = np.concatenate([c.ravel() for c in coeffs[1:]])
        result.iloc[end, result.columns.get_loc("wavelet_detail_energy")] = float(np.mean(details ** 2))
    return result
