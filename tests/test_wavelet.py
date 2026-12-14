import numpy as np
import pandas as pd
from src.wavelet import dwt_decompose, dwt_reconstruct, wavelet_denoise, rolling_wavelet_features

def test_dwt_idwt_reconstruction():
    signal = np.sin(np.linspace(0, 8 * np.pi, 128)) + 0.1 * np.cos(np.linspace(0, 3 * np.pi, 128))
    coeffs = dwt_decompose(signal, wavelet="db4", level=2)
    rebuilt = dwt_reconstruct(coeffs, wavelet="db4", length=len(signal))
    assert np.allclose(rebuilt, signal, atol=1e-8)

def test_denoising_preserves_length_and_finite_values():
    rng = np.random.default_rng(42)
    clean = np.sin(np.linspace(0, 4 * np.pi, 128))
    noisy = clean + rng.normal(0, 0.2, len(clean))
    denoised = wavelet_denoise(noisy)
    assert len(denoised) == len(noisy)
    assert np.isfinite(denoised).all()

def test_rolling_features_are_trailing_and_finite():
    idx = pd.date_range("2024-01-01", periods=50, freq="B")
    returns = pd.Series(np.linspace(-0.01, 0.01, 50), index=idx)
    result = rolling_wavelet_features(returns, window=32)
    assert result.iloc[:31].isna().all().all()
    assert np.isfinite(result.iloc[31:].to_numpy()).all()
