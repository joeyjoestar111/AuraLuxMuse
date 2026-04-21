import numpy as np
from scipy import linalg


def _to_numpy_clean(x):
    """Convert tensor/array to float64 numpy and remove NaN/Inf."""
    if isinstance(x, np.ndarray):
        arr = x
    else:
        arr = x.detach().cpu().numpy()
    arr = arr.astype(np.float64, copy=False)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return arr


def calculate_statistics(act, eps: float = 1e-6):
    """Compute mean and covariance with numerical stabilization."""
    act = _to_numpy_clean(act)
    mu = np.mean(act, axis=0)
    sigma = np.cov(act, rowvar=False)
    sigma = np.nan_to_num(sigma, nan=0.0, posinf=0.0, neginf=0.0)
    # Add small diagonal regularization to ensure positive-definiteness
    d = sigma.shape[0]
    sigma = sigma + eps * np.eye(d, dtype=sigma.dtype)
    return mu, sigma


def _sqrtm_stable(sigma_real, sigma_fake, eps: float = 1e-6):
    """Compute matrix sqrt of product with fallbacks and stabilization."""
    cov_prod = sigma_real.dot(sigma_fake)
    cov_prod = np.nan_to_num(cov_prod, nan=0.0, posinf=0.0, neginf=0.0)
    try:
        covmean = linalg.sqrtm(cov_prod)
    except Exception:
        covmean = None
    # If result is invalid, retry with stronger diagonal loading
    if covmean is None or not np.all(np.isfinite(covmean)):
        d = sigma_real.shape[0]
        I = np.eye(d, dtype=sigma_real.dtype)
        covmean = linalg.sqrtm((sigma_real + eps * I).dot(sigma_fake + eps * I))
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    covmean = np.nan_to_num(covmean, nan=0.0, posinf=0.0, neginf=0.0)
    return covmean


def calculate_fid_from_features(real_features, fake_features):
    """Compute FID from feature matrices with robust numerical handling."""
    # Clean and compute statistics
    mu_real, sigma_real = calculate_statistics(real_features)
    mu_fake, sigma_fake = calculate_statistics(fake_features)

    diff = mu_real - mu_fake
    covmean = _sqrtm_stable(sigma_real, sigma_fake, eps=1e-6)
    fid = float(diff.dot(diff) + np.trace(sigma_real) + np.trace(sigma_fake) - 2.0 * np.trace(covmean))
    return fid