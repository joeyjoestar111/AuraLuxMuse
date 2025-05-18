import numpy as np
from scipy import linalg

def calculate_statistics(act):
    mu = np.mean(act, axis=0)
    sigma = np.cov(act, rowvar=False)
    return mu, sigma

def calculate_fid_from_features(real_features, fake_features):
    mu_real, sigma_real = calculate_statistics(real_features.detach().cpu().numpy())
    mu_fake, sigma_fake = calculate_statistics(fake_features.detach().cpu().numpy())
    
    diff = mu_real - mu_fake
    covmean = linalg.sqrtm(sigma_real.dot(sigma_fake))
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    fid = diff.dot(diff) + np.trace(sigma_real) + np.trace(sigma_fake) - 2 * np.trace(covmean)
    return fid