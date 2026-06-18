import numpy as np


def subtract_background(spectra, bg_roi=(0, 500), zero_bg=True):
    """
    Subtract a per-shot scalar background from spectra.

    spectra shape: (shots, pixels)
    """
    spectra = np.asarray(spectra, dtype=np.float64).copy()
    lo, hi = bg_roi
    bg = np.nanmean(spectra[:, lo:hi], axis=1, keepdims=True)
    corrected = spectra - bg
    if zero_bg:
        corrected[:, lo:hi] = 0.0
    return corrected, bg[:, 0]


def finite_shot_mask(*arrays):
    mask = None
    for arr in arrays:
        arr = np.asarray(arr)
        this = np.all(np.isfinite(arr), axis=1)
        mask = this if mask is None else (mask & this)
    return mask


def train_validation_split(n_shots, train_fraction=0.75, random_state=7, mask=None):
    rng = np.random.default_rng(random_state)
    if mask is None:
        valid = np.ones(n_shots, dtype=bool)
    else:
        valid = np.asarray(mask, dtype=bool)
    idx = np.flatnonzero(valid)
    if idx.size < 4:
        raise ValueError("Need at least 4 valid shots for a stable train/validation split.")
    rng.shuffle(idx)
    n_train = int(np.floor(train_fraction * idx.size))
    n_train = min(max(n_train, 2), idx.size - 1)

    train = np.zeros(n_shots, dtype=bool)
    val = np.zeros(n_shots, dtype=bool)
    train[idx[:n_train]] = True
    val[idx[n_train:]] = True
    return train, val


def center_by_training(x, y, train_mask):
    """
    Compute means on training shots only, then center all shots with those means.
    """
    x_mean = np.nanmean(x[train_mask], axis=0)
    y_mean = np.nanmean(y[train_mask], axis=0)
    x_centered = np.nan_to_num(x - x_mean[None, :], nan=0.0, posinf=0.0, neginf=0.0)
    y_centered = np.nan_to_num(y - y_mean[None, :], nan=0.0, posinf=0.0, neginf=0.0)
    return x_centered, y_centered, x_mean, y_mean


def covariance_matrices(x_centered, y_centered, shot_mask):
    """
    Covariances for x/ref and y/signal, using selected shots.

    H maps x -> y:
        y_centered ~= x_centered @ H.T
        H = Cov(y, x) @ inv(Cov(x, x))
    """
    x = np.asarray(x_centered[shot_mask], dtype=np.float64)
    y = np.asarray(y_centered[shot_mask], dtype=np.float64)
    n = x.shape[0]
    if n < 2:
        raise ValueError("Need at least two shots to compute covariance.")
    denom = n - 1
    cov_yx = (y.T @ x) / denom
    cov_xx = (x.T @ x) / denom
    cov_yy = (y.T @ y) / denom
    return cov_yx, cov_xx, cov_yy


def shrink_covariance(cov, shrinkage=0.0):
    """
    Shrink a covariance matrix toward its diagonal.

    shrinkage=0 keeps the full covariance.
    shrinkage=1 keeps only the diagonal variance.

    This is useful when off-diagonal covariance is noisy because the number of
    shots is not much larger than the number of VLS pixels.
    """
    shrinkage = float(shrinkage)
    if shrinkage < 0 or shrinkage > 1:
        raise ValueError("shrinkage must be between 0 and 1.")
    if shrinkage == 0:
        return cov
    diag = np.diag(np.diag(cov))
    return (1.0 - shrinkage) * cov + shrinkage * diag


def solve_h_from_covariance(
    cov_yx,
    cov_xx,
    cov_yy=None,
    lambda_ridge=0.0,
    scale="trace",
    rcond=1e-10,
    cov_shrinkage=0.0,
    normalization="correlation",
    response_model="full",
):
    """
    Ridge covariance solve.

    response_model="diagonal":
        Fit only H[i, i]. Use this when the instrument response is physically
        pixel-local and off-diagonal elements are mostly noise.

    response_model="full":
        Fit the full dense H matrix.

    normalization="none":
        H_lambda = Cov(y, x) @ pinv(Cov(x, x) + ridge * I)

    normalization="correlation":
        Solve in correlation space, then transform back to physical units.
        This regularizes all pixels on equal variance footing:

            Hn = Corr(y, x) @ pinv(Corr(x, x) + lambda * I)
            H = diag(std_y) @ Hn @ diag(1 / std_x)

        This is usually more robust than raw Frobenius/ridge when some VLS
        pixels have much larger variance than others.
    """
    cov_xx_fit = shrink_covariance(cov_xx, shrinkage=cov_shrinkage)
    if response_model not in ("diagonal", "full"):
        raise ValueError("response_model must be 'diagonal' or 'full'.")

    if normalization == "correlation":
        if cov_yy is None:
            raise ValueError("cov_yy is required when normalization='correlation'.")

        var_x = np.diag(cov_xx_fit).copy()
        var_y = np.diag(cov_yy).copy()
        good_x = np.isfinite(var_x) & (var_x > 0)
        good_y = np.isfinite(var_y) & (var_y > 0)
        floor_x = np.nanmedian(var_x[good_x]) * 1e-9 if np.any(good_x) else 1.0
        floor_y = np.nanmedian(var_y[good_y]) * 1e-9 if np.any(good_y) else 1.0
        if not np.isfinite(floor_x) or floor_x <= 0:
            floor_x = 1.0
        if not np.isfinite(floor_y) or floor_y <= 0:
            floor_y = 1.0

        std_x = np.sqrt(np.clip(var_x, floor_x, None))
        std_y = np.sqrt(np.clip(var_y, floor_y, None))
        corr_xx = cov_xx_fit / np.outer(std_x, std_x)
        corr_yx = cov_yx / np.outer(std_y, std_x)

        ridge = float(lambda_ridge)
        if response_model == "diagonal":
            denom = np.diag(corr_xx) + ridge
            denom = np.where(np.abs(denom) > 0, denom, np.nan)
            h_diag_normalized = np.diag(corr_yx) / denom
            h_diag = h_diag_normalized * std_y / std_x
            H = np.diag(np.nan_to_num(h_diag, nan=0.0, posinf=0.0, neginf=0.0))
            singular_values = np.abs(denom)
            finite_sv = singular_values[np.isfinite(singular_values) & (singular_values > 0)]
            condition_number = np.nanmax(finite_sv) / np.nanmin(finite_sv) if finite_sv.size else np.inf
            effective_rank = int(np.count_nonzero(finite_sv > rcond * np.nanmax(finite_sv))) if finite_sv.size else 0
        else:
            regularized = corr_xx + ridge * np.eye(corr_xx.shape[0], dtype=corr_xx.dtype)
            singular_values = np.linalg.svd(regularized, compute_uv=False)
            condition_number = singular_values[0] / singular_values[-1] if singular_values[-1] > 0 else np.inf
            effective_rank = int(np.count_nonzero(singular_values > rcond * singular_values[0]))
            H_normalized = corr_yx @ np.linalg.pinv(regularized, rcond=rcond)
            H = (std_y[:, None] * H_normalized) / std_x[None, :]
        cov_scale = 1.0
    elif normalization == "none":
        if scale == "trace":
            cov_scale = np.nanmean(np.diag(cov_xx_fit))
        elif scale == "median_diag":
            diag = np.diag(cov_xx_fit)
            cov_scale = np.nanmedian(diag[np.isfinite(diag) & (diag > 0)])
        elif np.isscalar(scale):
            cov_scale = float(scale)
        else:
            raise ValueError("scale must be 'trace', 'median_diag', or a scalar.")
        if not np.isfinite(cov_scale) or cov_scale <= 0:
            cov_scale = 1.0

        ridge = lambda_ridge * cov_scale
        if response_model == "diagonal":
            denom = np.diag(cov_xx_fit) + ridge
            denom = np.where(np.abs(denom) > 0, denom, np.nan)
            h_diag = np.diag(cov_yx) / denom
            H = np.diag(np.nan_to_num(h_diag, nan=0.0, posinf=0.0, neginf=0.0))
            singular_values = np.abs(denom)
            finite_sv = singular_values[np.isfinite(singular_values) & (singular_values > 0)]
            condition_number = np.nanmax(finite_sv) / np.nanmin(finite_sv) if finite_sv.size else np.inf
            effective_rank = int(np.count_nonzero(finite_sv > rcond * np.nanmax(finite_sv))) if finite_sv.size else 0
        else:
            regularized = cov_xx_fit + ridge * np.eye(cov_xx_fit.shape[0], dtype=cov_xx_fit.dtype)
            singular_values = np.linalg.svd(regularized, compute_uv=False)
            condition_number = singular_values[0] / singular_values[-1] if singular_values[-1] > 0 else np.inf
            effective_rank = int(np.count_nonzero(singular_values > rcond * singular_values[0]))
            H = cov_yx @ np.linalg.pinv(regularized, rcond=rcond)
    else:
        raise ValueError("normalization must be 'correlation' or 'none'.")

    return {
        "H": H,
        "ridge": ridge,
        "cov_scale": cov_scale,
        "cov_shrinkage": cov_shrinkage,
        "normalization": normalization,
        "response_model": response_model,
        "singular_values": singular_values,
        "condition_number": condition_number,
        "effective_rank": effective_rank,
    }


def predict_centered(x_centered, H):
    return x_centered @ H.T


def score_prediction(y_centered, y_pred_centered, shot_mask):
    y = y_centered[shot_mask]
    yp = y_pred_centered[shot_mask]
    residual = y - yp
    mse = np.nanmean(residual**2)
    var = np.nanvar(y)
    r2 = 1.0 - mse / var if np.isfinite(var) and var > 0 else np.nan
    return {
        "n": int(np.count_nonzero(shot_mask)),
        "mse": mse,
        "r2": r2,
        "mean_y": np.nanmean(y, axis=0),
        "mean_pred": np.nanmean(yp, axis=0),
        "mean_residual": np.nanmean(residual, axis=0),
    }


def fit_spook_h(
    x,
    y,
    train_mask,
    validation_mask=None,
    lambda_ridge=1.0,
    rcond=1e-10,
    scale="trace",
    cov_shrinkage=0.0,
    normalization="correlation",
    response_model="full",
):
    """
    Fit one chosen H hyperparameter value.

    x: reference spectra, shape (shots, pixels)
    y: signal spectra, shape (shots, pixels)

    The training mean and covariance are computed only from train_mask. If a
    validation_mask is supplied, it is scored but never used to build H.
    """
    x_centered, y_centered, x_mean, y_mean = center_by_training(x, y, train_mask)
    cov_yx, cov_xx, cov_yy = covariance_matrices(x_centered, y_centered, train_mask)
    solved = solve_h_from_covariance(
        cov_yx,
        cov_xx,
        cov_yy=cov_yy,
        lambda_ridge=lambda_ridge,
        scale=scale,
        rcond=rcond,
        cov_shrinkage=cov_shrinkage,
        normalization=normalization,
        response_model=response_model,
    )
    y_pred_centered = predict_centered(x_centered, solved["H"])
    result = {
        "lambda": lambda_ridge,
        "x_centered": x_centered,
        "y_centered": y_centered,
        "x_mean": x_mean,
        "y_mean": y_mean,
        "cov_yx": cov_yx,
        "cov_xx": cov_xx,
        "cov_yy": cov_yy,
        "y_pred_centered": y_pred_centered,
        "train": score_prediction(y_centered, y_pred_centered, train_mask),
        **solved,
    }
    if validation_mask is not None:
        result["validation"] = score_prediction(y_centered, y_pred_centered, validation_mask)
    return result


def lambda_sweep_covariance(
    x,
    y,
    lambdas,
    train_mask,
    validation_mask,
    rcond=1e-10,
    scale="trace",
    cov_shrinkage=0.0,
    normalization="correlation",
    response_model="full",
):
    """
    Sweep lambda using covariance matrices computed only on training shots.
    Validation only scores predictions; it does not enter H.
    """
    x_centered, y_centered, x_mean, y_mean = center_by_training(x, y, train_mask)
    cov_yx, cov_xx, cov_yy = covariance_matrices(x_centered, y_centered, train_mask)

    results = []
    for lam in lambdas:
        solved = solve_h_from_covariance(
            cov_yx,
            cov_xx,
            cov_yy=cov_yy,
            lambda_ridge=lam,
            scale=scale,
            rcond=rcond,
            cov_shrinkage=cov_shrinkage,
            normalization=normalization,
            response_model=response_model,
        )
        y_pred = predict_centered(x_centered, solved["H"])
        train_score = score_prediction(y_centered, y_pred, train_mask)
        validation_score = score_prediction(y_centered, y_pred, validation_mask)
        results.append(
            {
                "lambda": lam,
                "H": solved["H"],
                "ridge": solved["ridge"],
                "cov_scale": solved["cov_scale"],
                "cov_shrinkage": solved["cov_shrinkage"],
                "normalization": solved["normalization"],
                "response_model": solved["response_model"],
                "singular_values": solved["singular_values"],
                "condition_number": solved["condition_number"],
                "effective_rank": solved["effective_rank"],
                "train": train_score,
                "validation": validation_score,
            }
        )

    return {
        "x_centered": x_centered,
        "y_centered": y_centered,
        "x_mean": x_mean,
        "y_mean": y_mean,
        "cov_yx": cov_yx,
        "cov_xx": cov_xx,
        "cov_yy": cov_yy,
        "results": results,
    }


def od_from_measured_and_reference(sample, reference, floor_percentile=1):
    """
    Final OD from the slide formula:

        OD_j(E) = -ln(A_sample(E) / A_reference_predicted(E))

    Here reference is usually mu_trans + H_lambda @ delta_ref_j.
    But it can also be A_ref_0 shot by shot
    """
    sample = np.asarray(sample, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    positive = np.concatenate(
        [
            sample[np.isfinite(sample) & (sample > 0)],
            reference[np.isfinite(reference) & (reference > 0)],
        ]
    )
    floor = np.nanpercentile(positive, floor_percentile) * 1e-3 if positive.size else 1e-12
    if not np.isfinite(floor) or floor <= 0:
        floor = 1e-12
    return -np.log(np.clip(sample, floor, None) / np.clip(reference, floor, None))
