import glob
import os
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from tqdm import tqdm

DATA_DIR = r"C:\Users\haris\Downloads\Harish\Hackathon\train"
OUTPUT_PATH = os.path.join(DATA_DIR, "MASTER_features_v6.parquet")


def calibrate_gr_affine(hw_gr, tvt_in, prefix_mask, tw_tvt, tw_gr):
    pre_valid = prefix_mask & np.isfinite(hw_gr) & np.isfinite(tvt_in)
    if pre_valid.sum() >= 15 and len(tw_tvt) >= 10:
        tw_at_pre = np.interp(tvt_in[pre_valid], tw_tvt, tw_gr)
        if float(np.std(tw_at_pre)) > 1e-3:
            A = np.vstack([tw_at_pre, np.ones(len(tw_at_pre))]).T
            a_cal, b_cal = np.linalg.lstsq(A, hw_gr[pre_valid], rcond=None)[0]
            a_cal = float(np.clip(a_cal, 0.3, 2.5))
            b_cal = float(np.clip(b_cal, -60.0, 60.0))
            res = hw_gr[pre_valid] - (a_cal * tw_at_pre + b_cal)
            sigma = float(np.clip(np.std(res), 5.0, 40.0))
            return a_cal, b_cal, sigma
    all_valid = np.isfinite(hw_gr)
    sigma = float(np.clip(np.std(hw_gr[all_valid]), 5.0, 40.0)) if all_valid.sum() > 5 else 15.0
    return 1.0, 0.0, sigma


def solve_physics_bank(hdist, z_arr, hw_gr, cutoff_idx, last_tvt, tw_tvt, tw_gr_cal, sigma_gr):
    n = len(z_arr)
    tvt_map = np.full(n, last_tvt, dtype=np.float32)
    tvt_post = np.full(n, last_tvt, dtype=np.float32)
    u_std_full = np.zeros(n, dtype=np.float32)

    blind_idx = np.arange(cutoff_idx + 1, n)
    if len(blind_idx) < 5 or len(tw_tvt) < 10:
        return tvt_map, tvt_post, u_std_full, 0.0, 0.0, 0.0, 1.0

    u_ps = last_tvt + z_arr[cutoff_idx]
    t_k = (hdist[blind_idx] - hdist[cutoff_idx]) / 1000.0
    z_b = z_arr[blind_idx]
    gr_b = hw_gr[blind_idx]
    valid_b = np.isfinite(gr_b)

    t_end = max(float(t_k[-1]), 0.1)
    r_flat = float(np.clip((z_b[-1] - z_arr[cutoff_idx]) / t_end, -80.0, 80.0))

    sub = np.arange(0, len(blind_idx), 5)
    t_sub, z_sub, gr_sub, v_sub = t_k[sub], z_b[sub], gr_b[sub], valid_b[sub]

    if v_sub.sum() < 10:
        tvt_fb = (u_ps + r_flat * t_k - z_b).astype(np.float32)
        tvt_map[blind_idx] = tvt_fb
        tvt_post[blind_idx] = tvt_fb
        u_std_full[blind_idx] = (15.0 * np.minimum(t_k, 4.0) / 4.0).astype(np.float32)
        return tvt_map, tvt_post, u_std_full, r_flat, 0.0, 0.0, 1.0

    r_grid = r_flat + np.linspace(-40.0, 40.0, 41)
    a_grid = np.linspace(-12.0, 12.0, 13)
    R, A_curv = np.meshgrid(r_grid, a_grid, indexing="ij")
    R_flat, A_flat = R.ravel(), A_curv.ravel()

    u_cand = u_ps + R_flat[:, None] * t_sub[None, :] + 0.5 * A_flat[:, None] * (t_sub[None, :] ** 2)
    tvt_cand = u_cand - z_sub[None, :]

    pred_gr = np.interp(tvt_cand[:, v_sub], tw_tvt, tw_gr_cal)
    err = (gr_sub[None, v_sub] - pred_gr) / sigma_gr
    nll_mean = np.mean(np.log1p(0.5 * (err ** 2)), axis=1)

    g_obs = gr_sub[v_sub]
    g_obs_c = g_obs - g_obs.mean()
    g_obs_norm = float(np.sqrt(np.sum(g_obs_c ** 2))) + 1e-6
    pred_c = pred_gr - pred_gr.mean(axis=1, keepdims=True)
    pred_norm = np.sqrt(np.sum(pred_c ** 2, axis=1)) + 1e-6
    corr = np.sum(pred_c * g_obs_c[None, :], axis=1) / (pred_norm * g_obs_norm)

    oob_lo = np.maximum(0.0, (tw_tvt[0] - 25.0) - tvt_cand).mean(axis=1)
    oob_hi = np.maximum(0.0, tvt_cand - (tw_tvt[-1] + 25.0)).mean(axis=1)
    oob_pen = oob_lo + oob_hi

    score = (
        nll_mean
        - 0.25 * corr
        + 0.02 * ((R_flat - r_flat) / 25.0) ** 2
        + 0.01 * (A_flat / 10.0) ** 2
        + 0.05 * oob_pen
    )

    best_idx = int(np.argmin(score))
    r_map = float(R_flat[best_idx])
    a_map = float(A_flat[best_idx])
    best_corr = float(corr[best_idx])
    best_nll = float(nll_mean[best_idx])

    tvt_map[blind_idx] = (u_ps + r_map * t_k + 0.5 * a_map * (t_k ** 2) - z_b).astype(np.float32)

    lw = -(score - score.min()) / 0.02
    w = np.exp(np.clip(lw, -50.0, 0.0))
    w /= w.sum()
    top = w > 1e-4
    wt = w[top] / w[top].sum()
    u_all = u_ps + R_flat[top, None] * t_k[None, :] + 0.5 * A_flat[top, None] * (t_k[None, :] ** 2)
    u_post = np.sum(wt[:, None] * u_all, axis=0)
    u_std = np.sqrt(np.sum(wt[:, None] * ((u_all - u_post[None, :]) ** 2), axis=0))

    tvt_post[blind_idx] = (u_post - z_b).astype(np.float32)
    u_std_full[blind_idx] = u_std.astype(np.float32)

    return tvt_map, tvt_post, u_std_full, r_map, a_map, best_corr, best_nll


def process_single_well(hw_path):
    well_id = os.path.basename(hw_path).split("__")[0]
    tw_path = os.path.join(DATA_DIR, f"{well_id}__typewell.csv")
    if not os.path.exists(tw_path):
        return None

    hw = pd.read_csv(hw_path).sort_values("MD").reset_index(drop=True)
    tw = pd.read_csv(tw_path).dropna(subset=["GR", "TVT"]).sort_values("TVT")

    prefix_mask = hw["TVT_input"].notna().to_numpy()
    prefix_indices = np.where(prefix_mask)[0]
    if len(prefix_indices) < 10:
        return None

    cutoff_idx = int(prefix_indices[-1])
    dx = hw["X"].diff().fillna(0.0).to_numpy(dtype=np.float64)
    dy = hw["Y"].diff().fillna(0.0).to_numpy(dtype=np.float64)
    dz = hw["Z"].diff().fillna(0.0).to_numpy(dtype=np.float64)
    hstep = np.sqrt(dx**2 + dy**2)
    hdist = np.cumsum(hstep)
    ds = np.clip(np.sqrt(dx**2 + dy**2 + dz**2), 1e-6, None)

    z_arr = hw["Z"].to_numpy(dtype=np.float64)
    tvt_in = hw["TVT_input"].to_numpy(dtype=np.float64)
    hw_gr = hw["GR"].to_numpy(dtype=np.float64)
    last_tvt = float(tvt_in[cutoff_idx])
    last_z = float(z_arr[cutoff_idx])
    last_h = float(hdist[cutoff_idx])

    tw_tvt = tw["TVT"].to_numpy(dtype=np.float64)
    tw_gr = tw["GR"].to_numpy(dtype=np.float64)
    a_cal, b_cal, sigma_gr = calibrate_gr_affine(hw_gr, tvt_in, prefix_mask, tw_tvt, tw_gr)
    tw_gr_cal = a_cal * tw_gr + b_cal

    tvt_map, tvt_post, u_std, r_map, a_map, best_corr, best_nll = solve_physics_bank(
        hdist, z_arr, hw_gr, cutoff_idx, last_tvt, tw_tvt, tw_gr_cal, sigma_gr
    )

    rel_h = hdist - last_h
    rel_z = z_arr - last_z
    rel_md = hw["MD"].to_numpy(dtype=np.float64) - float(hw.loc[cutoff_idx, "MD"])

    out = pd.DataFrame(index=hw.index)
    out["WELL_ID"] = well_id
    out["MD"] = hw["MD"].astype(np.float32)
    out["TVT"] = hw["TVT"].astype(np.float32) if "TVT" in hw.columns else np.nan
    out["TVT_const"] = np.float32(last_tvt)
    out["TVT_phys_map"] = tvt_map
    out["TVT_phys_post"] = tvt_post
    out["is_blind"] = (~prefix_mask).astype(np.int8)

    out["rel_MD"] = rel_md.astype(np.float32)
    out["rel_H"] = rel_h.astype(np.float32)
    out["rel_H_log"] = np.log1p(np.maximum(rel_h, 0.0)).astype(np.float32)
    out["rel_Z"] = rel_z.astype(np.float32)
    out["phys_minus_const"] = (tvt_post - last_tvt).astype(np.float32)
    out["map_minus_post"] = (tvt_map - tvt_post).astype(np.float32)
    out["phys_std"] = u_std
    out["r_map"] = np.float32(r_map)
    out["a_map"] = np.float32(a_map)
    out["best_corr"] = np.float32(best_corr)
    out["best_nll"] = np.float32(best_nll)
    out["a_cal"] = np.float32(a_cal)
    out["b_cal"] = np.float32(b_cal)
    out["sigma_gr"] = np.float32(sigma_gr)

    inc_deg = np.degrees(np.arccos(np.clip(-dz / ds, -1.0, 1.0)))
    azi_rad = np.arctan2(dx, dy)
    out["inclination_deg"] = inc_deg.astype(np.float32)
    out["sin_azi"] = np.sin(azi_rad).astype(np.float32)
    out["cos_azi"] = np.cos(azi_rad).astype(np.float32)

    z_series = pd.Series(z_arr)
    inc_series = pd.Series(inc_deg)
    for w in (30, 100, 300):
        steer_slope = z_series.diff(w).fillna(0.0) / float(w)
        out[f"steer_slope_{w}"] = steer_slope.astype(np.float32)
        out[f"inc_delta_{w}"] = inc_series.diff(w).fillna(0.0).astype(np.float32)

    gr_valid = np.isfinite(hw_gr).astype(np.float32)
    out["gr_valid_mask"] = gr_valid
    out["gr_cov_50"] = pd.Series(gr_valid).rolling(50, min_periods=1).mean().astype(np.float32)
    out["gr_cov_200"] = pd.Series(gr_valid).rolling(200, min_periods=1).mean().astype(np.float32)

    if len(tw_tvt) >= 10:
        exp_gr_post = np.interp(tvt_post, tw_tvt, tw_gr_cal)
        exp_gr_plus = np.interp(tvt_post + 4.0, tw_tvt, tw_gr_cal)
        exp_gr_minus = np.interp(tvt_post - 4.0, tw_tvt, tw_gr_cal)
        tw_grad = (exp_gr_plus - exp_gr_minus) / 8.0
        gr_err = np.where(gr_valid > 0.5, (hw_gr - exp_gr_post) / sigma_gr, np.nan)
    else:
        exp_gr_post = np.zeros(len(hw), dtype=np.float64)
        tw_grad = np.zeros(len(hw), dtype=np.float64)
        gr_err = np.full(len(hw), np.nan, dtype=np.float64)

    gr_err_s = pd.Series(gr_err)
    out["gr_err_norm"] = gr_err_s.fillna(0.0).clip(-8.0, 8.0).astype(np.float32)
    out["gr_err_mean_50"] = gr_err_s.rolling(50, min_periods=1).mean().fillna(0.0).clip(-8.0, 8.0).astype(np.float32)
    out["gr_err_mean_200"] = gr_err_s.rolling(200, min_periods=1).mean().fillna(0.0).clip(-8.0, 8.0).astype(np.float32)
    out["gr_err_abs_50"] = gr_err_s.abs().rolling(50, min_periods=1).mean().fillna(0.0).clip(0.0, 8.0).astype(np.float32)
    out["tw_gr_grad"] = np.clip(tw_grad, -15.0, 15.0).astype(np.float32)
    out["grad_err_prod"] = (out["gr_err_mean_50"] * out["tw_gr_grad"]).clip(-50.0, 50.0).astype(np.float32)

    meta_cols = {"WELL_ID", "MD", "TVT", "TVT_const", "TVT_phys_map", "TVT_phys_post", "is_blind"}
    for col in out.columns:
        if col not in meta_cols:
            out[col] = np.nan_to_num(out[col].to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)

    return out


def main():
    hw_files = sorted(glob.glob(os.path.join(DATA_DIR, "*__horizontal_well.csv")))
    results = Parallel(n_jobs=-1, backend="loky")(
        delayed(process_single_well)(p) for p in tqdm(hw_files, desc="Building v6 physics features")
    )
    valid_dfs = [r for r in results if r is not None]
    master_df = pd.concat(valid_dfs, ignore_index=True)
    master_df.to_parquet(OUTPUT_PATH, index=False)
    print(f"Saved {len(master_df):,} rows across {len(valid_dfs)} wells to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()