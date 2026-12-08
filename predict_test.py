import argparse
import glob
import json
import os
import joblib
import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm
from xgboost import XGBRegressor

from build_features_v6 import calibrate_gr_affine, solve_physics_bank
from run_final_cv_suite import (
    PhysicsGatedFTTransformer,
    map_nearest_geology,
    predict_gated,
    smooth_predictions,
)

DEFAULT_TEST_DIR = r"C:\Users\haris\Downloads\Harish\Hackathon\test"
DEFAULT_MODEL_DIR = r"C:\Users\haris\Downloads\Harish\Hackathon\train\artifacts\cv5_models"
DEFAULT_OUT_DIR = r"C:\Users\haris\Downloads\Harish\Hackathon\submission_out"


def build_test_well_features(hw_path, test_dir):
    well_id = os.path.basename(hw_path).split("__")[0]
    tw_path = os.path.join(test_dir, f"{well_id}__typewell.csv")

    hw = pd.read_csv(hw_path)
    hw["orig_row_idx"] = np.arange(len(hw), dtype=np.int64)
    hw = hw.sort_values("MD").reset_index(drop=True)

    if os.path.exists(tw_path):
        tw = pd.read_csv(tw_path).dropna(subset=["GR", "TVT"]).sort_values("TVT")
        tw_tvt = tw["TVT"].to_numpy(dtype=np.float64)
        tw_gr = tw["GR"].to_numpy(dtype=np.float64)
    else:
        tw_tvt = np.array([], dtype=np.float64)
        tw_gr = np.array([], dtype=np.float64)

    tvt_col = "TVT_input" if "TVT_input" in hw.columns else "TVT"
    tvt_in = hw[tvt_col].to_numpy(dtype=np.float64) if tvt_col in hw.columns else np.full(len(hw), np.nan)
    prefix_mask = np.isfinite(tvt_in)
    prefix_indices = np.where(prefix_mask)[0]

    cutoff_idx = int(prefix_indices[-1]) if len(prefix_indices) > 0 else 0
    dx = hw["X"].diff().fillna(0.0).to_numpy(dtype=np.float64)
    dy = hw["Y"].diff().fillna(0.0).to_numpy(dtype=np.float64)
    dz = hw["Z"].diff().fillna(0.0).to_numpy(dtype=np.float64)
    hstep = np.sqrt(dx**2 + dy**2)
    hdist = np.cumsum(hstep)
    ds = np.clip(np.sqrt(dx**2 + dy**2 + dz**2), 1e-6, None)

    z_arr = hw["Z"].to_numpy(dtype=np.float64)
    hw_gr = hw["GR"].to_numpy(dtype=np.float64)
    last_tvt = float(tvt_in[cutoff_idx]) if len(prefix_indices) > 0 else 0.0
    last_z = float(z_arr[cutoff_idx])
    last_h = float(hdist[cutoff_idx])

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
    out["orig_row_idx"] = hw["orig_row_idx"].to_numpy(dtype=np.int64)
    out["MD"] = hw["MD"].astype(np.float32)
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
        out[f"steer_slope_{w}"] = (z_series.diff(w).fillna(0.0) / float(w)).astype(np.float32)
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
        tw_grad = np.zeros(len(hw), dtype=np.float64)
        gr_err = np.full(len(hw), np.nan, dtype=np.float64)

    gr_err_s = pd.Series(gr_err)
    out["gr_err_norm"] = gr_err_s.fillna(0.0).clip(-8.0, 8.0).astype(np.float32)
    out["gr_err_mean_50"] = gr_err_s.rolling(50, min_periods=1).mean().fillna(0.0).clip(-8.0, 8.0).astype(np.float32)
    out["gr_err_mean_200"] = gr_err_s.rolling(200, min_periods=1).mean().fillna(0.0).clip(-8.0, 8.0).astype(np.float32)
    out["gr_err_abs_50"] = gr_err_s.abs().rolling(50, min_periods=1).mean().fillna(0.0).clip(0.0, 8.0).astype(np.float32)
    out["tw_gr_grad"] = np.clip(tw_grad, -15.0, 15.0).astype(np.float32)
    out["grad_err_prod"] = (out["gr_err_mean_50"] * out["tw_gr_grad"]).clip(-50.0, 50.0).astype(np.float32)

    meta_cols = {"WELL_ID", "orig_row_idx", "MD", "TVT_const", "TVT_phys_map", "TVT_phys_post", "is_blind"}
    for col in out.columns:
        if col not in meta_cols:
            out[col] = np.nan_to_num(out[col].to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)

    return out[out["is_blind"] == 1].reset_index(drop=True)


def attach_formation_labels(test_dir, wells, tvt_pred):
    out_geo = np.full(len(wells), "UNKNOWN", dtype=object)
    for wid, idx in pd.Series(np.arange(len(wells))).groupby(wells, sort=False):
        tw_path = os.path.join(test_dir, f"{wid}__typewell.csv")
        if not os.path.exists(tw_path):
            continue
        tw = pd.read_csv(tw_path)
        if "Geology" not in tw.columns or "TVT" not in tw.columns:
            continue
        tw = tw.dropna(subset=["TVT", "Geology"]).sort_values("TVT")
        if len(tw) < 2:
            continue
        pos = idx.to_numpy()
        out_geo[pos] = map_nearest_geology(
            tvt_pred[pos],
            tw["TVT"].to_numpy(dtype=np.float64),
            tw["Geology"].astype(str).to_numpy(),
        )
    return out_geo


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-dir", default=DEFAULT_TEST_DIR)
    parser.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--sample-sub", default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(os.path.join(args.model_dir, "cv5_meta.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)

    hw_files = sorted(glob.glob(os.path.join(args.test_dir, "*__horizontal_well.csv")))
    if not hw_files:
        raise FileNotFoundError(f"No *__horizontal_well.csv files found in {args.test_dir}")

    dfs = Parallel(n_jobs=-1, backend="loky")(
        delayed(build_test_well_features)(p, args.test_dir)
        for p in tqdm(hw_files, desc="Building v6 test features")
    )
    test_df = pd.concat(dfs, ignore_index=True)
    test_df = test_df.sort_values(["WELL_ID", "MD"]).reset_index(drop=True)

    feature_cols = meta["feature_cols"]
    X_raw = np.nan_to_num(test_df[feature_cols].to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    tvt_const = test_df["TVT_const"].to_numpy(dtype=np.float32)
    tvt_post = test_df["TVT_phys_post"].to_numpy(dtype=np.float32)
    phys_delta = np.clip(tvt_post - tvt_const, -120.0, 120.0).astype(np.float32)
    groups = test_df["WELL_ID"].to_numpy()
    rel_md = test_df["rel_MD"].to_numpy(dtype=np.float32)
    gr_mask = test_df["gr_valid_mask"].to_numpy(dtype=np.float32)

    n_folds = int(meta["n_folds"])
    ens_weights = meta["ens_weights"]
    window = int(meta["smooth_window"])
    taper_ft = float(meta["taper_ft"])
    pin = device.type == "cuda"

    ens_res_sum = np.zeros(len(test_df), dtype=np.float64)
    gate_sum = np.zeros(len(test_df), dtype=np.float64)

    for fold in range(n_folds):
        scaler = joblib.load(os.path.join(args.model_dir, f"fold_{fold}_scaler.joblib"))
        X_scaled = np.nan_to_num(np.arcsinh(scaler.transform(X_raw)), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

        loader = DataLoader(
            TensorDataset(torch.from_numpy(X_scaled), torch.from_numpy(phys_delta).view(-1, 1)),
            batch_size=2048,
            shuffle=False,
            pin_memory=pin,
        )
        model = PhysicsGatedFTTransformer(num_continuous=len(feature_cols), **meta["model_kwargs"]).to(device)
        model.load_state_dict(
            torch.load(os.path.join(args.model_dir, f"fold_{fold}_ft_gated.pt"), map_location=device, weights_only=True)
        )
        ft_raw, gates = predict_gated(model, loader, device)
        ft_smooth = smooth_predictions(ft_raw, groups, rel_md, window=window, taper_ft=taper_ft)

        xgb = XGBRegressor()
        xgb.load_model(os.path.join(args.model_dir, f"fold_{fold}_xgb.json"))
        xgb_smooth = smooth_predictions(
            xgb.predict(X_raw).astype(np.float32),
            groups,
            rel_md,
            window=window,
            taper_ft=taper_ft,
        )

        w = float(ens_weights[fold])
        ens_res_sum += w * ft_smooth + (1.0 - w) * xgb_smooth
        gate_sum += gates

    pred_tvt = (tvt_const + (ens_res_sum / n_folds)).astype(np.float32)
    mean_gate = (gate_sum / n_folds).astype(np.float32)
    q_half = np.where(gr_mask > 0.5, meta["q_hat_gr_present"], meta["q_hat_gr_dropout"]).astype(np.float32)
    pred_geo = attach_formation_labels(args.test_dir, groups, pred_tvt)

    ids = [f"{wid}_{idx}" for wid, idx in zip(groups, test_df["orig_row_idx"].to_numpy())]
    detailed_df = pd.DataFrame(
        {
            "id": ids,
            "WELL_ID": groups,
            "MD": test_df["MD"].to_numpy(dtype=np.float32),
            "tvt": pred_tvt,
            "tvt_lo_90": pred_tvt - q_half,
            "tvt_hi_90": pred_tvt + q_half,
            "physics_gate": mean_gate,
            "gr_valid_mask": gr_mask,
            "pred_geology": pred_geo,
        }
    )
    detailed_path = os.path.join(args.out_dir, "test_predictions_detailed.parquet")
    detailed_df.to_parquet(detailed_path, index=False)

    sub_df = detailed_df[["id", "tvt"]].copy()
    if args.sample_sub and os.path.exists(args.sample_sub):
        sample = pd.read_csv(args.sample_sub, usecols=["id"])
        sub_df = sample.merge(sub_df, on="id", how="left")
        missing = int(sub_df["tvt"].isna().sum())
        if missing > 0:
            print(f"Warning: {missing} sample_submission IDs missing predictions; filling with median.")
            sub_df["tvt"] = sub_df["tvt"].fillna(float(np.nanmedian(pred_tvt)))

    sub_path = os.path.join(args.out_dir, "submission.csv")
    sub_df.to_csv(sub_path, index=False)
    print(f"Saved {len(sub_df):,} test predictions across {len(hw_files)} wells to: {sub_path}")
    print(f"Saved uncertainty bounds & formation labels to: {detailed_path}")


if __name__ == "__main__":
    main()