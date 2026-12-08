import argparse
import json
import os
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import RobustScaler
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm
from xgboost import XGBRegressor

DEFAULT_DATA_DIR = r"C:\Users\haris\Downloads\Harish\Hackathon\train"
EXCLUDE_COLS = {"WELL_ID", "MD", "TVT", "TVT_const", "TVT_phys_map", "TVT_phys_post", "is_blind"}
MODEL_KWARGS = {
    "d_token": 32,
    "n_heads": 4,
    "num_layers": 2,
    "dropout": 0.30,
    "token_dropout": 0.15,
    "input_noise": 0.08,
}


class FeatureTokenizer(nn.Module):
    def __init__(self, num_continuous, d_token):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_continuous, d_token))
        self.bias = nn.Parameter(torch.zeros(num_continuous, d_token))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, x):
        return x.unsqueeze(-1) * self.weight + self.bias


class PhysicsGatedFTTransformer(nn.Module):
    def __init__(
        self,
        num_continuous,
        d_token=32,
        n_heads=4,
        num_layers=2,
        dropout=0.30,
        token_dropout=0.15,
        input_noise=0.08,
    ):
        super().__init__()
        self.token_dropout = token_dropout
        self.input_noise = input_noise
        self.tokenizer = FeatureTokenizer(num_continuous, d_token)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_token))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_token,
            nhead=n_heads,
            dim_feedforward=d_token * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            enable_nested_tensor=False,
        )
        self.norm = nn.LayerNorm(d_token)
        self.gate_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_token, 1),
        )
        self.res_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.GELU(),
            nn.Linear(d_token, 1),
        )

    def forward(self, x, phys_delta):
        if self.training and self.input_noise > 0.0:
            x = x + torch.randn_like(x) * self.input_noise
        tokens = self.tokenizer(x)
        if self.training and self.token_dropout > 0.0:
            keep = (torch.rand(x.size(0), x.size(1), 1, device=x.device) > self.token_dropout).float()
            tokens = tokens * keep / (1.0 - self.token_dropout)
        cls_tokens = self.cls_token.expand(x.size(0), -1, -1)
        encoded = self.transformer(torch.cat((cls_tokens, tokens), dim=1))
        h = self.norm(encoded[:, 0, :])
        gate = torch.sigmoid(self.gate_head(h))
        res = self.res_head(h)
        return gate * phys_delta + res, gate


def smooth_predictions(pred_res, wells, rel_md, window=75, taper_ft=150.0):
    smooth_res = (
        pd.Series(pred_res)
        .groupby(wells, sort=False)
        .transform(lambda s: s.rolling(window, min_periods=1).mean())
        .to_numpy(dtype=np.float32)
    )
    taper = np.clip(rel_md / taper_ft, 0.0, 1.0).astype(np.float32)
    return smooth_res * taper


def predict_gated(model, loader, device):
    model.eval()
    preds, gates = [], []
    with torch.no_grad():
        for bx, bp in loader:
            out, g = model(bx.to(device, non_blocking=True), bp.to(device, non_blocking=True))
            preds.append(out.cpu().numpy().ravel())
            gates.append(g.cpu().numpy().ravel())
    return np.concatenate(preds).astype(np.float32), np.concatenate(gates).astype(np.float32)


def train_ft_fold(
    X_train,
    p_train,
    y_train,
    X_val,
    p_val,
    tvt_const_val,
    tvt_true_val,
    wells_val,
    rel_md_val,
    device,
    seed,
    epochs=15,
    patience=4,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    pin = device.type == "cuda"

    train_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(X_train),
            torch.from_numpy(p_train).view(-1, 1),
            torch.from_numpy(y_train).view(-1, 1),
        ),
        batch_size=1024,
        shuffle=True,
        pin_memory=pin,
    )
    val_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(X_val),
            torch.from_numpy(p_val).view(-1, 1),
        ),
        batch_size=2048,
        shuffle=False,
        pin_memory=pin,
    )

    model = PhysicsGatedFTTransformer(num_continuous=X_train.shape[1], **MODEL_KWARGS).to(device)
    criterion = nn.MSELoss()
    optimizer = optim.AdamW(model.parameters(), lr=3e-4, weight_decay=5e-2)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_rmse = float("inf")
    best_smooth = None
    best_gates = None
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    wait = 0

    for _ in range(1, epochs + 1):
        model.train()
        for bx, bp, by in train_loader:
            bx = bx.to(device, non_blocking=True)
            bp = bp.to(device, non_blocking=True)
            by = by.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            preds, _ = model(bx, bp)
            loss = criterion(preds, by)
            if not torch.isfinite(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

        raw_res, gates = predict_gated(model, val_loader, device)
        smooth_res = smooth_predictions(raw_res, wells_val, rel_md_val)
        rmse = float(np.sqrt(mean_squared_error(tvt_true_val, tvt_const_val + smooth_res)))

        if np.isfinite(rmse) and rmse < best_rmse:
            best_rmse = rmse
            best_smooth = smooth_res
            best_gates = gates
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    return best_smooth, best_gates, best_rmse, best_state


def compute_conformal_qhat(abs_err, mask, alpha=0.10):
    vals = abs_err[mask]
    n_cal = len(vals)
    if n_cal == 0:
        return 0.0
    q_level = min(1.0, np.ceil((n_cal + 1) * (1.0 - alpha)) / n_cal)
    return float(np.quantile(vals, q_level))


def evaluate_stratified_conformal(y_true, y_pred, fold_ids, gr_mask, alpha=0.10):
    abs_err = np.abs(y_true - y_pred)
    records = []
    for label, cond in [
        ("GR_Present", gr_mask > 0.5),
        ("GR_Dropout", gr_mask <= 0.5),
        ("Overall", np.ones_like(gr_mask, dtype=bool)),
    ]:
        cov_list, width_list = [], []
        for f in range(5):
            cal_mask = (fold_ids != f) & cond
            tst_mask = (fold_ids == f) & cond
            if cal_mask.sum() == 0 or tst_mask.sum() == 0:
                continue
            q_hat = compute_conformal_qhat(abs_err, cal_mask, alpha=alpha)
            cov_list.append(float(np.mean(abs_err[tst_mask] <= q_hat)))
            width_list.append(2.0 * q_hat)
        records.append(
            {
                "Stratum": label,
                "Target_Coverage": round(1.0 - alpha, 2),
                "Empirical_Coverage_Mean": round(float(np.mean(cov_list)), 4),
                "Empirical_Coverage_Std": round(float(np.std(cov_list)), 4),
                "Interval_Width_Mean_ft": round(float(np.mean(width_list)), 4),
                "Interval_Width_Std_ft": round(float(np.std(width_list)), 4),
            }
        )
    return pd.DataFrame(records)


def map_nearest_geology(tvt_values, tw_tvt, tw_geo):
    idx = np.searchsorted(tw_tvt, tvt_values)
    idx_hi = np.clip(idx, 0, len(tw_tvt) - 1)
    idx_lo = np.clip(idx - 1, 0, len(tw_tvt) - 1)
    choose_lo = np.abs(tvt_values - tw_tvt[idx_lo]) <= np.abs(tvt_values - tw_tvt[idx_hi])
    nearest = np.where(choose_lo, idx_lo, idx_hi)
    return tw_geo[nearest]


def evaluate_formation_zones(data_dir, wells, tvt_true, pred_dict):
    unique_wells = pd.unique(wells)
    well_slices = {}
    start = 0
    n = len(wells)
    while start < n:
        wid = wells[start]
        end = start + 1
        while end < n and wells[end] == wid:
            end += 1
        well_slices[wid] = (start, end)
        start = end

    true_labels = []
    pred_labels = {k: [] for k in pred_dict}

    for wid in tqdm(unique_wells, desc="Mapping formation zones"):
        tw_path = os.path.join(data_dir, f"{wid}__typewell.csv")
        if not os.path.exists(tw_path):
            continue
        tw = pd.read_csv(tw_path)
        if "Geology" not in tw.columns or "TVT" not in tw.columns:
            continue
        tw = tw.dropna(subset=["TVT", "Geology"]).sort_values("TVT")
        if len(tw) < 5:
            continue
        tw_tvt = tw["TVT"].to_numpy(dtype=np.float64)
        tw_geo = tw["Geology"].astype(str).to_numpy()
        s, e = well_slices[wid]
        true_labels.append(map_nearest_geology(tvt_true[s:e], tw_tvt, tw_geo))
        for name, arr in pred_dict.items():
            pred_labels[name].append(map_nearest_geology(arr[s:e], tw_tvt, tw_geo))

    y_true_geo = np.concatenate(true_labels)
    rows = []
    for name in pred_dict:
        y_pred_geo = np.concatenate(pred_labels[name])
        rows.append(
            {
                "Model": name,
                "Zone_Accuracy": round(float(accuracy_score(y_true_geo, y_pred_geo)), 4),
                "Zone_Weighted_F1": round(float(f1_score(y_true_geo, y_pred_geo, average="weighted", zero_division=0)), 4),
                "Zone_Macro_F1": round(float(f1_score(y_true_geo, y_pred_geo, average="macro", zero_division=0)), 4),
            }
        )
    return pd.DataFrame(rows)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    parser.add_argument("--feature-path", default=None)
    parser.add_argument("--artifact-dir", default=None)
    parser.add_argument("--stride", type=int, default=10)
    return parser.parse_args()


def main():
    args = parse_args()
    data_dir = args.data_dir
    feature_path = args.feature_path or os.path.join(data_dir, "MASTER_features_v6.parquet")
    artifact_dir = args.artifact_dir or os.path.join(data_dir, "artifacts")
    model_dir = os.path.join(artifact_dir, "cv5_models")
    os.makedirs(model_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df = pd.read_parquet(feature_path)
    df = df[(df["is_blind"] == 1) & df["TVT"].notna() & np.isfinite(df["TVT"])]
    df = df.sort_values(["WELL_ID", "MD"]).reset_index(drop=True)

    feature_cols = [c for c in df.columns if c not in EXCLUDE_COLS]
    X_raw = np.nan_to_num(df[feature_cols].to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    tvt_const = df["TVT_const"].to_numpy(dtype=np.float32)
    tvt_post = df["TVT_phys_post"].to_numpy(dtype=np.float32)
    tvt_true = df["TVT"].to_numpy(dtype=np.float32)
    phys_delta = np.clip(tvt_post - tvt_const, -120.0, 120.0).astype(np.float32)
    y_res = (tvt_true - tvt_const).astype(np.float32)
    groups = df["WELL_ID"].to_numpy()
    rel_md = df["rel_MD"].to_numpy(dtype=np.float32)
    gr_mask = df["gr_valid_mask"].to_numpy(dtype=np.float32)

    n = len(df)
    oof_ft_res = np.zeros(n, dtype=np.float32)
    oof_xgb_res = np.zeros(n, dtype=np.float32)
    oof_gates = np.zeros(n, dtype=np.float32)
    fold_ids = np.zeros(n, dtype=np.int8)

    gkf = GroupKFold(n_splits=5)
    print(f"Running 5-Fold GroupKFold CV on {device} | Blind Rows: {n:,} | Wells: {len(np.unique(groups))}")

    for fold, (tr_idx, va_idx) in enumerate(gkf.split(X_raw, y_res, groups)):
        fold_ids[va_idx] = fold
        tr_sub = tr_idx[:: args.stride]

        scaler = RobustScaler()
        X_tr = np.nan_to_num(np.arcsinh(scaler.fit_transform(X_raw[tr_sub])), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        X_va = np.nan_to_num(np.arcsinh(scaler.transform(X_raw[va_idx])), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

        ft_res, gates, ft_rmse, best_state = train_ft_fold(
            X_tr,
            phys_delta[tr_sub],
            y_res[tr_sub],
            X_va,
            phys_delta[va_idx],
            tvt_const[va_idx],
            tvt_true[va_idx],
            groups[va_idx],
            rel_md[va_idx],
            device,
            seed=42 + fold,
        )
        oof_ft_res[va_idx] = ft_res
        oof_gates[va_idx] = gates

        xgb = XGBRegressor(
            n_estimators=500,
            max_depth=5,
            learning_rate=0.035,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=1.0,
            reg_lambda=5.0,
            tree_method="hist",
            random_state=42 + fold,
            n_jobs=-1,
        )
        xgb.fit(X_raw[tr_sub], y_res[tr_sub])
        xgb_res = smooth_predictions(
            xgb.predict(X_raw[va_idx]).astype(np.float32),
            groups[va_idx],
            rel_md[va_idx],
        )
        oof_xgb_res[va_idx] = xgb_res

        joblib.dump(scaler, os.path.join(model_dir, f"fold_{fold}_scaler.joblib"))
        torch.save(best_state, os.path.join(model_dir, f"fold_{fold}_ft_gated.pt"))
        xgb.save_model(os.path.join(model_dir, f"fold_{fold}_xgb.json"))

        const_f = float(np.sqrt(mean_squared_error(tvt_true[va_idx], tvt_const[va_idx])))
        xgb_f = float(np.sqrt(mean_squared_error(tvt_true[va_idx], tvt_const[va_idx] + xgb_res)))
        print(
            f"Fold {fold + 1}/5 | Const: {const_f:.4f} ft | Gated FT-Trans: {ft_rmse:.4f} ft "
            f"| XGBoost v6: {xgb_f:.4f} ft | Mean Gate: {gates.mean():.3f}"
        )

    oof_ens_res = np.zeros(n, dtype=np.float32)
    ens_weights = []
    for f in range(5):
        cal_m = fold_ids != f
        tst_m = fold_ids == f
        best_w, best_r = 0.5, float("inf")
        for w in np.linspace(0.0, 1.0, 21):
            cand = tvt_const[cal_m] + w * oof_ft_res[cal_m] + (1.0 - w) * oof_xgb_res[cal_m]
            r = float(np.sqrt(mean_squared_error(tvt_true[cal_m], cand)))
            if r < best_r:
                best_r = r
                best_w = float(w)
        ens_weights.append(best_w)
        oof_ens_res[tst_m] = best_w * oof_ft_res[tst_m] + (1.0 - best_w) * oof_xgb_res[tst_m]

    pred_dict = {
        "Constant Hold Baseline": tvt_const,
        "Physics Bank (Posterior Mean)": tvt_post,
        "Physics-Gated FT-Transformer": tvt_const + oof_ft_res,
        "XGBoost v6 (Const-Anchored)": tvt_const + oof_xgb_res,
        "Nested Hybrid Ensemble": tvt_const + oof_ens_res,
    }

    summary_rows = []
    for name, pred in pred_dict.items():
        fold_rmses = [
            float(np.sqrt(mean_squared_error(tvt_true[fold_ids == f], pred[fold_ids == f])))
            for f in range(5)
        ]
        p_m = gr_mask > 0.5
        d_m = ~p_m
        summary_rows.append(
            {
                "Model": name,
                "Pooled_MAE_ft": round(float(mean_absolute_error(tvt_true, pred)), 4),
                "Pooled_RMSE_ft": round(float(np.sqrt(mean_squared_error(tvt_true, pred))), 4),
                "Fold_RMSE_Mean": round(float(np.mean(fold_rmses)), 4),
                "Fold_RMSE_Std": round(float(np.std(fold_rmses)), 4),
                "GR_Present_RMSE": round(float(np.sqrt(mean_squared_error(tvt_true[p_m], pred[p_m]))), 4),
                "GR_Dropout_RMSE": round(float(np.sqrt(mean_squared_error(tvt_true[d_m], pred[d_m]))), 4),
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    conformal_df = evaluate_stratified_conformal(
        tvt_true,
        pred_dict["Nested Hybrid Ensemble"],
        fold_ids,
        gr_mask,
        alpha=0.10,
    )
    zone_df = evaluate_formation_zones(data_dir, groups, tvt_true, pred_dict)

    abs_err_ens = np.abs(tvt_true - pred_dict["Nested Hybrid Ensemble"])
    meta = {
        "n_folds": 5,
        "feature_cols": feature_cols,
        "model_kwargs": MODEL_KWARGS,
        "ens_weights": [round(w, 4) for w in ens_weights],
        "mean_ft_weight": round(float(np.mean(ens_weights)), 4),
        "smooth_window": 75,
        "taper_ft": 150.0,
        "conformal_alpha": 0.10,
        "q_hat_gr_present": round(compute_conformal_qhat(abs_err_ens, gr_mask > 0.5, alpha=0.10), 4),
        "q_hat_gr_dropout": round(compute_conformal_qhat(abs_err_ens, gr_mask <= 0.5, alpha=0.10), 4),
        "q_hat_overall": round(compute_conformal_qhat(abs_err_ens, np.ones(n, dtype=bool), alpha=0.10), 4),
    }
    with open(os.path.join(model_dir, "cv5_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    oof_df = pd.DataFrame(
        {
            "WELL_ID": groups,
            "MD": df["MD"].to_numpy(dtype=np.float32),
            "rel_MD": rel_md,
            "rel_H": df["rel_H"].to_numpy(dtype=np.float32),
            "gr_valid_mask": gr_mask,
            "phys_std": df["phys_std"].to_numpy(dtype=np.float32),
            "TVT": tvt_true,
            "TVT_const": tvt_const,
            "TVT_phys_post": tvt_post,
            "pred_ft": pred_dict["Physics-Gated FT-Transformer"],
            "pred_xgb": pred_dict["XGBoost v6 (Const-Anchored)"],
            "pred_ens": pred_dict["Nested Hybrid Ensemble"],
            "oof_gates": oof_gates,
            "fold_id": fold_ids,
        }
    )
    oof_df.to_parquet(os.path.join(artifact_dir, "oof_predictions_v6.parquet"), index=False)

    summary_df.to_csv(os.path.join(artifact_dir, "cv5_summary_v6.csv"), index=False)
    conformal_df.to_csv(os.path.join(artifact_dir, "cv5_conformal_v6.csv"), index=False)
    zone_df.to_csv(os.path.join(artifact_dir, "cv5_formation_f1_v6.csv"), index=False)

    print(f"\nNested Ensemble FT Weights per Fold: {[round(w, 2) for w in ens_weights]}")
    print(f"OOF Learned Gate -> Mean: {oof_gates.mean():.3f}, P10: {np.percentile(oof_gates, 10):.3f}, P90: {np.percentile(oof_gates, 90):.3f}")
    print("\n=== 5-FOLD GROUPKFOLD CV BENCHMARK (ALL 773 WELLS) ===")
    print(summary_df.to_string(index=False))
    print("\n=== STRATIFIED CONFORMAL PREDICTION (90% TARGET COVERAGE) ===")
    print(conformal_df.to_string(index=False))
    print("\n=== STRATIGRAPHIC FORMATION-ZONE CLASSIFICATION ===")
    print(zone_df.to_string(index=False))
    print(f"\nSaved models, OOF predictions, and tables to: {artifact_dir}")


if __name__ == "__main__":
    main()