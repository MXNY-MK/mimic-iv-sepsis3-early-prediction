"""
Unified Causal Feature Engineering & Inference Engine (V2)
for ICU-Acquired Sepsis-3 Early Prediction on MIMIC-IV v3.1.

Guarantees 100% feature parity between model training (Notebook 8) and
blind clinical inference (Notebook 10: n=100, n=1,000, n=10,000).
"""

import json
from pathlib import Path
from typing import Dict, List, Tuple

from catboost import CatBoostClassifier
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb


CAREUNIT_CATS = ["MICU", "CVICU", "MICU_SICU", "SICU", "TSICU", "CCU", "NEURO_OTHER"]
ADMIT_TYPE_CATS = ["EMERGENCY", "ELECTIVE_SURG", "URGENT", "OBSERVATION_OTHER"]

EXCLUDE_NON_FEATURE_COLS = {
    "stay_id", "is_standard_icu", "careunit_grp", "admit_type_grp",
    "sepsis3", "sepsis_onset_hr", "t_end_hr", "hours_to_onset", "hours_remaining_icu",
    "y_future_any", "y_next_6h", "y_next_12h", "y_next_24h",
}


def _causal_delta(arr: np.ndarray, stay_ids: np.ndarray, hours: np.ndarray, lag: int) -> np.ndarray:
    out = np.full(len(arr), np.nan, dtype=np.float32)
    if lag < len(arr):
        valid = (stay_ids[lag:] == stay_ids[:-lag]) & ((hours[lag:] - hours[:-lag]) == lag)
        out[lag:] = np.where(valid, arr[lag:] - arr[:-lag], np.nan).astype(np.float32)
    return out


def _causal_rolling_extrema(
    arr: np.ndarray, stay_ids: np.ndarray, hours: np.ndarray, window: int, mode: str = "max"
) -> np.ndarray:
    out = arr.astype(np.float32, copy=True)
    fn = np.fmax if mode == "max" else np.fmin
    for k in range(1, window):
        if k >= len(arr):
            break
        valid = (stay_ids[k:] == stay_ids[:-k]) & ((hours[k:] - hours[:-k]) == k)
        out[k:] = np.where(valid, fn(out[k:], arr[:-k]), out[k:])
    return out


def _causal_rolling_std(
    arr: np.ndarray, stay_ids: np.ndarray, hours: np.ndarray, window: int = 6
) -> np.ndarray:
    n = len(arr)
    buf = np.full((window, n), np.nan, dtype=np.float32)
    buf[0] = arr.astype(np.float32, copy=False)
    for k in range(1, window):
        if k >= n:
            break
        valid = (stay_ids[k:] == stay_ids[:-k]) & ((hours[k:] - hours[:-k]) == k)
        buf[k, k:] = np.where(valid, arr[:-k], np.nan)
    cnt = np.sum(~np.isnan(buf), axis=0)
    s1 = np.nansum(buf, axis=0, dtype=np.float64)
    mean = np.divide(s1, cnt, out=np.full(n, np.nan, dtype=np.float64), where=cnt >= 2)
    diff = buf - mean[None, :]
    sq = np.nansum(diff * diff, axis=0, dtype=np.float64)
    var = np.divide(sq, cnt - 1, out=np.full(n, np.nan, dtype=np.float64), where=cnt >= 2)
    return np.sqrt(np.maximum(var, 0.0)).astype(np.float32)


def _causal_rolling_sum_int(
    arr: np.ndarray, stay_ids: np.ndarray, hours: np.ndarray, window: int
) -> np.ndarray:
    out = arr.astype(np.int16, copy=True)
    for k in range(1, window):
        if k >= len(arr):
            break
        valid = (stay_ids[k:] == stay_ids[:-k]) & ((hours[k:] - hours[:-k]) == k)
        out[k:] = np.where(valid, out[k:] + arr[:-k], out[k:])
    return out


def _causal_hours_since_event(
    flag_arr: np.ndarray, stay_ids: np.ndarray, hours: np.ndarray
) -> np.ndarray:
    ev_hr = np.where(flag_arr > 0, hours.astype(np.float32), np.nan)
    last_ev = pd.Series(ev_hr).groupby(stay_ids, sort=False).ffill().to_numpy(dtype=np.float32)
    return np.where(~np.isnan(last_ev), hours.astype(np.float32) - last_ev, np.nan).astype(np.float32)


def _safe_logit(p: np.ndarray) -> np.ndarray:
    p_clip = np.clip(p.astype(np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(p_clip / (1.0 - p_clip))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def engineer_causal_features_v2(raw_hourly_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute strictly causal V2 temporal, physiological, baseline-deviation,
    measurement-recency, and admission-context features for hour >= 5.
    """
    df = raw_hourly_df.sort_values(["stay_id", "hour"]).reset_index(drop=True)
    s_arr = df["stay_id"].to_numpy(dtype="int64")
    h_arr = df["hour"].to_numpy(dtype="int32")

    new_cols: Dict[str, np.ndarray] = {}

    # 1) Clinical physiological ratios & composite indicators
    fio2_raw = df["fio2"].to_numpy(dtype=np.float32)
    fio2_frac = np.where(fio2_raw > 1.5, fio2_raw / 100.0, fio2_raw)
    fio2_frac = np.where(~np.isnan(fio2_frac), np.clip(fio2_frac, 0.21, 1.0), np.nan).astype(np.float32)

    spo2_v = df["spo2"].to_numpy(dtype=np.float32)
    rr_v = df["rr"].to_numpy(dtype=np.float32)
    sbp_v = df["sbp"].to_numpy(dtype=np.float32)
    dbp_v = df["dbp"].to_numpy(dtype=np.float32)
    map_v = df["map"].to_numpy(dtype=np.float32)
    hr_v = df["hr"].to_numpy(dtype=np.float32)
    gcs_v = df["gcs"].to_numpy(dtype=np.float32)
    temp_v = df["temp_c"].to_numpy(dtype=np.float32)
    pco2_v = df["pco2"].to_numpy(dtype=np.float32)
    wbc_v = df["wbc"].to_numpy(dtype=np.float32)
    bun_v = df["bun"].to_numpy(dtype=np.float32)
    cr_v = df["creatinine"].to_numpy(dtype=np.float32)
    na_v = df["sodium"].to_numpy(dtype=np.float32)
    cl_v = df["chloride"].to_numpy(dtype=np.float32)

    sf_ratio = np.where(~np.isnan(fio2_frac), spo2_v / fio2_frac, np.nan).astype(np.float32)
    new_cols["spo2_fio2_ratio"] = sf_ratio
    new_cols["rox_index"] = np.where(
        (~np.isnan(sf_ratio)) & (~np.isnan(rr_v)),
        sf_ratio / np.maximum(rr_v, 4.0),
        np.nan,
    ).astype(np.float32)
    new_cols["pulse_pressure"] = (sbp_v - dbp_v).astype(np.float32)
    new_cols["modified_shock_index"] = (hr_v / np.maximum(map_v, 20.0)).astype(np.float32)
    new_cols["bun_cr_ratio"] = (bun_v / np.maximum(cr_v, 0.2)).astype(np.float32)
    new_cols["na_cl_diff"] = (na_v - cl_v).astype(np.float32)

    # 2) Multi-scale strictly causal trajectory deltas (6h, 12h, 24h)
    for c in ["hr", "map", "sbp", "rr", "spo2", "temp_c", "shock_index", "gcs", "sofa_24h", "vaso_nee", "uo_6h_ml_kg"]:
        new_cols[f"{c}_delta_6h"] = _causal_delta(df[c].to_numpy(dtype=np.float32), s_arr, h_arr, lag=6)

    for c in ["hr", "map", "rr", "temp_c", "sofa_24h", "vaso_nee"]:
        new_cols[f"{c}_delta_12h"] = _causal_delta(df[c].to_numpy(dtype=np.float32), s_arr, h_arr, lag=12)

    for c in [
        "wbc", "platelets", "creatinine", "lactate", "bicarbonate", "bun",
        "anion_gap", "hemoglobin", "sodium", "potassium", "sofa_24h",
    ]:
        new_cols[f"{c}_delta_24h"] = _causal_delta(df[c].to_numpy(dtype=np.float32), s_arr, h_arr, lag=24)

    # 3) Causal 6-hour rolling extrema & physiological instability (std)
    for c in ["hr", "rr", "temp_c", "shock_index", "vaso_nee", "sofa_24h"]:
        new_cols[f"{c}_max_6h"] = _causal_rolling_extrema(df[c].to_numpy(dtype=np.float32), s_arr, h_arr, 6, "max")

    for c in ["map", "sbp", "spo2", "gcs"]:
        new_cols[f"{c}_min_6h"] = _causal_rolling_extrema(df[c].to_numpy(dtype=np.float32), s_arr, h_arr, 6, "min")

    for c in ["hr", "map", "rr", "spo2", "temp_c"]:
        new_cols[f"{c}_std_6h"] = _causal_rolling_std(df[c].to_numpy(dtype=np.float32), s_arr, h_arr, window=6)

    # 4) Deviation from patient's own initial 6h baseline (hour <= 5; strictly causal for hour >= 5)
    BASE_DEV_COLS = [
        "hr", "map", "rr", "temp_c", "spo2", "wbc",
        "creatinine", "platelets", "anion_gap", "sofa_24h",
    ]
    base_means = df.loc[h_arr <= 5].groupby("stay_id", sort=False)[BASE_DEV_COLS].mean()
    aligned_base = base_means.reindex(s_arr)
    for c in BASE_DEV_COLS:
        new_cols[f"{c}_dev_base"] = (
            df[c].to_numpy(dtype=np.float32) - aligned_base[c].to_numpy(dtype=np.float32)
        ).astype(np.float32)

    # 5) Causal lab-ordering intensity (6h & 24h) & time since last measurement
    for c in ["lactate_measured", "wbc_measured", "pao2_measured", "anion_gap_measured", "extra_labs_measured_cnt"]:
        new_cols[f"{c}_6h"] = _causal_rolling_sum_int(df[c].to_numpy(dtype=np.int16), s_arr, h_arr, 6)

    for c in ["lactate_measured", "wbc_measured", "creatinine_measured", "pao2_measured", "extra_labs_measured_cnt"]:
        new_cols[f"{c}_24h"] = _causal_rolling_sum_int(df[c].to_numpy(dtype=np.int16), s_arr, h_arr, 24)

    for c in ["lactate_measured", "wbc_measured", "creatinine_measured", "pao2_measured", "anion_gap_measured"]:
        short = c.replace("_measured", "")
        new_cols[f"hrs_since_{short}"] = _causal_hours_since_event(df[c].to_numpy(dtype=np.int8), s_arr, h_arr)

    # 6) Clinical bedside baseline scores: qSOFA (0-3) and SIRS (0-4)
    new_cols["qsofa"] = (
        (rr_v >= 22).astype(np.int8)
        + (sbp_v <= 100).astype(np.int8)
        + (gcs_v < 15).astype(np.int8)
    )
    new_cols["sirs"] = (
        ((temp_v > 38.0) | (temp_v < 36.0)).astype(np.int8)
        + (hr_v > 90).astype(np.int8)
        + ((rr_v > 20) | (pco2_v < 32)).astype(np.int8)
        + ((wbc_v > 12.0) | (wbc_v < 4.0)).astype(np.int8)
    )

    # 7) Fixed canonical one-hot encoding for admission context & ICU care unit
    cu_s = df["careunit_grp"].astype(str) if "careunit_grp" in df.columns else pd.Series("NEURO_OTHER", index=df.index)
    for cat in CAREUNIT_CATS:
        new_cols[f"unit_{cat}"] = (cu_s == cat).to_numpy(dtype=np.int8)

    at_s = df["admit_type_grp"].astype(str) if "admit_type_grp" in df.columns else pd.Series("OBSERVATION_OTHER", index=df.index)
    for cat in ADMIT_TYPE_CATS:
        new_cols[f"admit_{cat}"] = (at_s == cat).to_numpy(dtype=np.int8)

    df = pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)
    # Predictions start strictly at hour >= 5 (after >= 6 hours of ICU observation)
    df = df[df["hour"] >= 5].reset_index(drop=True)
    return df


def get_feature_columns(engineered_df: pd.DataFrame) -> List[str]:
    return [c for c in engineered_df.columns if c not in EXCLUDE_NON_FEATURE_COLS]


class SepsisEarlyWarningEngineV2:
    """
    Loads the V2 XGBoost, LightGBM, CatBoost, and Calibrated Stacking Ensemble
    for real-time hourly 12h Sepsis-3 risk scoring and TreeSHAP explainability.
    """

    def __init__(self, model_dir: Path | str = Path("processed/models")) -> None:
        self.model_dir = Path(model_dir)
        with open(self.model_dir / "ensemble_config.json", "r", encoding="utf-8") as f:
            self.config = json.load(f)

        self.feature_names: List[str] = list(self.config["feature_names"])
        self.ens_weights = self.config["ensemble_logit_weights"]
        self.ens_intercept = float(self.config["ensemble_logit_intercept"])
        self.thresholds = self.config["thresholds"]

        self.xgb_model = xgb.XGBClassifier()
        self.xgb_model.load_model(str(self.model_dir / "xgb_y_next_12h.json"))

        self.lgb_booster = lgb.Booster(model_file=str(self.model_dir / "lgbm_y_next_12h.txt"))

        self.cat_model = CatBoostClassifier()
        self.cat_model.load_model(str(self.model_dir / "cat_y_next_12h.cbm"))

    def predict_hourly(self, raw_hourly_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Run blind hourly inference. Returns (predictions_df, engineered_features_df)."""
        feat_df = engineer_causal_features_v2(raw_hourly_df)
        missing = [c for c in self.feature_names if c not in feat_df.columns]
        if missing:
            raise KeyError(f"Missing required V2 model features: {missing[:10]}")

        X = feat_df[self.feature_names].astype(np.float32)

        p_xgb = self.xgb_model.predict_proba(X)[:, 1].astype(np.float32)
        p_lgb = self.lgb_booster.predict(X).astype(np.float32)
        p_cat = self.cat_model.predict_proba(X)[:, 1].astype(np.float32)

        z_ens = (
            self.ens_weights["xgb"] * _safe_logit(p_xgb)
            + self.ens_weights["lgbm"] * _safe_logit(p_lgb)
            + self.ens_weights["catboost"] * _safe_logit(p_cat)
            + self.ens_intercept
        )
        p_ens = _sigmoid(z_ens).astype(np.float32)

        preds = feat_df[["stay_id", "hour", "sofa_24h", "qsofa", "sirs"]].copy()
        preds["prob_xgb"] = p_xgb
        preds["prob_lgbm"] = p_lgb
        preds["prob_cat"] = p_cat
        preds["prob_ens"] = p_ens

        # Three clinical operating tiers tuned on validation set (70%, 80%, 90% timely sensitivity)
        for tier_key, col_out in [
            ("ens_sens70", "alert_ens_70"),
            ("ens_sens80", "alert_ens_80"),
            ("ens_sens90", "alert_ens_90"),
        ]:
            preds[col_out] = (p_ens >= float(self.thresholds[tier_key])).astype(np.int8)

        preds["alert_xgb_80"] = (p_xgb >= float(self.thresholds["xgb_sens80"])).astype(np.int8)
        preds["alert_lgbm_80"] = (p_lgb >= float(self.thresholds["lgbm_sens80"])).astype(np.int8)
        preds["alert_cat_80"] = (p_cat >= float(self.thresholds["cat_sens80"])).astype(np.int8)
        return preds, feat_df

    def explain_row(self, engineered_row: pd.DataFrame, top_k: int = 8) -> pd.DataFrame:
        """Compute exact TreeSHAP drivers (LightGBM) for a single hourly prediction row."""
        X_row = engineered_row[self.feature_names].astype(np.float32)
        contrib = self.lgb_booster.predict(X_row, pred_contrib=True)[0, :-1]
        vals = X_row.iloc[0].to_numpy(dtype=np.float64)

        return (
            pd.DataFrame({
                "feature": self.feature_names,
                "value": vals,
                "shap_log_odds": contrib,
                "abs_shap": np.abs(contrib),
            })
            .sort_values("abs_shap", ascending=False)
            .head(top_k)
            .reset_index(drop=True)
        )