import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, mean_absolute_error
from sklearn.preprocessing import OrdinalEncoder, LabelEncoder
from xgboost import XGBClassifier, XGBRegressor
import joblib
from .utils_io import read_yaml, ensure_dir, save_json


def train(cfg_path="config/settings.yaml"):
    cfg = read_yaml(cfg_path)

    # --- Load dataset first! ---
    data = pd.read_csv(Path(cfg["paths"]["processed_dir"]) / "features.csv",
                       parse_dates=["timestamp"])
    # --- Generate Realistic Synthetic Congestion Patterns (for testing only) ---
    import numpy as np

    if "congestion_score" not in data.columns or data["congestion_score"].isna().all():
        np.random.seed(42)

        hours = data["timestamp"].dt.hour if "timestamp" in data.columns else np.random.randint(0, 24, len(data))
        base_congestion = 0.3 + 0.4 * np.sin((hours - 7) / 24 * 2 * np.pi) ** 2
        noise = np.random.normal(0, 0.1, len(data))
        congestion_score = np.clip(base_congestion + noise, 0, 1)

        data["congestion_score"] = congestion_score

    data["congestion_class"] = pd.cut(
        data["congestion_score"],
        bins=[0, 0.33, 0.66, 1.0],
        labels=["low", "medium", "high"]
    )



    # --- Define target variables ---
    y_cls = data["congestion_class"].fillna("low")
    y_reg = data["congestion_score"].fillna(0)

    # --- Encode categorical & numeric features ---
    cat_cols = ["segment_id"]
    num_cols = [c for c in data.columns if c not in ["timestamp", "congestion_class", "congestion_score"] + cat_cols]

    enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    X_cat = enc.fit_transform(data[cat_cols])
    X_num = data[num_cols].astype(float).values
    X = np.hstack([X_num, X_cat])

    # --- Encode labels ---
    label_enc = LabelEncoder()
    y_cls_enc = label_enc.fit_transform(y_cls)

    # --- Train/validation/test split ---
    test_size = cfg["model"].get("test_size", 0.2)
    seed = cfg["model"].get("seed", 42)

    X_tr, X_tmp, y_cls_tr, y_cls_tmp, y_reg_tr, y_reg_tmp = train_test_split(
        X, y_cls_enc, y_reg, test_size=test_size, random_state=seed, stratify=y_cls_enc
    )
    X_val, X_te, y_cls_val, y_cls_te, y_reg_val, y_reg_te = train_test_split(
        X_tmp, y_cls_tmp, y_reg_tmp, test_size=0.5, random_state=seed
    )

    # --- Initialize models ---
    clf = XGBClassifier(
        n_estimators=cfg["model"]["n_estimators"],
        max_depth=cfg["model"]["max_depth"],
        learning_rate=cfg["model"]["learning_rate"],
        subsample=0.9,
        colsample_bytree=0.9,
        random_state=seed,
        n_jobs=4
    )

    reg = XGBRegressor(
        n_estimators=cfg["model"]["n_estimators"],
        max_depth=cfg["model"]["max_depth"],
        learning_rate=cfg["model"]["learning_rate"],
        subsample=0.9,
        colsample_bytree=0.9,
        random_state=seed,
        n_jobs=4
    )

    # --- Train models ---
    clf.fit(X_tr, y_cls_tr, eval_set=[(X_val, y_cls_val)], verbose=False)
    reg.fit(X_tr, y_reg_tr, eval_set=[(X_val, y_reg_val)], verbose=False)

    # --- Evaluate on test split ---
    pred_cls = clf.predict(X_te)
    f1 = f1_score(y_cls_te, pred_cls, average="macro")

    pred_reg = reg.predict(X_te)
    mae = mean_absolute_error(y_reg_te, pred_reg)

    # --- Save everything ---
    ensure_dir(cfg["paths"]["model_dir"])
    ensure_dir(cfg["paths"]["metrics_dir"])
    ensure_dir(cfg["paths"]["processed_dir"])

    # Save model bundle
    joblib.dump(
        {
            "clf": clf,
            "reg": reg,
            "encoder": enc,
            "label_enc": label_enc,
            "num_cols": num_cols,
            "cat_cols": cat_cols,
        },
        Path(cfg["paths"]["model_dir"]) / "xgb_bundle.joblib"
    )

    # Save test split for evaluation
    joblib.dump(
        {
            "X_test": X_te,
            "y_cls_test": y_cls_te,
            "y_reg_test": y_reg_te,
        },
        Path(cfg["paths"]["processed_dir"]) / "test_split.joblib"
    )

    # Save baseline metrics
    save_json(
        Path(cfg["paths"]["metrics_dir"]) / "baseline_metrics.json",
        {"macro_f1": float(f1), "mae": float(mae)}
    )

    print(f"✅ Model trained and saved successfully.")
    print(f"   Macro-F1: {f1:.3f} | MAE: {mae:.3f}")
    print(f"   Model bundle -> {cfg['paths']['model_dir']}/xgb_bundle.joblib")
    print(f"   Test split -> {cfg['paths']['processed_dir']}/test_split.joblib")


if __name__ == "__main__":
    train()
