import pandas as pd
import numpy as np
import joblib
from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score, mean_absolute_error
from sklearn.preprocessing import LabelEncoder
import json

from .utils_io import read_yaml


def evaluate(cfg_path="config/settings.yaml"):
    # --- Load configuration and model bundle ---
    cfg = read_yaml(cfg_path)
    model_bundle = joblib.load(Path(cfg["paths"]["model_dir"]) / "xgb_bundle.joblib")

    clf = model_bundle["clf"]
    reg = model_bundle["reg"]
    enc = model_bundle["encoder"]
    label_enc = model_bundle["label_enc"]
    num_cols = model_bundle["num_cols"]
    cat_cols = model_bundle["cat_cols"]

    # --- Load test split ---
    test_bundle = joblib.load(Path(cfg["paths"]["processed_dir"]) / "test_split.joblib")
    X = test_bundle["X_test"]
    y_true_cls = test_bundle["y_cls_test"]
    y_true_reg = test_bundle["y_reg_test"]

    # --- Predict using trained models ---
    y_pred_cls = clf.predict(X)
    y_pred_reg = reg.predict(X)

    # --- Decode class labels back to original strings ---
    y_true_cls_decoded = label_enc.inverse_transform(y_true_cls)
    y_pred_cls_decoded = label_enc.inverse_transform(y_pred_cls)

    # --- Compute metrics ---
    f1 = f1_score(y_true_cls, y_pred_cls, average="macro")
    mae = mean_absolute_error(y_true_reg, y_pred_reg)

    print("📊 Evaluation Results")
    print(f"Macro-F1: {f1:.3f}")
    print(f"MAE: {mae:.3f}")

    # --- Save metrics ---
    results_dir = Path(cfg.get("paths", {}).get("results_dir", "results"))
    results_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = results_dir / "metrics.json"

    metrics = {
        "macro_f1": float(f1),
        "mae": float(mae),
    }

    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=4)

    print(f"✅ Metrics saved to {metrics_path}")

    # --- Sample predictions DataFrame ---
    results = pd.DataFrame({
        "true_class": y_true_cls_decoded,
        "pred_class": y_pred_cls_decoded,
        "true_score": y_true_reg,
        "pred_score": y_pred_reg
    })

    print("\n🔍 Sample predictions:")
    print(results.head(10))

    # --- Visualization ---
    plt.figure(figsize=(8, 4))
    plt.plot(results["true_score"][:100], label="Actual", alpha=0.7)
    plt.plot(results["pred_score"][:100], label="Predicted", alpha=0.7)
    plt.title("Congestion Score – Actual vs Predicted (first 100 samples)")
    plt.xlabel("Samples")
    plt.ylabel("Congestion Score")
    plt.legend()
    plt.tight_layout()

    plot_path = results_dir / "evaluation_plot.png"
    plt.savefig(plot_path)
    plt.show()

    print(f"✅ Plot saved to {plot_path}")


if __name__ == "__main__":
    evaluate()
