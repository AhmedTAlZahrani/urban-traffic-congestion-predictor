import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from .utils_io import read_yaml

def predict(cfg_path="config/settings.yaml"):
    # Load configuration
    cfg = read_yaml(cfg_path)

    # Load the trained model bundle
    bundle = joblib.load(Path(cfg["paths"]["model_dir"]) / "xgb_bundle.joblib")
    clf = bundle["clf"]
    reg = bundle["reg"]
    enc = bundle["encoder"]
    num_cols = bundle["num_cols"]
    cat_cols = bundle["cat_cols"]

    # Create a small synthetic “new data” sample (speed + weather + time)
    new_data = pd.DataFrame([
        {
            "segment_id": 1,
            "speed_kph": 40,
            "temp_c": 25,
            "rain_mm": 1.0,
            "wind_kph": 5.0,
            "hour": 8,
            "dow": 2,
            "is_weekend": 0,
            "congestion_score_lag5": 80,
            "congestion_score_lag10": 75,
            "congestion_score_lag15": 70,
            "congestion_score_lag30": 60,
            "congestion_score_lag60": 50,
            "congestion_score_rmean3": 72,
            "congestion_score_rmean6": 65,
            "congestion_score_rmean12": 60,
        }
    ])

    # Encode categorical columns
    X_cat = enc.transform(new_data[cat_cols])
    X_num = new_data[num_cols].astype(float).values
    X_new = np.hstack([X_num, X_cat])

    # Make predictions
    pred_class = clf.predict(X_new)[0]
    pred_reg = reg.predict(X_new)[0]

    # Map the class label back to readable text
    class_names = ["low", "medium", "high"]
    result = {
        "predicted_class": class_names[int(pred_class)],
        "predicted_congestion_score": round(float(pred_reg), 2)
    }

    print("✅ Prediction complete:")
    print(result)
    return result


if __name__ == "__main__":
    predict()
