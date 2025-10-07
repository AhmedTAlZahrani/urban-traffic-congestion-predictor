import pandas as pd
import numpy as np
from pathlib import Path
from ast import literal_eval
from .utils_io import read_yaml, ensure_dir


def safe_parse_array(x):
    """Convert stringified arrays (e.g., '[ 1.0  2.0 ]') into numeric averages."""
    if not isinstance(x, str):
        return np.nan
    try:
        # Fix missing commas between numbers: "[ 1.0  2.0 ]" -> "[1.0, 2.0]"
        fixed = x.replace("  ", ",").replace(" ,", ",").replace("[,", "[")
        arr = literal_eval(fixed)
        return np.mean(arr)
    except Exception:
        return np.nan


def compute_congestion_score(speed_kph, freeflow_kph=80.0):
    """Compute congestion as a percentage score (0 = free flow, 100 = fully jammed)."""
    score = 100 * (1 - (speed_kph / freeflow_kph))
    return np.clip(score, 0, 100)


def label_congestion(score):
    """Categorize congestion score into low, medium, or high."""
    if score < 25:
        return "low"
    if score < 60:
        return "medium"
    return "high"


def load_and_merge(cfg_path="config/settings.yaml"):
    cfg = read_yaml(cfg_path)
    raw = Path(cfg["paths"]["raw_dir"])

    print("📥 Reading traffic data...")
    traffic = pd.read_csv(raw / "traffic.csv", dtype={"segment_id": int})
    traffic["speed_kph"] = traffic["speed_kph"].apply(safe_parse_array)

    print("🌦️ Reading weather data...")
    weather = pd.read_csv(raw / "weather.csv")

    print("🔗 Merging datasets...")
    # Ensure timestamp columns are consistent
    traffic["timestamp"] = pd.to_datetime(traffic["timestamp"], errors="coerce")
    weather["timestamp"] = pd.to_datetime(weather["timestamp"], errors="coerce")

    # ✅ Merge traffic + weather on timestamp
    df = traffic.merge(weather, on="timestamp", how="left")

    print("⚙️ Computing congestion scores...")
    df["congestion_score"] = compute_congestion_score(df["speed_kph"])
    df["congestion_class"] = df["congestion_score"].apply(label_congestion)

    interim_dir = cfg["paths"]["interim_dir"]
    ensure_dir(interim_dir)
    out_path = Path(interim_dir) / "merged.csv"
    df.to_csv(out_path, index=False)
    print(f"✅ Interim saved → {out_path}")


if __name__ == "__main__":
    load_and_merge()
