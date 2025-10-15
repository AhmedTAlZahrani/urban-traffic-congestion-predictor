import os
import numpy as np
import pandas as pd
from pathlib import Path
from torch_geometric_temporal.dataset import METRLADatasetLoader


def download_metrla(data_dir="data/raw"):
    """
    Downloads and prepares the METR-LA dataset.
    Converts graph snapshots to a flat DataFrame for training.
    """
    base_dir = Path(data_dir)
    base_dir.mkdir(parents=True, exist_ok=True)

    print("📦 Downloading METR-LA dataset...")

    # ✅ Important fix: use str(base_dir) so library doesn’t double the path
    loader = METRLADatasetLoader(str(base_dir))
    dataset = loader.get_dataset()

    print("✅ Download complete — preparing CSVs...")
    records = []

    # Flatten graph snapshots into rows
    for t, snapshot in enumerate(dataset):
        speeds = snapshot.x.numpy().flatten()
        for i, speed in enumerate(speeds):
            records.append({
                "timestamp": t,
                "segment_id": i,
                "speed_kph": float(speed)
            })

    df = pd.DataFrame(records)
    out_path = base_dir / "metrla_traffic.csv"
    df.to_csv(out_path, index=False)

    print(f"✅ Saved → {out_path}")
    print(f"Total rows: {len(df):,}")
    print(f"Segments: {df['segment_id'].nunique()}")
    print(f"Timestamps: {df['timestamp'].nunique()}")


if __name__ == "__main__":
    download_metrla()
