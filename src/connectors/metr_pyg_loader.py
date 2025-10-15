from torch_geometric_temporal.dataset import METRLADatasetLoader
import pandas as pd
from pathlib import Path
from src.utils_io import ensure_dir

def download_and_convert():
    print("Downloading to local data folder...")
    loader = METRLADatasetLoader()
    dataset = loader.get_dataset()
    snapshots = list(dataset)
    print(f"✅ Download complete — total snapshots: {len(snapshots)}")

    all_rows = []
    for t, snapshot in enumerate(snapshots):
        # Each snapshot has x (node features) and y (target values)
        speeds = snapshot.x[:, 0].numpy()  # first feature = speed
        for i, val in enumerate(speeds):
            all_rows.append({"timestamp": t, "segment_id": i, "speed_kph": val})

    df = pd.DataFrame(all_rows)
    raw_dir = Path("data/raw")
    ensure_dir(raw_dir)
    df.to_csv(raw_dir / "traffic.csv", index=False)
    print(f"✅ Saved → {raw_dir}/traffic.csv")

if __name__ == "__main__":
    download_and_convert()
