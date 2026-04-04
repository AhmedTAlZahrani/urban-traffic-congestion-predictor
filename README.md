# Urban Traffic Congestion Predictor

XGBoost-based traffic congestion prediction using the METR-LA sensor network dataset. Builds lag and rolling features from detector readings, trains a classifier, and serves predictions through a FastAPI endpoint.

## Install

```bash
pip install -r requirements.txt
```

## Run

```bash
# prepare dataset
python -m src.data_prep

# train model
python -m src.train

# evaluate on test set
python -m src.evaluate

# start prediction API
uvicorn src.app:app --port 8000
```

## Project Structure

```
src/
    data_prep.py          Data loading and cleaning
    features.py           Lag, rolling, and time-of-day features
    train.py              XGBoost training with cross-validation
    evaluate.py           Test metrics and result export
    predict.py            Batch prediction script
    app.py                FastAPI serving endpoint
    utils_io.py           File I/O helpers
    connectors/
        metrla_downloader.py    Download METR-LA dataset
        metrla_converter.py     Convert raw HDF5 to CSV
        metr_pyg_loader.py      PyG graph loader
config/
    settings.yaml         Paths, feature params, model hyperparams
tests/
    test_features.py      Feature engineering unit tests
notebooks/
    01_exploration.ipynb   Data exploration
```
