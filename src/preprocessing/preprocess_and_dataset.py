"""
FEMTO Bearing Dataset Preprocessing & Dataset Utilities

This module performs the following:
1. Converts raw FEMTO vibration CSV files into fixed-length FFT-based .npy features
2. Builds a single manifest.csv describing all processed samples
3. Provides a lightweight PyTorch Dataset for loading features and RUL labels

Design principles:
- No normalization is applied here (handled in training notebooks)
- No shuffling is performed (temporal structure preserved)
- All labels are inferred strictly from file ordering within each bearing
"""

from __future__ import annotations

import os
import re
import json
import warnings
import multiprocessing
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
from tqdm import tqdm

import torch
from torch.utils.data import Dataset

# Global configuration

REPO_ROOT = Path.cwd()

RAW_DIR = REPO_ROOT / "data" / "raw" / "FEMTOBearingDataSet"
PROC_DIR = REPO_ROOT / "data" / "processed" / "femto_features"
MANIFEST_PATH = PROC_DIR / "manifest.csv"

PROC_DIR.mkdir(parents=True, exist_ok=True)

# Feature parameters
N_FFT_BINS = 512
DOWNSAMPLE = 1
DTYPE = np.float32

# Parallelism
MAX_WORKERS = max(1, min(6, multiprocessing.cpu_count() - 2))

# CSV loading utilities
def read_csv_robust(path: Path) -> pd.DataFrame:
    """
    Load FEMTO CSV robustly.
    Some files contain headers, others do not.
    """
    try:
        df = pd.read_csv(path, dtype=np.float32, low_memory=False)
        if df.select_dtypes(include=[np.number]).empty:
            raise ValueError
        return df
    except Exception:
        return pd.read_csv(path, header=None, dtype=np.float32, low_memory=False)


def extract_vibration_signal(df: pd.DataFrame) -> np.ndarray:
    """
    FEMTO vibration signal is stored in the final numeric column.
    """
    numeric = df.select_dtypes(include=[np.number])
    if numeric.shape[1] == 0:
        raise ValueError("No numeric vibration channel found")
    return numeric.iloc[:, -1].values.astype(np.float32)


# Feature computation

def compute_fft_feature(
    signal: np.ndarray,
    n_bins: int = N_FFT_BINS
) -> np.ndarray:
    """
    Compute log-magnitude FFT feature with fixed dimensionality.
    """
    fft = np.fft.rfft(signal)
    mag = np.abs(fft)
    feat = np.log1p(mag)

    if feat.shape[0] >= n_bins:
        return feat[:n_bins].astype(DTYPE)

    pad = np.zeros(n_bins - feat.shape[0], dtype=DTYPE)
    return np.concatenate([feat, pad], axis=0)


# Per-file processing

def process_single_file(
    src_path: str,
    out_root: str,
    n_bins: int,
    downsample: int
) -> dict:
    """
    Process one CSV file into a .npy FFT feature.
    """
    src = Path(src_path)
    out_root = Path(out_root)

    try:
        df = read_csv_robust(src)
        signal = extract_vibration_signal(df)

        if downsample > 1:
            signal = signal[::downsample]

        feat = compute_fft_feature(signal, n_bins=n_bins)

        rel = src.relative_to(RAW_DIR)
        out_dir = out_root / rel.parent
        out_dir.mkdir(parents=True, exist_ok=True)

        out_path = out_dir / f"{src.stem}.npy"
        np.save(out_path, feat, allow_pickle=False)

        return {
            "src": str(src),
            "npy": str(out_path),
            "n_samples": int(signal.shape[0]),
            "n_bins": int(n_bins),
            "downsample": int(downsample),
        }

    except Exception as e:
        return {"src": str(src), "error": str(e)}


# Manifest construction

def infer_manifest_fields(df: pd.DataFrame) -> pd.DataFrame:
    """
    Infer bearing_id, file_index, and RUL from file paths.
    """
    df = df.copy()
    paths = df["src"].apply(Path)

    # Bearing ID = parent directory name
    df["bearing_id"] = paths.apply(lambda p: p.parent.name)

    # File index = numeric suffix in filename
    def parse_index(p: Path) -> int:
        nums = re.findall(r"\d+", p.stem)
        return int(nums[-1]) if nums else np.nan

    df["file_index"] = paths.apply(parse_index)

    # Ensure strict temporal ordering per bearing
    def fix_group(g):
        g = g.sort_values("file_index").reset_index(drop=True)
        if g["file_index"].isna().any() or g["file_index"].duplicated().any():
            g["file_index"] = np.arange(1, len(g) + 1)
        return g

    df = (
        df.groupby("bearing_id", group_keys=False)
          .apply(fix_group)
          .reset_index(drop=True)
    )

    # RUL = distance to final observation
    def add_rul(g):
        max_idx = g["file_index"].max()
        g["rul"] = (max_idx - g["file_index"]).astype(np.float32)
        return g

    df = (
        df.groupby("bearing_id", group_keys=False)
          .apply(add_rul)
          .reset_index(drop=True)
    )

    # Debug-only fields (not used for training)
    max_rul = df.groupby("bearing_id")["rul"].transform("max").replace(0, 1)
    df["rul_norm"] = df["rul"] / max_rul
    df["HI"] = 1.0 - df["rul_norm"]

    return df


# Orchestration

def preprocess_files(
    src_root: Path = RAW_DIR,
    out_root: Path = PROC_DIR,
    workers: int = MAX_WORKERS,
    n_bins: int = N_FFT_BINS,
    downsample: int = DOWNSAMPLE,
):
    """
    Run full preprocessing pipeline.
    """
    src_root = Path(src_root)
    files = sorted(src_root.rglob("*.csv"))
    print(f"Found {len(files)} CSV files")

    results = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futures = {
            ex.submit(
                process_single_file,
                str(p), str(out_root),
                n_bins, downsample
            ): p for p in files
        }

        for fut in tqdm(as_completed(futures), total=len(futures)):
            results.append(fut.result())

    success = [r for r in results if "npy" in r]
    errors = [r for r in results if "error" in r]

    if success:
        df = pd.DataFrame(success)
        df = infer_manifest_fields(df)

        if MANIFEST_PATH.exists():
            MANIFEST_PATH.replace(MANIFEST_PATH.with_suffix(".bak.csv"))

        df.to_csv(MANIFEST_PATH, index=False)
        print(f"Saved manifest: {len(df)} rows")

    if errors:
        with open(PROC_DIR / "manifest_errors.json", "w") as fh:
            json.dump(errors, fh, indent=2)

    return {"processed": len(success), "errors": len(errors)}


# Dataset

class FEMTOFeatureDataset(Dataset):
    """
    Minimal dataset:
    - loads precomputed FFT features
    - returns raw RUL
    """

    def __init__(
        self,
        manifest_csv: str | Path,
        subset_frac: float | None = None,
        max_items: int | None = None,
        seed: int = 42,
        transform=None,
    ):
        df = pd.read_csv(manifest_csv)

        required = {"npy", "bearing_id", "file_index", "rul"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Manifest missing columns: {missing}")

        if subset_frac is not None and 0 < subset_frac < 1:
            df = df.sample(frac=subset_frac, random_state=seed)

        if max_items is not None and len(df) > max_items:
            df = df.sample(n=max_items, random_state=seed)

        self.df = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        x = np.load(row["npy"]).astype(np.float32)
        x = torch.from_numpy(x).unsqueeze(0)  # (1, 512)
        y = torch.tensor(row["rul"], dtype=torch.float32)

        if self.transform:
            x = self.transform(x)

        return x, y



if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    print("Running FEMTO preprocessing...")
    stats = preprocess_files()
    print(stats)

