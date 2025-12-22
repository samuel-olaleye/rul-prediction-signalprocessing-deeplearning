# Predicting Remaining Useful Life (RUL) of Rolling-Element Bearings  
**Signal Processing and Deep Learning (FEMTO Dataset)**

---

## Project Overview

This project investigates **data-driven Remaining Useful Life (RUL) prediction** for rolling-element bearings using vibration signals and deep learning. The work follows a **physics-respecting, reproducible pipeline**, starting from raw vibration measurements and progressing through signal processing, feature extraction, health index (HI) construction, and baseline deep learning models.

The objective is **not** to train a black-box model that maximizes metrics prematurely, but to:

- Preserve the **run-to-failure structure** of the data  
- Ensure **bearing-wise generalization** (no data leakage)  
- Build **interpretable, defensible baselines** before introducing more advanced temporal models  

At its current stage, this repository represents a **solid research baseline**, suitable for academic supervision, with clearly identified limitations and justified next steps.

---

## Problem Statement

Rolling-element bearings are critical components in rotating machinery. Their degradation is **progressive** and often detectable in vibration signals long before catastrophic failure.

**Problem formulation:**

> Given vibration time-series data collected from bearings operating under controlled conditions until failure,  
> can we learn a mapping from vibration features to a meaningful health indicator and ultimately to Remaining Useful Life (RUL)?

### Key challenges

- Strong **temporal dependency** (progressive degradation)
- **Variable lifetimes** across bearings
- **Distribution shift** between different bearings
- No explicit ground-truth fault labels (only time-to-failure)

---

## Dataset: FEMTO Bearing Dataset (NASA / PHM)

### Source

The dataset used is the **FEMTO Bearing Dataset**, hosted by NASA’s Prognostics Center of Excellence (PCoE):

- **Official source:**  
  https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/
- **Direct archive:**  
  FEMTO Bearing Dataset (run-to-failure vibration data)

### Description

- Accelerated life testing of multiple bearings  
- Bearings are run under **constant operating conditions** until failure  
- Vibration signals recorded at fixed intervals  
- Each bearing constitutes a **complete degradation trajectory**

**Key characteristics:**

- Multiple bearings  
- Different lifetimes  
- High-frequency vibration signals  
- No explicit failure label per time step (failure is implicit at the end of each run)

---

## Raw Data Structure

At the raw level:

- Each **bearing folder** corresponds to one physical bearing  
- Each **CSV file** corresponds to a vibration snapshot at a specific time  
- Filenames encode **temporal order** (monotonically increasing indices)

Each CSV file contains:

- Operating conditions (e.g., speed, load)
- Timestamp
- One or more accelerometer channels

This structure enables **true run-to-failure analysis**, provided temporal order is strictly preserved.

---

## Environment and Setup

This project was developed and executed in a **reproducible Conda-based Python environment**.  
All experiments were run locally with GPU acceleration where available.

### 1. Python Environment

- Python: **3.11**
- Environment manager: **Conda**
- OS: Windows / Linux compatible

A dedicated Conda environment is recommended.

#### Create environment

```bash
conda create -n rul-prediction python=3.11
conda activate rul-prediction

# Install core dependencies
pip install numpy pandas matplotlib seaborn scikit-learn tqdm
pip install torch torchvision torchaudio
```

### 2. Hardware
- CPU: Multi-core processor
- RAM: ≥ 16 GB recommended
- GPU: Optional (CUDA-enabled GPU improves training speed)


---

## Project Structure & Execution

### 1. Repository Structure
```
├── data/
│ ├── raw/ # Raw FEMTO CSV files (downloaded from NASA)
│ └── processed/
│ └── femto_features/ # FFT features, manifest, metadata
├── src/
│ └── preprocessing/
│ └── preprocess_and_dataset.py
├── notebooks/
│ ├── 00-exploration.ipynb # Data exploration & validation
│ └── 01-baseline-model.ipynb # Baseline HI model
├── experiments/
│ └── <baseline_number>/ # Logs, checkpoints, plots
├── environment.yml
├── requirement.txt
└── README.md
```


---

### 2. Execution Order

The project is run in the following order:

#### Step 1 - Download Dataset

Download the FEMTO Bearing Dataset from [NASA](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/) and place it under: `data/raw/FEMTOBearingDataSet/`

---

#### Step 2 - Preprocessing

Run the [preprocessing script](https://github.com/samuel-olaleye/rul-prediction-signalprocessing-deeplearning/blob/main/src/preprocessing/preprocess_and_dataset.py) to extract FFT features and build the manifest:

```bash
python src/preprocessing/preprocess_and_dataset.py
```
This produces:
- FFT feature .npy files
- manifest.csv
- Optional metadata and summaries

---

#### Step 3 - Data Exploration
Open and run [exploration notebook](https://github.com/samuel-olaleye/rul-prediction-signalprocessing-deeplearning/blob/main/notebooks/00-exploration.ipynb)
This notbook:
- Validates preprocessing
- Visualizes degradation
- Confirms RUL and HI behavior

---

#### Step 4 - Baseline Modelling
Open and run the [baseline-model notebook](https://github.com/samuel-olaleye/rul-prediction-signalprocessing-deeplearning/blob/main/notebooks/01-baseline-model.ipynb)

This trains and evaluates the baseline CNN for absolute HI prediction.

---
## Preprocessing Pipeline

Preprocessing is handled by: [src/preprocessing/preprocess_and_dataset.py](https://github.com/samuel-olaleye/rul-prediction-signalprocessing-deeplearning/blob/main/src/preprocessing/preprocess_and_dataset.py)


### 1. Design Principles

- No normalization during preprocessing  
- No shuffling of data to preserve data degradation 
- All labels derived **deterministically**  
- Clear separation between preprocessing and training  

This ensures reproducibility and avoids leakage or implicit assumptions.

---

### 2. Signal Processing

For each CSV file:

1. Load vibration signal robustly (header/no-header safe)
2. Select the primary accelerometer channel
3. (Optional) downsampling
4. Compute real FFT (rFFT)
5. Extract log-magnitude spectrum: `feature = log(1 + |FFT|)`
6. Truncate or zero-pad to **512 frequency bins**

#### Why FFT?

- Bearing faults manifest as **frequency-domain energy changes**
- FFT provides compact, physically meaningful representations
- Fixed-length features are compatible with CNN-based models

---

### 3. Feature Storage

- Each CSV → one `.npy` feature file  
- Directory structure mirrors the raw data  
- No aggregation or averaging across time  

This preserves **maximum temporal resolution** for downstream modeling.

---

## Manifest Construction

A central artifact of the pipeline is `manifest.csv`, which contains:

| Column       | Meaning |
|-------------|--------|
| `src`        | Path to original CSV |
| `npy`        | Path to extracted FFT feature |
| `bearing_id` | Bearing identifier (folder name) |
| `file_index` | Temporal index within bearing |
| `rul`        | Remaining Useful Life (file steps) |
| `rul_norm`   | Normalized RUL (EDA/debug only) |
| `HI`         | Health Index (EDA/debug only) |

### RUL Definition

For each bearing: `RUL = max(file_index) − current(file_index)`


This represents **distance to failure**, not absolute time.

---

## Exploration & Data Understanding

Exploratory analysis is performed in: [notebooks/00-exploration.ipynb](https://github.com/samuel-olaleye/rul-prediction-signalprocessing-deeplearning/blob/main/notebooks/00-exploration.ipynb)


This notebook:

- Validates preprocessing correctness  
- Visualizes degradation trajectories  
- Confirms feature quality  
- Demonstrates FFT evolution over bearing life  
- Verifies RUL and Health Index behavior  

### Key observations

- Bearings exhibit **distinct degradation lengths**
- FFT energy patterns evolve meaningfully over time
- Health Index decreases monotonically from healthy → failed
- No data leakage when splitting by bearing

---

## Modeling Approach (Baseline)

Baseline modeling is implemented in: [notebooks/01-baseline-model.ipynb](https://github.com/samuel-olaleye/rul-prediction-signalprocessing-deeplearning/blob/main/notebooks/01-baseline-model.ipynb)


### 1. Learning Target

The baseline model predicts: `Absolute Health Index (HI) ∈ [0, 1]`


Reason for this choice:

- HI is smoother than raw RUL
- HI learning is more numerically stable
- RUL can later be reconstructed from HI trends

---

### 2. Temporal Modeling

- Sliding windows of length **T = 10**
- Each sample contains **T consecutive FFT frames**
- Windows never cross bearing boundaries

---

### 3. Model Architecture

- 1D CNN over concatenated temporal–frequency features
- Convolution → pooling → global aggregation
- Sigmoid output for HI

This model is **minimal by design** and serves as a defensible baseline.

---

## Train / Validation Strategy

- Bearing-wise split using `GroupShuffleSplit`
- No bearing appears in both train and validation
- No random shuffling within bearings

This preserves the **physical realism** of the prognostics task.

---

## Baseline Results & Limitations

### Observed behavior

- Training is stable
- Loss decreases initially
- Validation MAE plateaus early
- Predictions collapse toward the mean HI (~0.5)

This behavior is **expected** for this baseline and indicates:

- Absolute HI is **weakly supervised** (derived, not measured)
- No explicit fault labels
- Single-scale FFT features
- No time–frequency localization
- Early degradation signatures are subtle
- Model capacity is intentionally limited
- No long-range temporal memory
- HI is monotonic by construction

The model learns the **average HI** that minimizes L1 loss under bearing-wise generalization.

### Interpretation

This is only a **reference baseline**, establishing:

- Correct data handling
- Correct splitting strategy
- Absence of leakage
- Need for richer learning signals

---

## Planned Next Steps

The following improvements are planned and justified:

### 1. ΔHI (Health Index Change) Learning

- Predict change in HI instead of absolute HI
- Emphasizes degradation rate
- Reduces cumulative bias

### 2. Temporal Models

- Temporal Convolutional Networks (TCN)
- LSTM / GRU comparisons
- Longer temporal receptive fields

### 3. Feature Augmentation

- Time-domain statistics
- Multi-resolution FFT
- Optional wavelet transforms

### 4. RUL Reconstruction

- Integrate ΔHI predictions to estimate failure time
- Bearing-wise extrapolation
- Compare against true RUL

### 5. Evaluation Enhancements

- Bearing-level error metrics
- Failure-time prediction error
- Uncertainty analysis

---

## Project Status

**Current stage:**

- Data preprocessing complete  
- Exploration complete  
- Baseline model implemented  
- Research-grade pipeline established  

**Next milestone:**  
ΔHI learning and temporal modeling

---

## Intended Use

This project is designed for:

- Graduate-level research
- Prognostics and Health Management (PHM)
- Machine learning applied to mechanical systems
- Academic supervision and extension

---

## Acknowledgements

- NASA Prognostics Center of Excellence (PCoE)
- FEMTO-ST Institute
- PHM Society datasets


