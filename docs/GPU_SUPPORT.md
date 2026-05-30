# GPU Support Implementation

## Overview
The notebook now includes automatic GPU detection and acceleration support for both local execution and Kaggle environments.

## What Was Added

### 1. GPU Detection Cell (Cell 7)
- Automatically detects CUDA/GPU availability using PyTorch
- Falls back to nvidia-smi check if PyTorch not available
- Sets global `DEVICE` variable: "gpu" or "cpu"
- Stores device info in CONFIG dictionary for downstream use

**Detection Priority:**
1. PyTorch CUDA check (checks `torch.cuda.is_available()`)
2. nvidia-smi command check (CLI GPU detection)
3. Default to CPU if neither available

### 2. CV Training Cell (Cell 12)
Updated to use GPU when available:
```python
if DEVICE == "gpu" and USE_LIGHTGBM:
    lgb_params.update({
        "device": "gpu",
        "gpu_platform_id": 0,
        "gpu_device_id": 0,
    })
    print("LightGBM will use GPU acceleration")
else:
    lgb_params["n_jobs"] = -1
    print("LightGBM will use CPU (multi-threaded)")
```

**Behavior:**
- If GPU detected: LightGBM uses GPU acceleration for training
- If CPU only: LightGBM uses multi-threaded CPU (-1 jobs)
- HistGradientBoosting remains CPU-based (no GPU support in sklearn)

### 3. Mini-Sweep Cell (Cell 13)
- Tests 6 LightGBM parameter combinations
- Uses same GPU device configuration as CV
- Quick evaluation on fold 0 to save time while respecting GPU device settings

## Running on Kaggle

**For GPU Notebooks:**
- Simply upload the notebook to Kaggle GPU environment
- GPU detection will automatically enable GPU acceleration
- No code changes needed!

**For CPU Notebooks:**
- Notebook runs normally on CPU with multi-threaded LGBM
- All functionality preserved

## Running Locally

**With GPU (CUDA available):**
```bash
conda activate fsdl-text-recognizer-2022
jupyter notebook coderush26_hackathon_pipeline.ipynb
# Notebook will detect GPU and use it automatically
```

**Without GPU (CPU only):**
```bash
conda activate fsdl-text-recognizer-2022
jupyter notebook coderush26_hackathon_pipeline.ipynb
# Notebook will run on CPU with multi-threaded training
```

## Current Performance (Last Run)

- **Base Ensemble (50/50 LGBM+HGB):** OOF Macro F1 = 0.6962
- **Stacked Ensemble:** OOF Macro F1 = 0.7030 (+0.0068 improvement)
- **Submission:** 400 bags, exact format match with sample_submission.csv
- **Strategy Selected:** cv_stacking_meta (stacking improved performance)

## GPU Parameters

When GPU is detected, LightGBM uses these parameters:
- `device: "gpu"` - Use GPU for training
- `gpu_platform_id: 0` - Primary GPU platform
- `gpu_device_id: 0` - First GPU device

These can be modified in the CV training cell if you need to target a specific GPU.

## Fallback Behavior

The implementation is fully defensive:
- GPU detection errors are caught and logged
- Falls back to CPU automatically if GPU init fails
- Notebook runs to completion regardless of device availability
- No code changes needed to switch between GPU/CPU

## Dependencies

GPU acceleration requires:
- **PyTorch** (for GPU detection, not required for training)
- **CUDA Toolkit** (for Kaggle GPU support)
- **LightGBM** with GPU support (installed via pip)

All dependencies are handled in Cell 3 with automatic fallbacks.
