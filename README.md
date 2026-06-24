# HMA DEM Void Filling — IIT Jammu Research Project

Filling voids in the **High Mountain Asia (HMA) 8m DEM** over the Western Himalaya using ICESat-2 supervised machine learning and classical methods.

**Region:** Western Himalayas — Manali/HP (tile-503), IIT Jammu (tile-468), Uttarakhand (tile-570)  
**Institution:** IIT Jammu  
**HMA DEM:** [NSIDC HDMA8M.001](https://nsidc.org/data/hdma8m) — 8m Albers equal-area, ~46–88% void in study tiles

---

## Methods — What Worked

| Method | Description | Void MAE | vs Baseline |
|--------|-------------|----------|-------------|
| **GBM + ALOS** | ICESat-2 supervised HistGradientBoosting, ALOS AW3D30 reference | **7.06 m** | **41% better** |
| **DSF + ALOS** | Delta Surface Fill, block-wise bias extrapolation | 9.31 m | 22% better |
| **GBM + Copernicus** | Same GBM model, Copernicus GLO-30 reference | 10.82 m | 10% better |
| **DSF + Copernicus** | DSF with Copernicus reference | ~11 m | ~8% better |
| *Copernicus bilinear (baseline)* | *Simple bilinear interpolation into voids* | *12.00 m* | *—* |

All outputs validated against **ICESat-2 ATL06** laser altimetry (quality flag = 0).  
Datum: WGS84 ellipsoidal (HMA native) + EGM2008 orthometric conversion applied.

---

## Methods — What Did NOT Work (Deep Learning / SR)

We attempted several deep learning approaches. All of them **failed to outperform the simple Copernicus bilinear baseline** on void pixels and are kept here purely for documentation and reproducibility.

### CRPAG (CNN Void Fill)
- **Void MAE: 421.69 m** — catastrophic failure
- The model was designed for a different input resolution and domain; it produced physically impossible elevations in void regions.
- Kept in: `CRPAG-Code-of-Computer-Vision-for-DEM-void-filling-main/`

### DS-HAT (Deep Super-Resolution, 4× Copernicus 30m → 8m)
- **Void MAE: 19.34 m** — worse than both the baseline (12.00 m) and GBM (7.06 m)
- **What went wrong:**
  1. **Wrong approach for void filling** — SR upscales an existing DEM to finer resolution, but in void regions there is *no* source elevation to upscale. The model hallucinates elevation in voids based on surrounding texture.
  2. **Multiple implementation bugs found and fixed** across 4 versions (v1–v4): wrong model architecture (global vs. window attention), wrong support channels fed as input, and a ~38m datum artifact that made early results *appear* good but was actually the model predicting a near-constant offset, not real terrain.
  3. Even after all bugs were fixed (v4, correct architecture + correct support channels), the void MAE remained 19.34 m — the model cannot reliably predict missing terrain it has never seen.
- Kept in: `Final_1/step3_dshat_sr_validation/`, `Super_Resolution_Code_DEM_DSHAT.ipynb`

### SRGAN / ESRGAN / CED-GAN (GAN Super-Resolution)
- **SRGAN Void MAE: 77.74 m**, bias: +59 m — failed
- **What went wrong:**
  1. Same fundamental issue as DS-HAT — GANs trained to upscale valid DEM pixels cannot fill voids where there is no low-resolution input.
  2. Fine-tuning on Himalayan tiles produced marginal improvements over the generic pre-trained model (77.74 m vs 79.5 m) — the domain gap was not the primary problem.
  3. ESRGAN and CED-GAN were not fully validated but showed similar behaviour during training.
- Kept in: `DEM SR/srgan/`, `DEM SR/esrgan/`, `DEM SR/cedgan/`

### Why Deep Learning Failed Here

Super-resolution is the **wrong tool for void filling**. SR assumes a low-resolution version of the target exists and upscales it. In HMA voids, there is genuinely **no information** — the radar failed to acquire any data. SR models trained on valid pixels cannot extrapolate into regions of completely missing data without hallucinating.

The correct approach for void filling is to use an **independent reference DEM** (ALOS AW3D30) that has data everywhere, combined with a method (GBM or DSF) that learns the systematic bias between the reference and the trusted HMA pixels, then propagates that correction into the voids.

---

## Key Findings

- **ALOS AW3D30 beats Copernicus GLO-30** as a void-fill reference in this region. ALOS uses optical stereo photogrammetry (PRISM sensor), not L-band radar. Copernicus uses TanDEM-X X-band InSAR which suffers from layover, shadow and phase-unwrapping errors on steep Himalayan slopes — exactly where HMA has its largest voids.
- **GBM beats DSF** — GBM trained on ICeSat-2 void points reduces residual bias to −1.49 m; DSF's coarse 125-block smoothing leaves +6.98 m residual in large void interiors.
- **Datum correction is implicit in GBM/DSF** — both methods automatically absorb the EGM96-vs-WGS84 geoid offset (~35 m for ALOS, ~26 m for Copernicus) through the ICeSat-2 training target `y = h_li − ref`. Explicitly pre-correcting the datum changes DSF output by < 0.001 m (proven algebraically and empirically).
- **Deep learning is not competitive** for this task with current training data and void coverage.

---

## Repository Structure

```
├── tile503_mac_methods.py        # Main void fill: DSF + GBM + ALOS/Copernicus (tile-503)
├── tile503_fabdem_gbm.py         # DSF + GBM with FABDEM reference (tile-503)
├── tile503_clean_region.py       # Clip sub-region, DSF+GBM, EGM2008 output
├── tile468_jammu_void_fill.py    # IIT Jammu region (tile-468) void fill
├── validate_all_methods.py       # Validation vs ICeSat-2 for all outputs
├── windows_setup_and_run.bat     # One-click Windows setup + run
│
├── CRPAG-Code-of-Computer-Vision-for-DEM-void-filling-main/
│   └── run_crpag.py              # ⚠ FAILED — 421m void MAE, kept for reference
│
├── DEM SR/                       # ⚠ FAILED SR experiments — kept for documentation
│   ├── srgan/                    # SRGAN: 77.74m void MAE
│   ├── esrgan/                   # ESRGAN: not fully validated
│   └── cedgan/                   # CED-GAN: not fully validated
│
├── Final_1/
│   ├── step1_void_filling/       # Early CRPAG + classical fill experiments
│   ├── step2_data_alignment/     # CRS alignment utilities
│   └── step3_dshat_sr_validation/# ⚠ DS-HAT: 19.34m void MAE, worse than baseline
│
└── clip_503/                     # Outputs: clean sub-region void fills + EGM2008
```

---

## Input Data Required (not in repo — too large)

| File | Size | Source |
|------|------|--------|
| `HMA_DEM8m_MOS_20170716_tile-503.tif` | ~300 MB | [NSIDC](https://nsidc.org/data/hdma8m) |
| `tile503_ALOS.tif` | 309 MB | [OpenTopography AW3D30](https://portal.opentopography.org) |
| `HMA/Copernicus_GLO30_tile503.tif` | 166 MB | [Copernicus DEM](https://spacedata.copernicus.eu) |
| `icesat2/ATL06_*.h5` | ~14 files | [NSIDC ICESat-2](https://nsidc.org/data/atl06) |

---

## Full Validation Results (tile-503, vs ICeSat-2, VOID pixels only)

| Method | N pts | Bias | MAE | RMSE | Notes |
|--------|-------|------|-----|------|-------|
| **GBM + ALOS** | 41,310 | −1.49 m | **7.06 m** | 16.25 m | Best overall |
| DSF + ALOS | 41,310 | +6.98 m | 9.31 m | 21.94 m | |
| GBM + Copernicus | 41,310 | −0.86 m | 10.82 m | 19.82 m | |
| *Copernicus bilinear (baseline)* | — | +1.72 m | *12.00 m* | *22.79 m* | *Baseline* |
| DS-HAT SR (v4, all bugs fixed) | 7,118 | −1.68 m | 19.34 m | 38.62 m | ⚠ Worse than baseline |
| SRGAN (Himalayan fine-tuned) | 8,568 | +59.35 m | 77.74 m | 158.30 m | ⚠ Failed |
| CRPAG CNN | 2,337,163 | +359 m | 421.69 m | 506.44 m | ⚠ Catastrophic failure |

---

## Usage

```bash
# Set up environment
python -m venv .venv312 && source .venv312/bin/activate
pip install rasterio scipy scikit-learn h5py pandas numpy requests earthaccess

# Run void fill on tile-503 (ALOS + Copernicus, DSF + GBM)
python tile503_mac_methods.py

# Validate all outputs vs ICeSat-2
python validate_all_methods.py

# Clean sub-region with EGM2008 datum output
python tile503_clean_region.py
```

---

## Citation

If using this code or results, please cite:
- Shean et al. (2016) — HMA DEM: *An automated, open-source pipeline for mass production of digital elevation models (DEMs) from very-high-resolution commercial stereo satellite imagery*
- Smith et al. (2019) — ICESat-2 ATL06: *Land ice height*
- JAXA (2021) — ALOS World 3D (AW3D30)
