# HMA DEM Void Filling — IIT Jammu Research Project

Filling voids in the **High Mountain Asia (HMA) 8m DEM** over the Western Himalaya using ICESat-2 supervised machine learning and classical spatial methods.

**Region:** Western Himalayas — Manali/HP (tile-503), IIT Jammu (tile-468), Uttarakhand (tile-570)  
**Institution:** IIT Jammu  
**HMA DEM:** [NSIDC HDMA8M.001](https://nsidc.org/data/hdma8m) — 8m Albers equal-area, ~46–88% void in study tiles

---

## Methods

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

## Key Findings

- **ALOS AW3D30 beats Copernicus GLO-30** as a reference DEM in this region. ALOS uses optical stereo photogrammetry (PRISM sensor), not radar. Copernicus uses TanDEM-X X-band InSAR which suffers from layover, shadow, and phase-unwrapping errors on steep Himalayan slopes — exactly where HMA has its largest voids.
- **GBM beats DSF** — GBM trained directly on ICeSat-2 void-region points achieves residual bias −1.49 m; DSF's coarse block smoothing leaves +6.98 m residual in large void interiors.
- **Datum correction is implicit** — GBM and DSF both automatically absorb the EGM96-vs-WGS84 geoid offset (~35 m for ALOS, ~26 m for Copernicus) through the ICeSat-2 training target y = h_li − ref.

---

## Repository Structure

```
├── tile503_mac_methods.py     # Main void fill: DSF + GBM + ALOS/Copernicus (tile-503)
├── tile503_fabdem_gbm.py      # DSF + GBM with FABDEM reference (tile-503)
├── tile503_clean_region.py    # Clip sub-region, DSF+GBM, EGM2008 output
├── tile468_jammu_void_fill.py # IIT Jammu region (tile-468) void fill
├── validate_all_methods.py    # Validation vs ICeSat-2 for all outputs
├── windows_setup_and_run.bat  # One-click Windows setup + run
├── Final_1/
│   ├── step1_void_filling/    # Early void fill experiments
│   └── step2_data_alignment/  # CRS alignment utilities
└── clip_503/                  # Outputs: clean sub-region void fills + EGM2008 TIFs
```

---

## Input Data Required (not in repo — too large)

| File | Size | Source |
|------|------|--------|
| HMA_DEM8m_MOS_20170716_tile-503.tif | ~300 MB | [NSIDC](https://nsidc.org/data/hdma8m) |
| tile503_ALOS.tif | 309 MB | [OpenTopography AW3D30](https://portal.opentopography.org) |
| HMA/Copernicus_GLO30_tile503.tif | 166 MB | [Copernicus DEM](https://spacedata.copernicus.eu) |
| icesat2/ATL06_*.h5 | ~14 files | [NSIDC ICeSat-2](https://nsidc.org/data/atl06) |

---

## Validation Results (tile-503, vs ICeSat-2, VOID pixels only)

| Method | N pts | Bias | MAE | RMSE |
|--------|-------|------|-----|------|
| **GBM + ALOS** | 41,310 | −1.49 m | **7.06 m** | 16.25 m |
| DSF + ALOS | 41,310 | +6.98 m | 9.31 m | 21.94 m |
| GBM + Copernicus | 41,310 | −0.86 m | 10.82 m | 19.82 m |
| Copernicus bilinear (baseline) | — | +1.72 m | 12.00 m | 22.79 m |

---

## Usage

```bash
python -m venv .venv312 && source .venv312/bin/activate
pip install rasterio scipy scikit-learn h5py pandas numpy requests earthaccess

python tile503_mac_methods.py   # run DSF + GBM void fill
python validate_all_methods.py  # validate vs ICeSat-2
python tile503_clean_region.py  # sub-region with EGM2008 output
```

---

## Citation

- Shean et al. (2016) — HMA DEM
- Smith et al. (2019) — ICeSat-2 ATL06
- JAXA (2021) — ALOS World 3D (AW3D30)
