# HMA DEM Void Filling — IIT Jammu Research Project

Filling voids in the **High Mountain Asia (HMA) 8m DEM** over the Western Himalaya using ICESat-2 supervised machine learning and classical methods.

**Region:** Western Himalayas — Manali/HP (tile-503), IIT Jammu (tile-468), Uttarakhand (tile-570)  
**Institution:** IIT Jammu  
**HMA DEM:** [NSIDC HDMA8M.001](https://nsidc.org/data/hdma8m) — 8m Albers equal-area, ~46–88% void in study tiles

---

## Methods Implemented

| Method | Description | Best Void MAE |
|--------|-------------|--------------|
| **GBM + ALOS** | ICESat-2 supervised HistGradientBoosting, ALOS AW3D30 reference | **7.06 m** |
| **GBM + Copernicus** | Same model, Copernicus GLO-30 reference | 10.82 m |
| **DSF + ALOS** | Delta Surface Fill, block-wise bias extrapolation | 9.31 m |
| **DSF + Copernicus** | DSF with Copernicus reference | ~11 m |
| **CRPAG (CNN)** | Computer vision void fill (baseline) | ~72 m |
| **DS-HAT SR** | Deep super-resolution (4× upscale Copernicus→8m) | 19.34 m |
| **SRGAN** | GAN-based super-resolution (Himalayan fine-tuned) | 77.74 m |

All outputs validated against **ICESat-2 ATL06** laser altimetry (quality flag = 0).  
Datum: WGS84 ellipsoidal (HMA native) + EGM2008 orthometric conversion applied.

---

## Key Findings

- **ALOS AW3D30 beats Copernicus GLO-30** in this region — ALOS uses optical stereo (PRISM), not L-band radar; Copernicus uses TanDEM-X X-band InSAR which suffers layover/shadow/phase-unwrapping errors in steep Himalayan terrain.
- **GBM beats DSF** — GBM learns the ~35m ALOS-vs-ICESat-2 datum offset implicitly via ICESat-2 training (residual bias −1.49m); DSF's coarse block smoothing leaves ~7m residual.
- **Datum correction is implicit in GBM/DSF** — both methods self-correct the EGM96-vs-WGS84 geoid offset (~35m for ALOS, ~26m for Copernicus) through the training target `h_li − ref`.
- **DS-HAT SR** produces visually sharp outputs but 19.34m void MAE — worse than GBM void fill for accuracy.

---

## Repository Structure

```
├── tile503_mac_methods.py        # Main void fill: DSF + GBM + ALOS/Copernicus (tile-503)
├── tile503_fabdem_gbm.py         # DSF + GBM with FABDEM reference (tile-503)
├── tile503_clean_region.py       # Clip sub-region, DSF+GBM, EGM2008 output
├── tile468_jammu_void_fill.py    # IIT Jammu region (tile-468) void fill
├── validate_all_methods.py       # Validation vs ICESat-2 for all outputs
├── windows_setup_and_run.bat     # One-click Windows setup + run
├── CRPAG-Code-of-Computer-Vision-for-DEM-void-filling-main/
│   ├── run_crpag.py              # CRPAG CNN void fill (adapted)
│   └── CRPAG Code for Void Filling.ipynb
├── DEM SR/                       # Super-resolution experiments
│   ├── srgan/                    # SRGAN Himalayan fine-tuned
│   ├── esrgan/                   # ESRGAN experiments
│   └── cedgan/                   # CED-GAN experiments
├── Final_1/                      # DS-HAT pipeline steps
│   ├── step1_void_filling/       # CRPAG + classical fill
│   ├── step2_data_alignment/     # CRS alignment utilities
│   └── step3_dshat_sr_validation/# DS-HAT validation scripts
└── clip_503/                     # Output: clean sub-region void fills + EGM2008
```

## Input Data Required (not in repo — too large)

| File | Size | Source |
|------|------|--------|
| `HMA_DEM8m_MOS_20170716_tile-503.tif` | ~300 MB | [NSIDC](https://nsidc.org/data/hdma8m) |
| `tile503_ALOS.tif` | 309 MB | [OpenTopography AW3D30](https://portal.opentopography.org) |
| `HMA/Copernicus_GLO30_tile503.tif` | 166 MB | [Copernicus DEM](https://spacedata.copernicus.eu) |
| `icesat2/ATL06_*.h5` | ~14 files | [NSIDC ICESat-2](https://nsidc.org/data/atl06) |

## Validation Results (tile-503, vs ICESat-2, VOID pixels only)

| Method | N pts | Bias | MAE | RMSE |
|--------|-------|------|-----|------|
| GBM + ALOS | 41,310 | −1.49 m | **7.06 m** | 16.25 m |
| DSF + ALOS | 41,310 | +6.98 m | 9.31 m | 21.94 m |
| GBM + Copernicus | 41,310 | −0.86 m | 10.82 m | 19.82 m |
| Copernicus bilinear (baseline) | — | +1.72 m | 12.00 m | 22.79 m |

## Usage

```bash
# Set up environment
python -m venv .venv312 && source .venv312/bin/activate
pip install rasterio scipy scikit-learn h5py pandas numpy requests earthaccess

# Run void fill on tile-503 (ALOS + Copernicus, DSF + GBM)
cd /path/to/IITJ
python tile503_mac_methods.py

# Validate all outputs
python validate_all_methods.py

# Clean sub-region with EGM2008 output
python tile503_clean_region.py
```

## Citation

If using this code or results, please cite:
- Shean et al. (2016) — HMA DEM: *An automated, open-source pipeline for mass production of digital elevation models (DEMs) from very-high-resolution commercial stereo satellite imagery*
- Smith et al. (2019) — ICESat-2 ATL06: *Land ice height*
- JAXA (2021) — ALOS World 3D (AW3D30)
