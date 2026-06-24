# Step 3 — DS-HAT Super-Resolution + Full Validation

## What Was Done
A Dual-Stream Hybrid Attention Transformer (DS-HAT) was trained to super-resolve
the Copernicus GLO-30 DEM (30m) to 8m resolution, matching the HMA grid.
The model uses 10-channel terrain support (slope, aspect, curvature, TPI, TRI,
NDVI, NDSI, NIR texture) to guide the super-resolution process.

## Model Architecture
- Window Attention (window_size=4, heads=4) — local 4×4 pixel attention
- Channel Attention (Squeeze-Excitation) — channel-wise feature recalibration
- Cross-Attention (2 blocks) — DEM features attend to terrain support features
- Parameters: 347,521   Epochs: 150   Val-loss: 0.059433

## Files in This Folder

### Root
| File | Description |
|------|-------------|
| trained_model_epoch150.pt | Trained DS-HAT model weights |
| training_notebook.ipynb | Full training code (Google Colab) |
| project_log_full_history.md | Complete session log with all decisions |

### outputs/
| File | Description |
|------|-------------|
| SR_8m_raw.tif | Raw DS-HAT SR output (before datum correction) |
| SR_8m_bias_corrected.tif | +37.99m datum-aligned SR output (USE THIS) |
| Final_Hybrid_DEM.tif | Final DEM: OrigHMA + DS-HAT + FeatureFused |
| Final_Hybrid_source_map.tif | Pixel-level source (1=HMA 2=DSHAT 3=Cop 4=FF) |

### validation/
| File | Description |
|------|-------------|
| main_validation_figure.png | 4-panel: scatter, histogram, spatial map, MAE bar |
| comparison_table_all_methods.csv | All methods compared (for paper Table 1) |
| validation_report_full.json | Complete numerical results |
| analysis_void_nonvoid_split.* | DS-HAT vs Copernicus split by void/non-void |
| analysis_elevation_bias_figure.png | Bias per elevation band (1000m bands) |
| analysis_elevation_bias_report.json | Confirms global correction is justified |
| analysis_nepal_generalization.json | Generalization test on unseen Nepal tiles |
| analysis_ablation_figure.png | Contribution: architecture vs support channels |
| analysis_ablation_report.json | 13% arch + 87% support = full gain |

## Key Results (ICESat-2 Validated, n=21,032 points)

| Method | MAE | RMSE | R² |
|--------|-----|------|----|
| Copernicus bilinear (baseline) | 22.17m | 27.26m | 0.9986 |
| DS-HAT v4bc (ours) | **11.78m** | **25.67m** | **0.9988** |

DS-HAT beats Copernicus by 10.39m (47% improvement).

### By Pixel Type
| Region | DS-HAT | Copernicus | Winner |
|--------|--------|------------|--------|
| Non-void | 7.87m | 21.83m | ✓ DS-HAT |
| Void | 19.41m | 22.73m | ✓ DS-HAT |

### Final Hybrid DEM Coverage
- Original HMA: 35.0%
- DS-HAT fill: 52.5%
- Feature-Fused: 12.6%
- Total: **100% coverage**

## Bias Correction Note
The +37.99m correction aligns the HMA vertical datum to ICESat-2 WGS84
ellipsoidal heights. It is consistent across elevations (±3m for >3000m)
and confirmed stable across regions (Nepal differs by only 3.85m).
