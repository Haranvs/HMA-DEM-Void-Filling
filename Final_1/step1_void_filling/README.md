# Step 1 — DEM Void Filling (Feature-Fused Method)

## What Was Done
The original HMA 8m DEM (Clipped_HMA.tif) has large voids (cloud/snow gaps,
radar shadowing) covering 65% of the study area in Manali/Lahaul-Spiti.
A Feature-Fused method was applied to fill these voids using surrounding valid
pixels weighted by distance and terrain context.

## Files in This Folder

| File | Description |
|------|-------------|
| HMA_original_with_voids.tif | Input: original HMA 8m DEM with NaN voids |
| HMA_8m_VoidFilled_FeatureFused.tif | Output: void-filled 8m DEM |
| ICESat2_validation_report.json | Quantitative validation vs ICESat-2 ATL06 |
| ICESat2_validation_figure.png | Scatter plot + error histograms |
| ICESat2_validation_points.csv | All 8,568 ICESat-2 validation points |
| Advanced_FeatureFused_DEM_VoidFilling.ipynb | Method notebook |

## Key Results (ICESat-2 Validated)
- Non-void pixels: MAE = 4.3m, R² = 0.9998 (original HMA quality preserved)
- Void pixels filled: MAE = 72.1m, RMSE = 132m, R² = 0.967
- Void coverage: 65% of study area filled

## Study Area
Manali / Lahaul-Spiti, NW Indian Himalayas
WGS84: N=32.483, S=32.208, W=77.062, E=77.423
