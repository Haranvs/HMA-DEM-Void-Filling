# Step 2 — Data Alignment & Input Preparation

## What Was Done
All input datasets were reprojected and resampled to a common 8m grid
(Albers Equal Area projection, matching the HMA DEM native CRS).
This ensures pixel-perfect alignment before the SR model can use them.

## Files in This Folder

| File | Description |
|------|-------------|
| Copernicus_30m_input.tif | Input: Copernicus GLO-30 DEM (30m resolution) |
| Copernicus_aligned_to_8m.tif | Copernicus bilinear-resampled to 8m grid |
| HMA_8m_reference_grid.tif | Reference grid defining output CRS/extent/resolution |
| Sentinel2_B2_Blue_aligned_8m.tif | S2 Band 2, aligned to 8m |
| Sentinel2_B3_Green_aligned_8m.tif | S2 Band 3, aligned to 8m |
| Sentinel2_B4_Red_aligned_8m.tif | S2 Band 4, aligned to 8m |
| Sentinel2_B8_NIR_aligned_8m.tif | S2 Band 8 NIR, aligned to 8m |
| alignment_script.py | Script used for reprojection |

## Grid Specification
- CRS: Albers Equal Area (HMA native)
- Resolution: 8m × 8m
- Extent: Matches HMA 8m DEM (4332 × 4324 pixels)
- All inputs aligned using rasterio.reproject (memory-efficient, no rioxarray)

## Why Not Just Use Bilinear Upsampling?
Copernicus bilinear to 8m achieves MAE = 25.48m vs ICESat-2.
The DS-HAT model targets to beat this by learning terrain structure.
