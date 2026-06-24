"""
run_step4_hybrid.py — Build Final Hybrid DEM v2
================================================
Priority hierarchy (per pixel):
  1. Original valid HMA (weight=1.0, MAE~4.3m original quality)
  2. DS-HAT v4bc SR         (weight=0.85 in void regions)
  3. Copernicus bilinear    (weight=0.60 fallback)
  4. Feature-Fused fill     (weight=0.30 last resort)

Also saves a source_map.tif coding which layer filled each pixel:
  1=Original HMA  2=DS-HAT v4bc  3=Copernicus  4=Feature-Fused

Run:
    cd /Users/haranvs/Downloads/IITJ && source venv/bin/activate
    python /Users/haranvs/Downloads/Claude_IITJ/scripts/run_step4_hybrid.py 2>&1 | tee /Users/haranvs/Downloads/Claude_IITJ/logs/step4_hybrid.log
"""
import sys, json, gc, warnings, time
from pathlib import Path
warnings.filterwarnings('ignore')

import numpy as np
import rasterio
from rasterio.warp import reproject as rio_reproject
from rasterio.enums import Resampling

IITJ     = Path('/Users/haranvs/Downloads/IITJ')
AREA     = IITJ / 'area'
SR_DIR   = IITJ / 'sr_pipeline'
OUT      = Path('/Users/haranvs/Downloads/Claude_IITJ')

ORIG_PATH    = AREA   / 'Clipped_HMA.tif'
SR_V4BC_PATH = OUT    / 'outputs' / 'SR_v4bc_Output_AREA_8m.tif'
COP_PATH     = AREA   / 'Copernicus_GLO30.tif'
FF_PATH      = SR_DIR / 'HMA_8m_FeatureFused_BiasCorrected.tif'

HYBRID_OUT   = OUT / 'outputs' / 'HMA_Hybrid_v2_Final.tif'
SRCMAP_OUT   = OUT / 'outputs' / 'HMA_Hybrid_v2_source_map.tif'


def load_aligned(path, T, C, H, W, res=Resampling.bilinear):
    out = np.empty((H,W), dtype='float32')
    with rasterio.open(str(path)) as s:
        rio_reproject(source=rasterio.band(s,1), destination=out,
                      src_transform=s.transform, src_crs=s.crs,
                      dst_transform=T, dst_crs=C, resampling=res,
                      src_nodata=s.nodata, dst_nodata=np.nan)
    return out


if __name__ == '__main__':
    print(f'Step 4 (Hybrid DEM v2) started: {time.strftime("%Y-%m-%d %H:%M:%S")}')
    print('='*65)
    for label, p in [('Original HMA',   ORIG_PATH),
                      ('DS-HAT v4bc',    SR_V4BC_PATH),
                      ('Copernicus',     COP_PATH),
                      ('Feature-Fused',  FF_PATH)]:
        ok = p.exists()
        sz = f'{p.stat().st_size/1e6:.0f}MB' if ok else 'MISSING'
        print(f'  {"OK" if ok else "MISS":<5} {label:<20} {sz}')
        if not ok: print('MISSING — abort'); exit(1)

    # Reference grid from Feature-Fused (most complete coverage)
    with rasterio.open(str(FF_PATH)) as ref:
        T, C, H, W = ref.transform, ref.crs, ref.height, ref.width
        profile = ref.profile.copy()
    print(f'\nGrid: {H}×{W}  ({H*W/1e6:.1f}M pixels)')

    print('Loading layers...')
    orig = load_aligned(ORIG_PATH,   T, C, H, W); gc.collect()
    sr   = load_aligned(SR_V4BC_PATH,T, C, H, W); gc.collect()
    cop  = load_aligned(COP_PATH,    T, C, H, W); gc.collect()
    ff   = load_aligned(FF_PATH,     T, C, H, W); gc.collect()

    # Valid masks
    def valid(arr): return np.isfinite(arr) & (arr > -1000) & (arr < 9000)
    m_orig = valid(orig)
    m_sr   = valid(sr)
    m_cop  = valid(cop)
    m_ff   = valid(ff)

    print(f'  Original HMA coverage : {m_orig.mean():.1%}')
    print(f'  DS-HAT v4bc coverage  : {m_sr.mean():.1%}')
    print(f'  Copernicus coverage   : {m_cop.mean():.1%}')
    print(f'  Feature-Fused coverage: {m_ff.mean():.1%}')

    # Build hybrid — strict priority (no blending)
    hybrid   = np.full((H,W), np.nan, dtype='float32')
    src_map  = np.zeros((H,W), dtype='uint8')

    # Priority 4 → 3 → 2 → 1 (apply in reverse so highest priority overwrites)
    # Layer 4: Feature-Fused (last resort)
    mask4 = m_ff & ~m_orig
    hybrid[mask4]  = ff[mask4]; src_map[mask4] = 4

    # Layer 3: Copernicus (fallback where no SR and no original)
    mask3 = m_cop & ~m_orig & ~m_sr
    hybrid[mask3]  = cop[mask3]; src_map[mask3] = 3

    # Layer 2: DS-HAT v4bc (void regions where SR is valid)
    mask2 = m_sr & ~m_orig
    hybrid[mask2]  = sr[mask2]; src_map[mask2] = 2

    # Layer 1: Original HMA (always wins if valid)
    hybrid[m_orig] = orig[m_orig]; src_map[m_orig] = 1

    # Stats
    total_px = H * W
    n1 = int(src_map.sum() * 0 + (src_map==1).sum())
    n2 = int((src_map==2).sum())
    n3 = int((src_map==3).sum())
    n4 = int((src_map==4).sum())
    n0 = int((src_map==0).sum())

    print(f'\nHybrid DEM v2 coverage:')
    print(f'  Layer 1 (Original HMA)  : {n1:>10,}  ({n1/total_px:.1%})')
    print(f'  Layer 2 (DS-HAT v4bc)   : {n2:>10,}  ({n2/total_px:.1%})')
    print(f'  Layer 3 (Copernicus)    : {n3:>10,}  ({n3/total_px:.1%})')
    print(f'  Layer 4 (Feature-Fused) : {n4:>10,}  ({n4/total_px:.1%})')
    print(f'  Unfilled (NaN)          : {n0:>10,}  ({n0/total_px:.1%})')
    print(f'  Total coverage          : {(total_px-n0)/total_px:.1%}')
    print(f'  Hybrid range            : {np.nanmin(hybrid):.1f}–{np.nanmax(hybrid):.1f} m')

    # Save hybrid DEM
    profile.update(dtype='float32', count=1, nodata=np.nan,
                   compress='deflate', predictor=3,
                   tiled=True, blockxsize=256, blockysize=256)
    for k in ['_FillValue','missing_value']: profile.pop(k,None)
    HYBRID_OUT.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(str(HYBRID_OUT),'w',**profile) as dst:
        dst.write(hybrid, 1)

    # Save source map
    src_profile = profile.copy()
    src_profile.update(dtype='uint8', nodata=0, predictor=1)
    with rasterio.open(str(SRCMAP_OUT),'w',**src_profile) as dst:
        dst.write(src_map, 1)

    print(f'\nSaved: {HYBRID_OUT}  ({HYBRID_OUT.stat().st_size/1e6:.1f} MB)')
    print(f'Saved: {SRCMAP_OUT}  ({SRCMAP_OUT.stat().st_size/1e6:.1f} MB)')
    print('  Source map codes: 1=OrigHMA  2=DS-HAT_v4bc  3=Copernicus  4=FeatureFused')

    report = {'hybrid_v2': {'n_orig':n1,'n_dshat':n2,'n_cop':n3,'n_ff':n4,'n_nan':n0,
               'coverage_pct': round((total_px-n0)/total_px*100,2),
               'range_m': [round(float(np.nanmin(hybrid)),1), round(float(np.nanmax(hybrid)),1)]},
              'generated': time.strftime('%Y-%m-%d %H:%M:%S')}
    with open(str(OUT/'validation'/'step4_hybrid.json'),'w') as f:
        json.dump(report, f, indent=2)
    print(f'Step 4 complete: {time.strftime("%Y-%m-%d %H:%M:%S")}')
