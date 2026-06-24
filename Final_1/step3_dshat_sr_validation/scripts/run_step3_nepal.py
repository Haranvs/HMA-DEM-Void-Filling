"""
run_step3_nepal.py — Generalization Test on Nepal (memory-safe crop)
=====================================================================
Uses a 3000×3000 pixel crop from tile-642 (covers ~24km×24km).
Full tile is 12500×12500 = 6.25GB support → OOM on MacBook Air.
3000×3000 crop = 144MB per channel × 10 = 1.44GB → manageable.

Checks whether the +37.994m AREA bias correction holds for Nepal.

Run:
    cd /Users/haranvs/Downloads/IITJ && source venv/bin/activate
    python /Users/haranvs/Downloads/Claude_IITJ/scripts/run_step3_nepal.py 2>&1 | tee /Users/haranvs/Downloads/Claude_IITJ/logs/step3.log
"""
import sys, json, gc, warnings, time
from pathlib import Path
warnings.filterwarnings('ignore')

_TORCH = '/Users/haranvs/Downloads/Projects/IITT/drone_extraction_project/venv/lib/python3.14/site-packages'
if _TORCH not in sys.path: sys.path.insert(0, _TORCH)

import numpy as np
from scipy.ndimage import sobel, uniform_filter, distance_transform_edt
import rasterio
from rasterio.warp import reproject as rio_reproject
from rasterio.enums import Resampling
from rasterio.windows import Window
import torch, torch.nn as nn, torch.nn.functional as F

IITJ  = Path('/Users/haranvs/Downloads/IITJ')
NEPAL = IITJ / 'Nepal'
NINP  = NEPAL / 'input'
OUT   = Path('/Users/haranvs/Downloads/Claude_IITJ')

MODEL_PATH = IITJ  / 'ds_hat_model_epoch150.pt'
TILE642    = NEPAL / 'HMA_DEM8m_MOS_20170716_tile-642.tif'   # 12500×12500, ref grid
COP_PATH   = NINP  / 'Copernicus_GLO30_Nepal.tif'
S2 = {'B3': NINP/'S2_B3_Green.tif',
      'B4': NINP/'S2_B4_Red.tif',
      'B8': NINP/'S2_B8_NIR.tif'}

SR_RAW = OUT / 'outputs' / 'SR_Nepal_crop_raw.tif'
SR_BC  = OUT / 'outputs' / 'SR_Nepal_crop_bc.tif'

AREA_BIAS  = 37.994
PATCH, OVERLAP = 64, 32
CROP = 3000   # pixels × pixels crop from centre of tile-642


# ── Exact architecture ─────────────────────────────────────────────────────
class WindowAttention(nn.Module):
    def __init__(self, dim=64, ws=4, heads=4, drop=0.1):
        super().__init__()
        self.ws=ws; self.norm=nn.LayerNorm(dim)
        self.attn=nn.MultiheadAttention(dim,heads,dropout=drop,batch_first=True)
    def forward(self,x):
        b,c,h,w=x.shape; ws=self.ws
        xp=F.pad(x,(0,(ws-w%ws)%ws,0,(ws-h%ws)%ws),mode='reflect')
        hp,wp=xp.shape[-2:]
        wins=xp.unfold(2,ws,ws).unfold(3,ws,ws)
        wins=wins.permute(0,2,3,4,5,1).contiguous().view(-1,ws*ws,c)
        out,_=self.attn(self.norm(wins),self.norm(wins),self.norm(wins),need_weights=False)
        out=out.view(b,hp//ws,wp//ws,ws,ws,c).permute(0,5,1,3,2,4).contiguous()
        return out.view(b,c,hp,wp)[:,:,:h,:w]

class CA(nn.Module):
    def __init__(self,dim=64,r=4):
        super().__init__(); h=max(dim//r,8)
        self.net=nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Conv2d(dim,h,1),
                                nn.GELU(),nn.Conv2d(h,dim,1),nn.Sigmoid())
    def forward(self,x): return x*self.net(x)

class RHAB(nn.Module):
    def __init__(self,dim=64,ws=4,heads=4,drop=0.1):
        super().__init__()
        self.win_attn=WindowAttention(dim,ws,heads,drop); self.norm2=nn.LayerNorm(dim)
        self.channel=CA(dim)
        self.ffn=nn.Sequential(nn.Conv2d(dim,dim*2,1),nn.GELU(),
                                nn.Dropout2d(drop),nn.Conv2d(dim*2,dim,1))
    def forward(self,x):
        x=x+self.win_attn(x); b,c,h,w=x.shape
        y=self.norm2(x.permute(0,2,3,1).contiguous()).permute(0,3,1,2).contiguous()
        x=x+self.channel(y); return x+self.ffn(x)

class WCA(nn.Module):
    def __init__(self,dim=64,ws=4,heads=4,drop=0.1):
        super().__init__()
        self.window_size=ws; self.q_norm=nn.LayerNorm(dim); self.kv_norm=nn.LayerNorm(dim)
        self.attn=nn.MultiheadAttention(dim,heads,dropout=drop,batch_first=True)
        self.proj=nn.Conv2d(dim,dim,1)
    def _w(self,x):
        b,c,h,w=x.shape; ws=self.window_size
        xp=F.pad(x,(0,(ws-w%ws)%ws,0,(ws-h%ws)%ws),mode='reflect')
        hp,wp=xp.shape[-2:]
        wins=xp.unfold(2,ws,ws).unfold(3,ws,ws)
        return wins.permute(0,2,3,4,5,1).contiguous().view(-1,ws*ws,c),hp,wp
    def forward(self,d,s):
        b,c,h,w=d.shape; ws=self.window_size
        q,hp,wp=self._w(d); kv,_,_=self._w(s)
        out,_=self.attn(self.q_norm(q),self.kv_norm(kv),self.kv_norm(kv),need_weights=False)
        out=out.view(b,hp//ws,wp//ws,ws,ws,c).permute(0,5,1,3,2,4).contiguous()
        return d+self.proj(out.view(b,c,hp,wp)[:,:,:h,:w])

class DS_HAT_DEM(nn.Module):
    def __init__(self,sc=10,dim=64,heads=4,ws=4,drop=0.1):
        super().__init__()
        self.dem_head=nn.Sequential(nn.Conv2d(1,dim,3,padding=1),nn.GELU(),
            nn.Conv2d(dim,dim,3,padding=1),nn.GELU(),nn.Conv2d(dim,dim,3,padding=1))
        self.dem_blocks=nn.Sequential(*[RHAB(dim,ws,heads,drop) for _ in range(4)])
        self.support_head=nn.Sequential(nn.Conv2d(sc,dim,3,padding=1),nn.GELU(),
            nn.Conv2d(dim,dim,3,padding=1),nn.GELU())
        self.cross_blocks=nn.ModuleList([WCA(dim,ws,heads,drop) for _ in range(2)])
        self.fuse=nn.Sequential(nn.Conv2d(dim*2,dim,1),nn.GELU(),
            nn.Conv2d(dim,dim,3,padding=1),nn.GELU(),nn.Conv2d(dim,1,3,padding=1))
    def forward(self,dem,sup):
        d=self.dem_blocks(self.dem_head(dem)); s=self.support_head(sup); x=d
        for b in self.cross_blocks: x=b(x,s)
        return dem+self.fuse(torch.cat([x,s],dim=1))


# ── Helpers ────────────────────────────────────────────────────────────────
def n298(arr):
    arr=np.asarray(arr,'float32')
    fin=arr[np.isfinite(arr)]
    if len(fin)==0: return np.zeros_like(arr)
    arr=np.nan_to_num(arr,nan=float(np.median(fin)),posinf=0.,neginf=0.)
    lo,hi=np.percentile(arr[np.isfinite(arr)],[2,98])
    if hi<=lo: return np.zeros_like(arr)
    return np.clip((arr-lo)/(hi-lo),0,1).astype('float32')

def fill_nn(arr):
    arr=np.asarray(arr,'float32'); bad=~np.isfinite(arr)
    if not bad.any(): return arr
    _,inds=distance_transform_edt(bad,return_indices=True)
    return arr[tuple(inds)].astype('float32')

def build_support(hma, b3, b4, b8, px=8.):
    z=fill_nn(hma)
    dx=sobel(z,axis=1,mode='nearest')/(8.*px)
    dy=sobel(z,axis=0,mode='nearest')/(8.*px)
    slope=np.degrees(np.arctan(np.hypot(dx,dy))).astype('float32')
    aspect=np.arctan2(dy,-dx).astype('float32')
    gx=np.gradient(z,px,axis=1); gy=np.gradient(z,px,axis=0)
    d2x=np.gradient(gx,px,axis=1); d2y=np.gradient(gy,px,axis=0)
    d2xy=np.gradient(gx,px,axis=0); p,q,r,sc,t=gx,gy,d2x,d2xy,d2y; eps=1e-6
    g2=p*p+q*q
    pc=((q*q*r-2*p*q*sc+p*p*t)/((g2+eps)**1.5)).astype('float32')
    prc=((p*p*r+2*p*q*sc+q*q*t)/((g2+eps)*(1+g2)**1.5+eps)).astype('float32')
    tpi=(z-uniform_filter(z,25,mode='nearest')).astype('float32')
    pad=np.pad(z,1,mode='edge')
    wins=np.lib.stride_tricks.sliding_window_view(pad,(3,3))
    tri=np.sqrt(np.nanmean((wins-z[...,None,None])**2,axis=(-2,-1))).astype('float32')
    e=1e-6
    ndvi=((b8-b4)/(b8+b4+e)).astype('float32')
    ndsi=((b3-b8)/(b3+b8+e)).astype('float32')
    ng=np.hypot(sobel(fill_nn(b8),axis=1,mode='nearest'),
                 sobel(fill_nn(b8),axis=0,mode='nearest')).astype('float32')
    tg=np.hypot(sobel(fill_nn(b4),axis=1,mode='nearest'),
                 sobel(fill_nn(b4),axis=0,mode='nearest')).astype('float32')
    nit=np.maximum(n298(ng),n298(tg)).astype('float32')
    return np.stack([n298(slope),n298(np.cos(aspect)),n298(np.sin(aspect)),
                      n298(pc),n298(prc),n298(tpi),n298(tri),
                      n298(ndvi),n298(ndsi),nit],axis=0).astype('float32')

def load_to_grid(src_path, T, C, H, W, res=Resampling.bilinear, nodata_val=None):
    out=np.empty((H,W),dtype='float32')
    with rasterio.open(str(src_path)) as s:
        nd=nodata_val if nodata_val is not None else s.nodata
        rio_reproject(source=rasterio.band(s,1),destination=out,
                      src_transform=s.transform,src_crs=s.crs,
                      dst_transform=T,dst_crs=C,resampling=res,
                      src_nodata=nd,dst_nodata=np.nan)
    return out

def metrics(pred, truth, label=''):
    m=np.isfinite(pred)&np.isfinite(truth)
    if m.sum()<10: return None
    p,t=pred[m].astype('float64'),truth[m].astype('float64'); e=p-t
    mae=float(np.mean(np.abs(e))); rmse=float(np.sqrt(np.mean(e**2)))
    bias=float(np.mean(e)); ss=float(np.sum((t-t.mean())**2))
    r2=float(1-np.sum(e**2)/ss) if ss>0 else float('nan')
    print(f'  {label} (n={m.sum():,}): '
          f'MAE={mae:.2f}m  RMSE={rmse:.2f}m  Bias={bias:+.2f}m  R2={r2:.4f}')
    return {'mae':mae,'rmse':rmse,'bias':bias,'r2':r2,'n':int(m.sum())}


if __name__ == '__main__':
    print(f'Step 3 (Nepal crop) started: {time.strftime("%Y-%m-%d %H:%M:%S")}')
    print(f'Crop size: {CROP}×{CROP} pixels = {CROP*8/1000:.0f}km × {CROP*8/1000:.0f}km at 8m')
    print('='*65)

    for label,p in [('Model',MODEL_PATH),('Tile-642',TILE642),
                     ('Nepal Cop',COP_PATH),('S2-B3',S2['B3']),
                     ('S2-B4',S2['B4']),('S2-B8',S2['B8'])]:
        ok=p.exists()
        print(f'  {"OK" if ok else "MISS"} {label}: {p.name}')
        if not ok: print('MISSING'); exit(1)

    # --- Get crop window from centre of tile-642
    with rasterio.open(str(TILE642)) as ref:
        FH,FW = ref.height, ref.width
        r0 = (FH-CROP)//2; c0 = (FW-CROP)//2    # centre crop
        win = Window(c0, r0, CROP, CROP)
        T   = ref.window_transform(win)           # 8m transform for crop
        C   = ref.crs
        profile = ref.profile.copy()
        hma_crop = ref.read(1, window=win).astype('float32')
        nd = ref.nodata
        if nd is not None: hma_crop[hma_crop==nd] = np.nan

    H, W = CROP, CROP
    print(f'Full tile: {FH}×{FW}  |  Crop window: rows[{r0}:{r0+CROP}] cols[{c0}:{c0+CROP}]')
    print(f'HMA crop range: {np.nanmin(hma_crop):.0f}–{np.nanmax(hma_crop):.0f}m  '
          f'valid={np.isfinite(hma_crop).mean():.1%}')

    # --- Reproject Copernicus and S2 onto crop grid
    print('Loading Copernicus onto crop grid...')
    cop = load_to_grid(COP_PATH, T, C, H, W); gc.collect()
    print(f'  Cop: {np.nanmin(cop):.0f}–{np.nanmax(cop):.0f}m')

    print('Loading S2 bands onto crop grid...')
    s2b3=load_to_grid(S2['B3'],T,C,H,W,res=Resampling.cubic,nodata_val=0); s2b3[s2b3==0]=np.nan
    s2b4=load_to_grid(S2['B4'],T,C,H,W,res=Resampling.cubic,nodata_val=0); s2b4[s2b4==0]=np.nan
    s2b8=load_to_grid(S2['B8'],T,C,H,W,res=Resampling.cubic,nodata_val=0); s2b8[s2b8==0]=np.nan
    gc.collect()
    print(f'  S2 valid: B3={np.isfinite(s2b3).mean():.1%}  '
          f'B4={np.isfinite(s2b4).mean():.1%}  B8={np.isfinite(s2b8).mean():.1%}')

    print('Building 10-channel support...')
    support = build_support(hma_crop, s2b3, s2b4, s2b8)
    del s2b3, s2b4, s2b8; gc.collect()
    mem_gb = support.nbytes / 1e9
    print(f'  Support: {support.shape}  ({mem_gb:.2f} GB)')

    # --- Load model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model  = DS_HAT_DEM().to(device)
    ckpt   = torch.load(str(MODEL_PATH), map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'], strict=True)
    model.eval()
    print(f'Model: {sum(p.numel() for p in model.parameters()):,} params')

    # --- Sliding window inference
    step   = PATCH - OVERLAP
    rows_i = list(range(0, max(H-PATCH+1,1), step))
    cols_i = list(range(0, max(W-PATCH+1,1), step))
    if rows_i[-1] != max(H-PATCH,0): rows_i.append(max(H-PATCH,0))
    if cols_i[-1] != max(W-PATCH,0): cols_i.append(max(W-PATCH,0))
    total  = len(rows_i) * len(cols_i)
    print(f'Patches: {total:,}  (~{total*0.03/60:.1f} min)')

    sr  = np.zeros((H,W), dtype='float32')
    cnt = np.zeros((H,W), dtype='float32')
    t0  = time.time(); done = 0
    with torch.no_grad():
        for r in rows_i:
            for c in cols_i:
                p = cop[r:r+PATCH, c:c+PATCH]
                if np.isnan(p).mean() > 0.5: done+=1; continue
                pm = float(np.nanmean(p)); ps = max(float(np.nanstd(p)), 1e-3)
                norm = np.nan_to_num((p-pm)/ps, nan=0.).astype('float32')
                inp  = torch.tensor(norm[None,None], dtype=torch.float32, device=device)
                sup  = torch.tensor(support[:,r:r+PATCH,c:c+PATCH][None],
                                     dtype=torch.float32, device=device)
                pred = model(inp,sup).squeeze().cpu().numpy()
                sr [r:r+PATCH, c:c+PATCH] += (pred*ps+pm).astype('float32')
                cnt[r:r+PATCH, c:c+PATCH] += 1.
                done += 1
                if done % 2000 == 0:
                    el=time.time()-t0; eta=el/done*(total-done)
                    print(f'  {done:,}/{total:,} ({done/total*100:.1f}%)  ETA={eta/60:.1f}m')

    v=cnt>0; sr[v]/=cnt[v]; sr[~v]=np.nan
    sr_bc = (sr + AREA_BIAS).astype('float32')
    del cop, support, cnt; gc.collect()
    print(f'Done in {(time.time()-t0)/60:.1f}min  '
          f'raw={np.nanmin(sr):.0f}–{np.nanmax(sr):.0f}m')

    # --- Save
    profile.update(dtype='float32', count=1, nodata=np.nan,
                   compress='deflate', predictor=3,
                   tiled=True, blockxsize=256, blockysize=256,
                   width=W, height=H, transform=T)
    for k in ['_FillValue','missing_value']: profile.pop(k,None)
    SR_RAW.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(str(SR_RAW),'w',**profile) as dst: dst.write(sr,1)
    with rasterio.open(str(SR_BC), 'w',**profile) as dst: dst.write(sr_bc,1)

    # --- Validate vs HMA ground truth
    orig_valid = np.isfinite(hma_crop) & (hma_crop>-1000) & (hma_crop<9000)
    void_mask  = ~orig_valid
    cop_nepal  = load_to_grid(COP_PATH, T, C, H, W)

    print('\n=== Pixel Validation vs Nepal tile-642 HMA Ground Truth ===')
    m_raw = metrics(sr,       hma_crop, 'DS-HAT raw')
    m_bc  = metrics(sr_bc,    hma_crop, f'DS-HAT +{AREA_BIAS:.2f}m correction')
    m_cop = metrics(cop_nepal, hma_crop, 'Copernicus bilinear')

    nepal_raw_bias = m_raw['bias'] if m_raw else float('nan')
    area_raw_bias  = 19.981   # from v4 pixel validation (vs HMA)
    print(f'\nBias comparison (both vs HMA ground truth):')
    print(f'  AREA  raw bias: +{area_raw_bias:.2f}m')
    print(f'  Nepal raw bias: {nepal_raw_bias:+.2f}m')
    print(f'  Difference    : {nepal_raw_bias - area_raw_bias:+.2f}m')
    if abs(nepal_raw_bias - area_raw_bias) < 15:
        verdict = 'Bias is CONSISTENT → AREA correction transfers to Nepal'
    else:
        verdict = f'Bias differs by {abs(nepal_raw_bias-area_raw_bias):.1f}m → Nepal needs recalibration'
    print(f'  Verdict: {verdict}')

    # Split void/non-void
    print('\nVoid/Non-void split:')
    metrics(sr_bc[~void_mask], hma_crop[~void_mask], f'DS-HAT bc — NON-VOID (n={(~void_mask).sum():,})')
    metrics(sr_bc[void_mask],  hma_crop[void_mask],  f'DS-HAT bc — VOID     (n={void_mask.sum():,})')
    metrics(cop_nepal[~void_mask], hma_crop[~void_mask], f'Copernicus  — NON-VOID')
    metrics(cop_nepal[void_mask],  hma_crop[void_mask],  f'Copernicus  — VOID')

    report = {
        'region': 'Nepal tile-642 centre crop (3000×3000 px, 24km×24km)',
        'area_bias_applied_m': AREA_BIAS,
        'nepal_raw_bias_vs_hma_m': nepal_raw_bias,
        'verdict': verdict,
        'pixel_metrics': {'dshat_raw': m_raw, 'dshat_bc': m_bc, 'copernicus': m_cop},
        'generated': time.strftime('%Y-%m-%d %H:%M:%S'),
    }
    out_json = OUT/'validation'/'step3_nepal.json'
    with open(str(out_json),'w') as f: json.dump(report,f,indent=2,default=str)
    print(f'\nSaved: {SR_RAW.name}, {SR_BC.name}, {out_json.name}')
    print(f'Step 3 complete: {time.strftime("%Y-%m-%d %H:%M:%S")}')
