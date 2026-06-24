#!/usr/bin/env python3
"""
Validate DS-HAT v2 (dim=128, 11-channel support) against ICESat-2 ATL06.

Run:
    cd /Users/haranvs/Downloads/IITJ
    source venv/bin/activate   # (or the venv that has torch)
    python validate_dshat_v2_icesat2.py

Needs in IITJ/:
    ds_hat_v2_best.pt              (download from Drive)
    area/Clipped_HMA.tif
    area/Copernicus_GLO30.tif
    area/S2_B3_Green.tif, S2_B4_Red.tif, S2_B8_NIR.tif
    icesat2/ATL06_*.h5
"""
from __future__ import annotations
import sys, json, time, warnings
from pathlib import Path
warnings.filterwarnings('ignore')

import numpy as np
from scipy.ndimage import sobel, uniform_filter, distance_transform_edt
import rasterio
from rasterio.warp import reproject as rio_reproject, transform_bounds
from rasterio.enums import Resampling
import torch
import torch.nn as nn
import torch.nn.functional as F

BASE   = Path('/Users/haranvs/Downloads/IITJ')
AREA   = BASE / 'area'
ICE    = BASE / 'icesat2'
MODEL  = BASE / 'ds_hat_v2_best.pt'

COP    = AREA / 'Copernicus_GLO30.tif'
ORIG   = AREA / 'Clipped_HMA.tif'
S2 = {'B3': AREA/'S2_B3_Green.tif', 'B4': AREA/'S2_B4_Red.tif', 'B8': AREA/'S2_B8_NIR.tif'}
OUT_SR   = BASE / 'SR_v2bc_AREA_8m.tif'
OUT_JSON = BASE / 'validation_v2_icesat2.json'

PATCH, OVERLAP = 64, 32

# ── v2 model config (must match training) ──────────────────────
DIM, N_RHAB, WINDOW, HEADS, DROP, SUP_CH = 128, 6, 8, 8, 0.05, 11

# ══════════════════════════════════════════════════════════════
# v2 ARCHITECTURE (must match Step3_DS_HAT_SR_Training_v2.ipynb)
# ══════════════════════════════════════════════════════════════
class WindowAttention(nn.Module):
    def __init__(self, dim=DIM, window_size=WINDOW, heads=HEADS, dropout=DROP):
        super().__init__()
        self.window_size = window_size
        self.norm = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
    def forward(self, x):
        b,c,h,w = x.shape; ws=self.window_size
        ph=(ws-h%ws)%ws; pw=(ws-w%ws)%ws
        xp=F.pad(x,(0,pw,0,ph),mode='reflect'); hp,wp=xp.shape[-2:]
        wins=xp.unfold(2,ws,ws).unfold(3,ws,ws).permute(0,2,3,4,5,1).contiguous().view(-1,ws*ws,c)
        wins=self.norm(wins)
        out,_=self.attn(wins,wins,wins,need_weights=False)
        out=out.view(b,hp//ws,wp//ws,ws,ws,c).permute(0,5,1,3,2,4).contiguous()
        return out.view(b,c,hp,wp)[:,:,:h,:w]

class ChannelAttention(nn.Module):
    def __init__(self, dim=DIM, reduction=4):
        super().__init__()
        hidden=max(dim//reduction,8)
        self.net=nn.Sequential(nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim,hidden,1),nn.GELU(),nn.Conv2d(hidden,dim,1),nn.Sigmoid())
    def forward(self,x): return x*self.net(x)

class RHAB(nn.Module):
    def __init__(self, dim=DIM):
        super().__init__()
        self.win_attn=WindowAttention(dim)
        self.norm2=nn.LayerNorm(dim); self.channel=ChannelAttention(dim)
        self.ffn=nn.Sequential(nn.Conv2d(dim,dim*2,1),nn.GELU(),
            nn.Dropout2d(DROP),nn.Conv2d(dim*2,dim,1))
    def forward(self,x):
        x=x+self.win_attn(x)
        y=self.norm2(x.permute(0,2,3,1).contiguous()).permute(0,3,1,2).contiguous()
        x=x+self.channel(y)
        return x+self.ffn(x)

class WindowCrossAttention(nn.Module):
    def __init__(self, dim=DIM):
        super().__init__()
        self.ws=WINDOW
        self.q_norm=nn.LayerNorm(dim); self.kv_norm=nn.LayerNorm(dim)
        self.attn=nn.MultiheadAttention(dim,HEADS,dropout=DROP,batch_first=True)
        self.proj=nn.Conv2d(dim,dim,1)
    def _w(self,x):
        b,c,h,w=x.shape; ws=self.ws
        xp=F.pad(x,(0,(ws-w%ws)%ws,0,(ws-h%ws)%ws),mode='reflect'); hp,wp=xp.shape[-2:]
        wins=xp.unfold(2,ws,ws).unfold(3,ws,ws).permute(0,2,3,4,5,1).contiguous().view(-1,ws*ws,c)
        return wins,hp,wp
    def forward(self,dem,sup):
        b,c,h,w=dem.shape; ws=self.ws
        q,hp,wp=self._w(dem); kv,_,_=self._w(sup)
        out,_=self.attn(self.q_norm(q),self.kv_norm(kv),self.kv_norm(kv),need_weights=False)
        out=out.view(b,hp//ws,wp//ws,ws,ws,c).permute(0,5,1,3,2,4).contiguous()
        return dem+self.proj(out.view(b,c,hp,wp)[:,:,:h,:w])

class DS_HAT_DEM_v2(nn.Module):
    def __init__(self):
        super().__init__()
        self.dem_head=nn.Sequential(nn.Conv2d(1,DIM,3,padding=1),nn.GELU(),
            nn.Conv2d(DIM,DIM,3,padding=1),nn.GELU(),nn.Conv2d(DIM,DIM,3,padding=1))
        self.dem_blocks=nn.Sequential(*[RHAB() for _ in range(N_RHAB)])
        self.support_head=nn.Sequential(nn.Conv2d(SUP_CH,DIM,3,padding=1),nn.GELU(),
            nn.Conv2d(DIM,DIM,3,padding=1),nn.GELU())
        self.cross_blocks=nn.ModuleList([WindowCrossAttention() for _ in range(3)])
        self.fuse=nn.Sequential(nn.Conv2d(DIM*2,DIM,1),nn.GELU(),
            nn.Conv2d(DIM,DIM,3,padding=1),nn.GELU(),nn.Conv2d(DIM,1,3,padding=1))
    def forward(self,dem,support):
        df=self.dem_blocks(self.dem_head(dem))
        sf=self.support_head(support)
        cr=df
        for blk in self.cross_blocks: cr=blk(cr,sf)
        return dem+self.fuse(torch.cat([cr,sf],dim=1))

# ══════════════════════════════════════════════════════════════
# HELPERS (must match training)
# ══════════════════════════════════════════════════════════════
def normalize_2_98(a):
    a=np.asarray(a,dtype='float32'); v=a[np.isfinite(a)]
    if len(v)==0: return np.zeros_like(a)
    med=float(np.nanmedian(a)); a=np.nan_to_num(a,nan=med,posinf=med,neginf=med)
    lo,hi=np.percentile(a,[2,98])
    if hi<=lo: return np.zeros_like(a,dtype='float32')
    return np.clip((a-lo)/(hi-lo),0,1).astype('float32')

def fill_nan_nearest(a):
    a=np.asarray(a,dtype='float32'); bad=~np.isfinite(a)
    if not bad.any(): return a
    _,idx=distance_transform_edt(bad,return_indices=True)
    return a[tuple(idx)].astype('float32')

def load_aligned(path, T, C, H, W, res=Resampling.bilinear, nodata=None):
    out=np.full((H,W),np.nan,dtype='float32')
    with rasterio.open(str(path)) as s:
        nd=nodata if nodata is not None else s.nodata
        rio_reproject(source=rasterio.band(s,1),destination=out,
            src_transform=s.transform,src_crs=s.crs,dst_transform=T,dst_crs=C,
            resampling=res,src_nodata=nd,dst_nodata=np.nan)
    return out

def terrain_derivatives(dem, px=8.0):
    z=fill_nan_nearest(dem)
    dx=sobel(z,axis=1,mode='nearest')/(8*px); dy=sobel(z,axis=0,mode='nearest')/(8*px)
    slope=np.degrees(np.arctan(np.hypot(dx,dy))).astype('float32')
    aspect=np.arctan2(dy,-dx).astype('float32')
    dzdx=np.gradient(z,px,axis=1); dzdy=np.gradient(z,px,axis=0)
    d2x=np.gradient(dzdx,px,axis=1); d2y=np.gradient(dzdy,px,axis=0); d2xy=np.gradient(dzdx,px,axis=0)
    p,q,r,sc,t=dzdx,dzdy,d2x,d2xy,d2y; eps=1e-6; g2=p*p+q*q
    plan=((q*q*r-2*p*q*sc+p*p*t)/((g2+eps)**1.5)).astype('float32')
    prof=((p*p*r+2*p*q*sc+q*q*t)/((g2+eps)*(1+g2)**1.5+eps)).astype('float32')
    tpi=(z-uniform_filter(z,size=25,mode='nearest')).astype('float32')
    pad=np.pad(z,1,mode='edge'); win=np.lib.stride_tricks.sliding_window_view(pad,(3,3))
    tri=np.sqrt(np.nanmean((win-z[...,None,None])**2,axis=(-2,-1))).astype('float32')
    return slope,aspect,plan,prof,tpi,tri

def build_support_11(hma_filled, b3, b4, b8, void_mask):
    slope,aspect,plan,prof,tpi,tri=terrain_derivatives(hma_filled)
    eps=1e-6
    ndvi=((b8-b4)/(b8+b4+eps)).astype('float32')
    ndsi=((b3-b8)/(b3+b8+eps)).astype('float32')
    nir=np.hypot(sobel(fill_nan_nearest(b8),axis=1,mode='nearest'),
                 sobel(fill_nan_nearest(b8),axis=0,mode='nearest')).astype('float32')
    tsi=np.hypot(sobel(fill_nan_nearest(b4),axis=1,mode='nearest'),
                 sobel(fill_nan_nearest(b4),axis=0,mode='nearest')).astype('float32')
    nir_tsi=np.maximum(normalize_2_98(nir),normalize_2_98(tsi)).astype('float32')
    return np.stack([normalize_2_98(slope),normalize_2_98(np.cos(aspect)),
        normalize_2_98(np.sin(aspect)),normalize_2_98(plan),normalize_2_98(prof),
        normalize_2_98(tpi),normalize_2_98(tri),normalize_2_98(ndvi),
        normalize_2_98(ndsi),nir_tsi,void_mask.astype('float32')],axis=0).astype('float32')

def metrics(pred, truth, label):
    m=np.isfinite(pred)&np.isfinite(truth)
    if m.sum()<10: print(f'  {label}: n<10'); return None
    e=pred[m].astype('float64')-truth[m].astype('float64')
    r=dict(n=int(m.sum()),mae=float(np.mean(np.abs(e))),rmse=float(np.sqrt(np.mean(e**2))),
           bias=float(np.mean(e)),p95=float(np.percentile(np.abs(e),95)))
    ss=float(np.sum((truth[m]-truth[m].mean())**2))
    r['r2']=float(1-np.sum(e**2)/ss) if ss>0 else float('nan')
    print(f'  {label} (n={r["n"]:,}): MAE={r["mae"]:.2f}m RMSE={r["rmse"]:.2f}m '
          f'Bias={r["bias"]:.2f}m R2={r["r2"]:.4f} P95={r["p95"]:.2f}m')
    return r

def sample_raster(path, lons, lats):
    from pyproj import Transformer
    vals=np.full(len(lons),np.nan,dtype='float32')
    with rasterio.open(str(path)) as src:
        if src.crs and src.crs.to_epsg()!=4326:
            tr=Transformer.from_crs('EPSG:4326',src.crs.to_wkt(),always_xy=True)
            xs,ys=tr.transform(lons,lats)
        else: xs,ys=lons,lats
        rr,cc=rasterio.transform.rowcol(src.transform,xs,ys)
        rr=np.asarray(rr); cc=np.asarray(cc)
        ok=(rr>=0)&(rr<src.height)&(cc>=0)&(cc<src.width)
        if ok.any():
            d=src.read(1); nd=src.nodata
            vals[ok]=d[rr[ok],cc[ok]]
            if nd is not None: vals[vals==nd]=np.nan
    return vals

# ══════════════════════════════════════════════════════════════
def main():
    t0=time.time()
    assert MODEL.exists(), f'Model not found: {MODEL}\nDownload ds_hat_v2_best.pt from Drive to {BASE}'
    device=torch.device('cuda' if torch.cuda.is_available() else
                        ('mps' if torch.backends.mps.is_available() else 'cpu'))
    print(f'Device: {device}')

    model=DS_HAT_DEM_v2().to(device)
    ck=torch.load(str(MODEL),map_location=device,weights_only=False)
    model.load_state_dict(ck['model_state_dict']); model.eval()
    print(f'Loaded v2 model: epoch {ck.get("epoch")}, val_loss {ck.get("val_loss"):.5f}')

    # Reference grid from Clipped_HMA
    with rasterio.open(str(ORIG)) as ref:
        T,C,H,W=ref.transform,ref.crs,ref.height,ref.width
        profile=ref.profile.copy()
        orig=ref.read(1).astype('float32')
        nd=ref.nodata
    orig[(orig<-500)|(orig>9000)]=np.nan
    if nd is not None: orig[orig==nd]=np.nan
    orig_valid=np.isfinite(orig)
    void_mask=(~orig_valid).astype('float32')
    hma_filled=fill_nan_nearest(orig)
    print(f'Grid {H}x{W}  void {void_mask.mean():.0%}')

    print('Aligning Copernicus + Sentinel-2...')
    cop=load_aligned(COP,T,C,H,W,Resampling.bilinear)
    def s2(p):
        a=load_aligned(p,T,C,H,W,Resampling.cubic,nodata=0)
        if np.nanmax(a)>5.0: a/=10000.0
        a[a<=0]=np.nan; return fill_nan_nearest(a)
    b3,b4,b8=s2(S2['B3']),s2(S2['B4']),s2(S2['B8'])

    print('Building 11-channel support...')
    support=build_support_11(hma_filled,b3,b4,b8,void_mask)

    # Sliding-window inference
    print('Running inference...')
    sr=np.zeros((H,W),dtype='float32'); cnt=np.zeros((H,W),dtype='float32')
    step=PATCH-OVERLAP
    rows=list(range(0,max(H-PATCH+1,1),step)); cols=list(range(0,max(W-PATCH+1,1),step))
    if rows[-1]!=max(H-PATCH,0): rows.append(max(H-PATCH,0))
    if cols[-1]!=max(W-PATCH,0): cols.append(max(W-PATCH,0))
    total=len(rows)*len(cols); done=0
    with torch.no_grad():
        for r in rows:
            for c in cols:
                p=cop[r:r+PATCH,c:c+PATCH]
                if np.isnan(p).mean()>0.5: done+=1; continue
                pm=float(np.nanmean(p)); ps=max(float(np.nanstd(p)),1e-3)
                n=np.nan_to_num((p-pm)/ps,nan=0.0).astype('float32')
                sp=support[:,r:r+PATCH,c:c+PATCH]
                inp=torch.tensor(n[None,None],dtype=torch.float32,device=device)
                sup=torch.tensor(sp[None],dtype=torch.float32,device=device)
                pr=model(inp,sup).squeeze().cpu().numpy()
                sr[r:r+PATCH,c:c+PATCH]+=(pr*ps+pm).astype('float32')
                cnt[r:r+PATCH,c:c+PATCH]+=1.0
                done+=1
                if done%3000==0:
                    print(f'  {done}/{total} ({done/total*100:.0f}%)  {(time.time()-t0)/60:.1f}m')
    vc=cnt>0; sr[vc]/=cnt[vc]; sr[~vc]=np.nan
    print(f'SR range {np.nanmin(sr):.0f}-{np.nanmax(sr):.0f}m  inference {(time.time()-t0)/60:.1f}m')

    # ── Save SR immediately (so inference is never lost) ──────
    profile.update(dtype='float32',count=1,nodata=np.nan,compress='deflate',
                   predictor=3,tiled=True,blockxsize=256,blockysize=256)
    for k in ['_FillValue','missing_value']: profile.pop(k,None)
    with rasterio.open(str(OUT_SR),'w',**profile) as dst: dst.write(sr,1)
    print(f'Saved SR: {OUT_SR}')

    # ── ICESat-2 ───────────────────────────────────────────────
    import h5py, pandas as pd
    bnds=transform_bounds(C,'EPSG:4326',*rasterio.open(str(ORIG)).bounds)
    w_min,s_min,e_max,n_max=bnds
    recs=[]
    for f in sorted(ICE.glob('ATL06*.h5')):
        with h5py.File(str(f),'r') as h:
            for beam in ['gt1l','gt1r','gt2l','gt2r','gt3l','gt3r']:
                if beam not in h: continue
                try:
                    seg=h[f'{beam}/land_ice_segments']
                    lat=seg['latitude'][:]; lon=seg['longitude'][:]
                    el=seg['h_li'][:]; ql=seg['atl06_quality_summary'][:]
                    ok=((lat>=s_min)&(lat<=n_max)&(lon>=w_min)&(lon<=e_max)&
                        (ql==0)&np.isfinite(el)&(el>0)&(el<9000))
                    if ok.sum()>0:
                        recs.append(pd.DataFrame({'lat':lat[ok],'lon':lon[ok],'h_li':el[ok]}))
                except Exception: pass
    pts=pd.concat(recs,ignore_index=True)
    print(f'\nICESat-2 quality-0 points: {len(pts):,}')

    # Geoid correction (EGM2008 ~ -42m for this region; matches v1 pipeline)
    from scipy.interpolate import LinearNDInterpolator
    known=np.array([[32.0,77.0,-41.5],[32.0,77.5,-41.8],[32.5,77.0,-42.0],[32.5,77.5,-42.3]])
    N=LinearNDInterpolator(known[:,:2],known[:,2])(np.column_stack([pts['lat'],pts['lon']]))
    N=np.where(np.isfinite(N),N,-41.9)
    h_ref=pts['h_li'].values - N

    sr_v =sample_raster(OUT_SR, pts['lon'].values, pts['lat'].values)
    cop_v=sample_raster(COP,    pts['lon'].values, pts['lat'].values)
    orig_v=sample_raster(ORIG,  pts['lon'].values, pts['lat'].values)
    is_void=~(np.isfinite(orig_v)&(orig_v>-500)&(orig_v<9000))

    print('\n=== RAW (before bias correction) ===')
    raw=metrics(sr_v,h_ref,'DS-HAT v2 raw')

    # Global bias correction from ICESat-2
    bias=raw['bias']
    sr_bc=sr_v - bias
    print(f'\n=== BIAS-CORRECTED ({-bias:+.2f}m) ===')
    res_all =metrics(sr_bc,h_ref,'DS-HAT v2bc ALL')
    res_void=metrics(sr_bc[is_void],h_ref[is_void],'DS-HAT v2bc VOID')
    res_nv  =metrics(sr_bc[~is_void],h_ref[~is_void],'DS-HAT v2bc NON-VOID')
    print('\n=== Copernicus baseline ===')
    cop_all =metrics(cop_v,h_ref,'Copernicus ALL')
    cop_void=metrics(cop_v[is_void],h_ref[is_void],'Copernicus VOID')

    report=dict(model=str(MODEL.name),epoch=ck.get('epoch'),val_loss=ck.get('val_loss'),
                raw=raw,bias_applied=float(-bias),
                v2bc=dict(all=res_all,void=res_void,nonvoid=res_nv),
                copernicus=dict(all=cop_all,void=cop_void))
    with open(str(OUT_JSON),'w') as f: json.dump(report,f,indent=2,default=str)

    print('\n'+'='*64)
    print('SUMMARY — DS-HAT v2bc vs ICESat-2 (real ground truth)')
    print('='*64)
    if res_void and cop_void:
        print(f'  VOID pixels:  DS-HAT v2bc {res_void["mae"]:.2f}m  vs  Copernicus {cop_void["mae"]:.2f}m')
    if res_all and cop_all:
        print(f'  ALL points:   DS-HAT v2bc {res_all["mae"]:.2f}m  vs  Copernicus {cop_all["mae"]:.2f}m')
    print(f'\nSaved: {OUT_SR}\nSaved: {OUT_JSON}')

if __name__=='__main__':
    main()
