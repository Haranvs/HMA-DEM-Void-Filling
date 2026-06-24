"""
run_step5_ablation.py — Ablation Study
=========================================
Runs one missing configuration to complete the 2×2 ablation table:
  correct_arch × correct_support

Existing results:
  A: wrong arch  + zeros support  → v2:  MAE=73.27m  (wrong arch, no support)
  B: wrong arch  + wrong S2       → v3:  MAE=102.58m (wrong arch, wrong support)
  C: correct arch + correct support → v4:  MAE=39.75m  (BEST)

Missing:
  D: correct arch + zeros support  → this run (isolates architecture contribution)

Contribution analysis:
  Architecture fix alone:  A→D  (same zeros, fix arch)
  Support fix alone:       D→C  (same correct arch, add support)
  Total gain:              A→C  (full fix)

Run:
    cd /Users/haranvs/Downloads/IITJ && source venv/bin/activate
    python /Users/haranvs/Downloads/Claude_IITJ/scripts/run_step5_ablation.py 2>&1 | tee /Users/haranvs/Downloads/Claude_IITJ/logs/step5_ablation.log
"""
import sys, json, gc, warnings, time
from pathlib import Path
warnings.filterwarnings('ignore')

_TORCH = '/Users/haranvs/Downloads/Projects/IITT/drone_extraction_project/venv/lib/python3.14/site-packages'
if _TORCH not in sys.path: sys.path.insert(0, _TORCH)

import numpy as np
import rasterio
from rasterio.warp import reproject as rio_reproject, transform_bounds
from rasterio.enums import Resampling
import torch, torch.nn as nn, torch.nn.functional as F
import h5py, pandas as pd
from scipy.interpolate import LinearNDInterpolator
from pyproj import Transformer
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

IITJ     = Path('/Users/haranvs/Downloads/IITJ')
AREA     = IITJ / 'area'
SR_DIR   = IITJ / 'sr_pipeline'
ICE      = IITJ / 'icesat2'
OUT      = Path('/Users/haranvs/Downloads/Claude_IITJ')

MODEL_PATH = IITJ   / 'ds_hat_model_epoch150.pt'
COP_PATH   = AREA   / 'Copernicus_GLO30.tif'
REF_PATH   = SR_DIR / 'HMA_8m_FeatureFused_BiasCorrected.tif'
ORIG_PATH  = AREA   / 'Clipped_HMA.tif'

SR_D = OUT / 'outputs' / 'SR_ablation_D_arch_only.tif'  # correct arch + zeros support

PATCH, OVERLAP = 64, 32


# ── Exact architecture ────────────────────────────────────────────────────
class WindowAttention(nn.Module):
    def __init__(self, dim=64, window_size=4, heads=4, dropout=0.1):
        super().__init__()
        self.window_size=window_size; self.norm=nn.LayerNorm(dim)
        self.attn=nn.MultiheadAttention(dim,heads,dropout=dropout,batch_first=True)
    def forward(self,x):
        b,c,h,w=x.shape; ws=self.window_size
        xp=F.pad(x,(0,(ws-w%ws)%ws,0,(ws-h%ws)%ws),mode='reflect')
        hp,wp=xp.shape[-2:]
        wins=xp.unfold(2,ws,ws).unfold(3,ws,ws)
        wins=wins.permute(0,2,3,4,5,1).contiguous().view(-1,ws*ws,c)
        wins=self.norm(wins); out,_=self.attn(wins,wins,wins,need_weights=False)
        out=out.view(b,hp//ws,wp//ws,ws,ws,c).permute(0,5,1,3,2,4).contiguous()
        return out.view(b,c,hp,wp)[:,:,:h,:w]

class ChannelAttention(nn.Module):
    def __init__(self,dim=64,reduction=4):
        super().__init__(); h=max(dim//reduction,8)
        self.net=nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Conv2d(dim,h,1),
                                nn.GELU(),nn.Conv2d(h,dim,1),nn.Sigmoid())
    def forward(self,x): return x*self.net(x)

class RHAB(nn.Module):
    def __init__(self,dim=64,window_size=4,heads=4,dropout=0.1):
        super().__init__()
        self.win_attn=WindowAttention(dim,window_size,heads,dropout)
        self.norm2=nn.LayerNorm(dim); self.channel=ChannelAttention(dim)
        self.ffn=nn.Sequential(nn.Conv2d(dim,dim*2,1),nn.GELU(),
                                nn.Dropout2d(dropout),nn.Conv2d(dim*2,dim,1))
    def forward(self,x):
        x=x+self.win_attn(x); b,c,h,w=x.shape
        y=self.norm2(x.permute(0,2,3,1).contiguous()).permute(0,3,1,2).contiguous()
        x=x+self.channel(y); return x+self.ffn(x)

class WindowCrossAttention(nn.Module):
    def __init__(self,dim=64,window_size=4,heads=4,dropout=0.1):
        super().__init__()
        self.window_size=window_size
        self.q_norm=nn.LayerNorm(dim); self.kv_norm=nn.LayerNorm(dim)
        self.attn=nn.MultiheadAttention(dim,heads,dropout=dropout,batch_first=True)
        self.proj=nn.Conv2d(dim,dim,1)
    def _win(self,x):
        b,c,h,w=x.shape; ws=self.window_size
        xp=F.pad(x,(0,(ws-w%ws)%ws,0,(ws-h%ws)%ws),mode='reflect')
        hp,wp=xp.shape[-2:]
        wins=xp.unfold(2,ws,ws).unfold(3,ws,ws)
        return wins.permute(0,2,3,4,5,1).contiguous().view(-1,ws*ws,c),hp,wp
    def forward(self,dem,sup):
        b,c,h,w=dem.shape; ws=self.window_size
        q,hp,wp=self._win(dem); kv,_,_=self._win(sup)
        out,_=self.attn(self.q_norm(q),self.kv_norm(kv),self.kv_norm(kv),need_weights=False)
        out=out.view(b,hp//ws,wp//ws,ws,ws,c).permute(0,5,1,3,2,4).contiguous()
        return dem+self.proj(out.view(b,c,hp,wp)[:,:,:h,:w])

class DS_HAT_DEM(nn.Module):
    def __init__(self,support_channels=10,dim=64,heads=4,window_size=4,dropout=0.1):
        super().__init__()
        self.dem_head=nn.Sequential(nn.Conv2d(1,dim,3,padding=1),nn.GELU(),
            nn.Conv2d(dim,dim,3,padding=1),nn.GELU(),nn.Conv2d(dim,dim,3,padding=1))
        self.dem_blocks=nn.Sequential(*[RHAB(dim,window_size,heads,dropout) for _ in range(4)])
        self.support_head=nn.Sequential(nn.Conv2d(support_channels,dim,3,padding=1),nn.GELU(),
            nn.Conv2d(dim,dim,3,padding=1),nn.GELU())
        self.cross_blocks=nn.ModuleList(
            [WindowCrossAttention(dim,window_size,heads,dropout) for _ in range(2)])
        self.fuse=nn.Sequential(nn.Conv2d(dim*2,dim,1),nn.GELU(),
            nn.Conv2d(dim,dim,3,padding=1),nn.GELU(),nn.Conv2d(dim,1,3,padding=1))
    def forward(self,dem,support):
        d=self.dem_blocks(self.dem_head(dem)); s=self.support_head(support)
        x=d
        for b in self.cross_blocks: x=b(x,s)
        return dem+self.fuse(torch.cat([x,s],dim=1))


def sample_raster(path, lons, lats):
    vals=np.full(len(lons),np.nan,dtype='float32')
    with rasterio.open(str(path)) as src:
        epsg=src.crs.to_epsg() if src.crs else 4326
        if epsg!=4326:
            t=Transformer.from_crs('EPSG:4326',src.crs.to_wkt(),always_xy=True)
            xs,ys=t.transform(lons,lats)
        else: xs,ys=lons,lats
        rows,cols=rasterio.transform.rowcol(src.transform,xs,ys)
        rows=np.asarray(rows); cols=np.asarray(cols)
        v=(rows>=0)&(rows<src.height)&(cols>=0)&(cols<src.width)
        if v.any():
            data=src.read(1); nd=src.nodata
            vals[v]=data[rows[v],cols[v]]
            if nd is not None: vals[vals==nd]=np.nan
    return vals


if __name__ == '__main__':
    print(f'Step 5 (Ablation) started: {time.strftime("%Y-%m-%d %H:%M:%S")}')
    print('Configuration D: correct architecture + ZEROS support (isolates arch fix)')
    print('='*65)

    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model=DS_HAT_DEM().to(device)
    ckpt=torch.load(str(MODEL_PATH),map_location=device,weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'],strict=True)
    model.eval()
    print(f'  Model loaded OK')

    with rasterio.open(str(REF_PATH)) as ref:
        T,C,H,W=ref.transform,ref.crs,ref.height,ref.width; profile=ref.profile.copy()

    cop=np.empty((H,W),dtype='float32')
    with rasterio.open(str(COP_PATH)) as src:
        rio_reproject(source=rasterio.band(src,1),destination=cop,
                      src_transform=src.transform,src_crs=src.crs,
                      dst_transform=T,dst_crs=C,resampling=Resampling.bilinear,
                      src_nodata=src.nodata,dst_nodata=np.nan)
    print(f'  Cop: {np.nanmin(cop):.0f}–{np.nanmax(cop):.0f}m')

    step=PATCH-OVERLAP
    rows_i=list(range(0,max(H-PATCH+1,1),step))
    cols_i=list(range(0,max(W-PATCH+1,1),step))
    if rows_i[-1]!=max(H-PATCH,0): rows_i.append(max(H-PATCH,0))
    if cols_i[-1]!=max(W-PATCH,0): cols_i.append(max(W-PATCH,0))
    total=len(rows_i)*len(cols_i)
    print(f'  Patches: {total:,} — ZEROS support (10-ch)')

    sr=np.zeros((H,W),dtype='float32'); cnt=np.zeros((H,W),dtype='float32')
    t0=time.time(); done=0
    with torch.no_grad():
        for r in rows_i:
            for c in cols_i:
                p=cop[r:r+PATCH,c:c+PATCH]
                if np.isnan(p).mean()>0.5: done+=1; continue
                pm=float(np.nanmean(p)); ps=max(float(np.nanstd(p)),1e-3)
                norm=np.nan_to_num((p-pm)/ps,nan=0.).astype('float32')
                inp=torch.tensor(norm[None,None],dtype=torch.float32,device=device)
                sup=torch.zeros(1,10,PATCH,PATCH,dtype=torch.float32,device=device)
                pred=model(inp,sup).squeeze().cpu().numpy()
                sr[r:r+PATCH,c:c+PATCH]+=(pred*ps+pm).astype('float32')
                cnt[r:r+PATCH,c:c+PATCH]+=1.; done+=1
                if done%5000==0:
                    el=time.time()-t0; eta=el/done*(total-done)
                    print(f'  {done:,}/{total:,} ({done/total*100:.1f}%)  ETA={eta/60:.1f}m')

    v=cnt>0; sr[v]/=cnt[v]; sr[~v]=np.nan
    del cop,cnt; gc.collect()
    print(f'  Done in {(time.time()-t0)/60:.1f}min  range={np.nanmin(sr):.0f}–{np.nanmax(sr):.0f}m')

    profile.update(dtype='float32',count=1,nodata=np.nan,
                   compress='deflate',predictor=3,tiled=True,blockxsize=256,blockysize=256)
    for k in ['_FillValue','missing_value']: profile.pop(k,None)
    SR_D.parent.mkdir(parents=True,exist_ok=True)
    with rasterio.open(str(SR_D),'w',**profile) as dst: dst.write(sr,1)

    # ICESat-2 validation
    with rasterio.open(str(SR_D)) as src:
        bnds=transform_bounds(src.crs,'EPSG:4326',src.bounds.left,src.bounds.bottom,
                               src.bounds.right,src.bounds.top)
    w,s,e,n=bnds; records=[]
    for fpath in sorted(ICE.glob('ATL06*.h5')):
        with h5py.File(str(fpath),'r') as h:
            for beam in ['gt1l','gt1r','gt2l','gt2r','gt3l','gt3r']:
                if beam not in h: continue
                try:
                    lat=h[f'{beam}/land_ice_segments/latitude'][:]
                    lon=h[f'{beam}/land_ice_segments/longitude'][:]
                    elev=h[f'{beam}/land_ice_segments/h_li'][:]
                    qual=h[f'{beam}/land_ice_segments/atl06_quality_summary'][:]
                    ok=((lat>=s)&(lat<=n)&(lon>=w)&(lon<=e)&
                        (qual==0)&np.isfinite(elev)&(elev>0)&(elev<9000))
                    if ok.sum()>0: records.append(pd.DataFrame({'lat':lat[ok],'lon':lon[ok],'h_li':elev[ok]}))
                except: pass

    pts=pd.concat(records,ignore_index=True)
    known=np.array([[32.0,77.0,-41.5],[32.0,77.5,-41.8],[32.5,77.0,-42.0],[32.5,77.5,-42.3]])
    N=LinearNDInterpolator(known[:,:2],known[:,2])(np.column_stack([pts['lat'].values,pts['lon'].values]))
    pts['h_ref']=pts['h_li'].values-np.where(np.isfinite(N),N,-41.9)
    pts['sr_d']=sample_raster(SR_D,pts['lon'].values,pts['lat'].values)

    h=pts['h_ref'].values; p=pts['sr_d'].values
    mask=np.isfinite(p)&np.isfinite(h)
    p2,t2=p[mask].astype('float64'),h[mask].astype('float64')
    err=p2-t2
    d_mae=float(np.mean(np.abs(err))); d_bias=float(np.mean(err))
    d_rmse=float(np.sqrt(np.mean(err**2)))
    d_r2=float(1-np.sum(err**2)/np.sum((t2-t2.mean())**2))

    # Full ablation table
    configs = [
        ('A: wrong arch  + zeros support (v2)',  73.27, -66.33, 0.9833),
        ('B: wrong arch  + wrong S2 (v3)',       102.58,-31.76, 0.9705),
        ('C: correct arch + correct support (v4)',39.75, -37.99, 0.9962),
        ('D: correct arch + zeros support (NEW)', d_mae,  d_bias, d_r2),
    ]

    print('\n' + '='*72)
    print(f'{"Config":<46} {"MAE":>7} {"Bias":>8} {"R2":>7}')
    print('-'*72)
    for name,mae,bias,r2 in configs:
        print(f'{name:<46} {mae:>7.2f} {bias:>+8.2f} {r2:>7.4f}')
    print('='*72)

    # Quantify contributions
    A_mae, C_mae, D_mae = 73.27, 39.75, d_mae
    arch_gain    = A_mae - D_mae          # wrong→correct arch (zeros support)
    support_gain = D_mae - C_mae          # zeros→correct support (correct arch)
    total_gain   = A_mae - C_mae
    print(f'\nContribution analysis:')
    print(f'  Architecture fix alone : {arch_gain:+.2f}m  ({arch_gain/total_gain*100:.0f}% of total gain)')
    print(f'  Support channels fix   : {support_gain:+.2f}m  ({support_gain/total_gain*100:.0f}% of total gain)')
    print(f'  Total gain (A→C)       : {total_gain:+.2f}m')

    # Figure
    fig, axes = plt.subplots(1,2,figsize=(14,5))
    names=['A\n(wrong arch\n+zeros)','B\n(wrong arch\n+wrong S2)',
           'D\n(correct arch\n+zeros)','C\n(correct arch\n+correct support)']
    maes=[73.27,102.58,d_mae,39.75]
    colors=['#C44E52','#DD8452','#8172B2','#55A868']
    bars=axes[0].bar(names,maes,color=colors,edgecolor='black',linewidth=0.8)
    for bar,val in zip(bars,maes):
        axes[0].text(bar.get_x()+bar.get_width()/2,bar.get_height()+0.5,
                      f'{val:.1f}m',ha='center',va='bottom',fontsize=10,fontweight='bold')
    axes[0].axhline(22.17,color='navy',linestyle='--',lw=1.5,label='Copernicus (22.17m)')
    axes[0].set_ylabel('MAE vs ICESat-2 (m)',fontsize=11)
    axes[0].set_title('Ablation: MAE by Configuration',fontsize=11)
    axes[0].legend(fontsize=9)

    # Decomposition bar
    axes[1].barh(['Architecture\nfix (A→D)','Support\nfix (D→C)'],
                  [arch_gain,support_gain],
                  color=['#4C72B0','#55A868'],edgecolor='black',linewidth=0.8)
    for i,(val,label) in enumerate([(arch_gain,'Architecture'),(support_gain,'Support')]):
        axes[1].text(val+0.3,i,f'{val:.2f}m ({val/total_gain*100:.0f}%)',
                      va='center',fontsize=10,fontweight='bold')
    axes[1].set_xlabel('MAE improvement (m)',fontsize=11)
    axes[1].set_title(f'Contribution Decomposition\n(Total gain: {total_gain:.2f}m)',fontsize=11)

    fig.suptitle('Step 5: Ablation Study — Architecture vs Support Channel Fix',
                  fontsize=13,fontweight='bold')
    plt.tight_layout()
    out_plot=OUT/'validation'/'step5_ablation.png'
    plt.savefig(str(out_plot),dpi=150,bbox_inches='tight')
    plt.close()

    report={'configs':{'A':{'mae':73.27,'bias':-66.33,'r2':0.9833},
                        'B':{'mae':102.58,'bias':-31.76,'r2':0.9705},
                        'C':{'mae':39.75,'bias':-37.99,'r2':0.9962},
                        'D':{'mae':d_mae,'bias':d_bias,'rmse':d_rmse,'r2':d_r2}},
            'contributions':{'architecture_gain_m':round(arch_gain,2),
                              'support_gain_m':round(support_gain,2),
                              'total_gain_m':round(total_gain,2),
                              'arch_pct':round(arch_gain/total_gain*100,1),
                              'support_pct':round(support_gain/total_gain*100,1)},
            'generated': time.strftime('%Y-%m-%d %H:%M:%S')}
    out_json=OUT/'validation'/'step5_ablation.json'
    with open(str(out_json),'w') as f: json.dump(report,f,indent=2)
    print(f'\nSaved: {out_plot}\nSaved: {out_json}')
    print(f'Step 5 complete: {time.strftime("%Y-%m-%d %H:%M:%S")}')
