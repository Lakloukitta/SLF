from __future__ import annotations
import json
import os
import argparse
from dataclasses import dataclass, asdict
from typing import Optional, Tuple, Dict, List

import numpy as np
import xarray as xr
import pandas as pd
from scipy.signal import detrend
from scipy.ndimage import gaussian_filter
from sklearn.model_selection import train_test_split

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

def to_lon180(lon):
    lon = np.asarray(lon)
    lon = ((lon + 180) % 360) - 180
    return lon

def sort_by_lon(ds: xr.Dataset) -> xr.Dataset:
    if 'lon' not in ds.coords:
        return ds
    lon = to_lon180(ds['lon'].values)
    idx = np.argsort(lon)
    ds = ds.assign_coords(lon=(('lon',), lon[idx]))
    ds = ds.isel(lon=idx)
    return ds

def monthly_anoms(da: xr.DataArray) -> xr.DataArray:
    if "time" not in da.dims:
        raise ValueError("monthly_anoms expects a 'time' dimension")
    
    clim = da.groupby("time.month").mean("time")
    anom = da.groupby("time.month") - clim
    
    orig_order = anom.dims
    first_time = ("time",) + tuple(d for d in orig_order if d != "time")
    anom_std = anom.transpose(*first_time)
    
    t = np.arange(anom_std.sizes["time"], dtype=float)
    
    def _detr(v):
        if not np.all(np.isfinite(v)):
            return v
        p = np.polyfit(t, v, 1)
        return v - (p[0] * t + p[1])
    
    anom_vals = xr.apply_ufunc(
        _detr,
        anom_std,
        input_core_dims=[["time"]],
        output_core_dims=[["time"]],
        vectorize=True,
        dask="parallelized",
        output_dtypes=[anom_std.dtype],
    )

    anom_vals = anom_vals.transpose(*anom_std.dims)
    detr = anom_std.copy(data=anom_vals.data)
    return detr.transpose(*orig_order)

def running_mean(da: xr.DataArray, win: int = 13) -> xr.DataArray:
    if win <= 1:
        return da
    return da.rolling(time=win, center=True, min_periods=max(1, win//2)).mean()

def standardize_time(da: xr.DataArray) -> Tuple[xr.DataArray, float, float]:

    if "time" not in da.dims:
        raise ValueError("standardize_time expects 'time' to be a dimension")
    
    mean_t = da.mean("time")
    std_t  = da.std("time")
    std_t = xr.where(std_t < 1e-10, 1.0, std_t)
    
    da_std = (da - mean_t) / std_t
    
    mu_scalar  = float(mean_t.mean().values)
    std_scalar = float(std_t.mean().values)
    return da_std, mu_scalar, std_scalar

def latlon_to_weights(lat: np.ndarray) -> np.ndarray:
    return np.cos(np.deg2rad(lat))

@dataclass
class Config:
    ssha_path: str
    obp_path: str
    steric_path: Optional[str] = None
    physics_kernels: Optional[str] = None  
    outdir: str = "runs/exp"
    epochs: int = 50
    batch_size: int = 8
    lr: float = 3e-4
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    
    n_basins: int = 4
    lambda_temporal_indep: float = 1.0
    lambda_spatial_overlap: float = 1e-3
    lambda_entropy: float = 1e-3
    lambda_tv: float = 2e-4
    
    beta_mass: float = 2.0
    beta_steric: float = 2.0
    beta_dyn: float = 2.0
    hsic_lambda: float = 1.0
    laplacian_lambda: float = 2e-3
    mean_align_lambda: float = 10.0
    orthogonality_lambda: float = 1.0
    val_split: float = 0.15
    test_split: float = 0.15
    seed: int = 42
    lowpass_win: int = 13
    smooth_sigma_deg: float = 0.0
    latent_dim_steric: int = 8
    latent_dim_dyn: int = 8

class SeaLevelDataset(Dataset):
    def __init__(self, X: torch.Tensor, masks: Dict[str, torch.Tensor]):
        self.X = X 
        self.masks = masks
    def __len__(self):
        return self.X.shape[0]
    def __getitem__(self, idx):
        return self.X[idx], self.masks

def _interp_like(a: xr.DataArray, ref: xr.DataArray) -> xr.DataArray:
    out = a
    for dim in ['time','lat','lon']:
        if dim in ref.coords and dim in a.coords:
            out = out.interp({dim: ref.coords[dim]})
    return out

def load_and_preprocess(cfg: Config):
    ds_ssha = sort_by_lon(xr.open_dataset(cfg.ssha_path))
    var_ssha = next((v for v in ['ssha','sla','ssh_anomaly','SLA','SSHA'] if v in ds_ssha), None)
    if var_ssha is None:
        raise ValueError("SSHA variable not found; tried ssha/sla/ssh_anomaly/SLA/SSHA")
    ssha = ds_ssha[var_ssha]
    if 'latitude' in ssha.coords: ssha = ssha.rename({'latitude':'lat'})
    if 'longitude' in ssha.coords: ssha = ssha.rename({'longitude':'lon'})
    ssha = ssha.sortby('time')
    
    ds_obp = sort_by_lon(xr.open_dataset(cfg.obp_path))
    var_obp = next((v for v in ['obp','mass','mass_height','barystatic_height'] if v in ds_obp), None)
    if var_obp is None:
        raise ValueError("OBP/mass variable not found; tried obp/mass/mass_height/barystatic_height")
    obp = ds_obp[var_obp]
    if 'latitude' in obp.coords: obp = obp.rename({'latitude':'lat'})
    if 'longitude' in obp.coords: obp = obp.rename({'longitude':'lon'})
    obp = obp.sortby('time')
    
    steric = None
    if cfg.steric_path and os.path.exists(cfg.steric_path):
        ds_st = sort_by_lon(xr.open_dataset(cfg.steric_path))
        var_st = next((v for v in ['steric','steric_height','dh_steric'] if v in ds_st), None)
        if var_st is None:
            raise ValueError("Steric variable not found; tried steric/steric_height/dh_steric")
        steric = ds_st[var_st]
        if 'latitude' in steric.coords: steric = steric.rename({'latitude':'lat'})
        if 'longitude' in steric.coords: steric = steric.rename({'longitude':'lon'})
        steric = steric.sortby('time')
    
    obp = obp.interp(lat=ssha.lat, lon=ssha.lon)
    if steric is not None:
        steric = steric.interp(lat=ssha.lat, lon=ssha.lon)
    
    ssha  = running_mean(monthly_anoms(ssha),  cfg.lowpass_win)
    obp   = running_mean(monthly_anoms(obp),   cfg.lowpass_win)
    if steric is not None:
        steric = running_mean(monthly_anoms(steric), cfg.lowpass_win)
    
    import numpy as _np
    vm = _np.isfinite(ssha).any(dim=('lat','lon'))
    vm = vm & _np.isfinite(obp).any(dim=('lat','lon'))
    if steric is not None:
        vm = vm & _np.isfinite(steric).any(dim=('lat','lon'))
    
    valid_times = ssha['time'].values[vm.values]
    ssha  = ssha.sel(time=valid_times)
    obp   = obp.sel(time=valid_times)
    if steric is not None:
        steric = steric.sel(time=valid_times)
    
    ssha, mu_ssha, sig_ssha = standardize_time(ssha)
    obp,  mu_obp,  sig_obp  = standardize_time(obp)
    if steric is not None:
        steric, mu_st, sig_st = standardize_time(steric)
    else:
        mu_st = sig_st = None
    
    arrays = [ssha.values, obp.values]; names = ['ssha','obp']
    if steric is not None:
        arrays.append(steric.values); names.append('steric')
    X = np.stack(arrays, axis=1).astype(np.float32)
    
    masks = {}
    for i, nm in enumerate(names):
        m = ~np.all(np.isnan(X[:, i]), axis=0)
        masks[nm] = torch.from_numpy(m.astype(np.float32))
    
    ocean_mask = np.zeros_like(masks['ssha'].numpy(), dtype=bool)
    for nm in names:
        ocean_mask |= masks[nm].numpy().astype(bool)
    masks['ocean'] = torch.from_numpy(ocean_mask.astype(np.float32))
    
    X = np.nan_to_num(X, nan=0.0)
    X = torch.from_numpy(X)
    
    meta = {
        'lat': ssha['lat'].values.astype(np.float32),
        'lon': ssha['lon'].values.astype(np.float32),
        'time': ssha['time'].values.astype('datetime64[ns]').astype(np.int64).tolist(),
        'var_means': {'ssha': float(mu_ssha), 'obp': float(mu_obp), 'steric': (None if mu_st is None else float(mu_st))},
        'var_stds':  {'ssha': float(sig_ssha), 'obp': float(sig_obp), 'steric': (None if sig_st is None else float(sig_st))},
        'var_order': names,
    }
    return X, masks, meta

class SpatialEncoder(nn.Module):
    def __init__(self, in_ch: int, z_mass: int, z_steric: int, z_dyn: int):
        super().__init__()
        ch = 32
        self.backbone = nn.Sequential(
            nn.Conv2d(in_ch, ch, 5, padding=2), nn.GELU(),
            nn.Conv2d(ch, ch, 3, padding=1), nn.GELU(),
            nn.AvgPool2d(2),
            nn.Conv2d(ch, ch*2, 3, padding=1), nn.GELU(),
            nn.AvgPool2d(2),
            nn.Conv2d(ch*2, ch*2, 3, padding=1), nn.GELU(),
            nn.AdaptiveAvgPool2d(1)
        )
        feat = ch*2
        def head(d):
            return nn.Sequential(nn.Linear(feat, 2*d))
        self.head_mass = head(z_mass)
        self.head_steric = head(z_steric)
        self.head_dyn = head(z_dyn)
    
    def forward(self, x):
        b = x.size(0)
        h = self.backbone(x).view(b, -1)
        def split(hh, head):
            p = head(hh); mu, lv = torch.chunk(p, 2, dim=1)
            return mu, lv
        mu_m, lv_m = split(h, self.head_mass)
        mu_s, lv_s = split(h, self.head_steric)
        mu_d, lv_d = split(h, self.head_dyn)
        return (mu_m, lv_m), (mu_s, lv_s), (mu_d, lv_d)

def reparam(mu, logvar):
    std = torch.exp(0.5 * logvar); eps = torch.randn_like(std)
    return mu + eps * std

class Up(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.ConvTranspose2d(in_ch, out_ch, 4, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1), nn.GELU(),
        )
    def forward(self, x):
        return self.net(x)

class DecoderSteric(nn.Module):
    def __init__(self, zdim: int, out_ch: int = 1):
        super().__init__()
        ch = 64
        self.fc = nn.Sequential(nn.Linear(zdim, ch*4*4), nn.GELU())
        self.up = nn.Sequential(Up(ch, ch), Up(ch, ch//2), Up(ch//2, ch//4), nn.Conv2d(ch//4, out_ch, 3, padding=1))
    def forward(self, z, H, W):
        b = z.size(0)
        x = self.fc(z).view(b, -1, 4, 4)
        x = self.up(x)
        x = F.interpolate(x, size=(H, W), mode='bilinear', align_corners=False)
        return x

class DecoderSSHA_Dyn(nn.Module):
    def __init__(self, zdim_dyn: int, zdim_st: int, out_ch: int = 1):
        super().__init__()
        ch = 64
        self.fc = nn.Sequential(nn.Linear(zdim_dyn + zdim_st, ch*4*4), nn.GELU())
        self.up = nn.Sequential(Up(ch, ch), Up(ch, ch//2), Up(ch//2, ch//4), nn.Conv2d(ch//4, out_ch, 3, padding=1))
    def forward(self, z_dyn, z_st, H, W):
        b = z_dyn.size(0)
        z = torch.cat([z_dyn, z_st], dim=1)
        x = self.fc(z).view(b, -1, 4, 4)
        x = self.up(x)
        x = F.interpolate(x, size=(H, W), mode='bilinear', align_corners=False)
        return x

class MassFactorizedHead(nn.Module):

    def __init__(self, K, H, W):
        super().__init__()
        self.K, self.H, self.W = K, H, W
        
        logits_init = torch.zeros(K, H, W)
        for k in range(K):
           
            center_y = H * (0.2 + 0.6 * k / max(1, K-1)) 
            center_x = W * (0.2 + 0.6 * ((k * 2) % K) / max(1, K-1))  
            
            y_coords = torch.arange(H).float().unsqueeze(1)
            x_coords = torch.arange(W).float().unsqueeze(0)
            
            dist_y = (y_coords - center_y) ** 2 / (H * H / 9)
            dist_x = (x_coords - center_x) ** 2 / (W * W / 9)
            dist = dist_y + dist_x
            
            logits_init[k] = 2.0 * torch.exp(-dist) 
            
        logits_init += torch.randn_like(logits_init) * 0.5
        
        self.logits = nn.Parameter(logits_init)
        
        self.mag_obp = nn.Parameter(torch.randn(K, H, W) * 0.5 + 1.0) 
        self.mag_ssha = nn.Parameter(torch.randn(K, H, W) * 0.5 + 1.0)
        
        self.temperature = nn.Parameter(torch.tensor([0.1]))
    
    def maps(self):
        temp = F.softplus(self.temperature) + 0.01 
        
        W = torch.softmax(self.logits / temp, dim=0)
        
        A_obp = F.softplus(self.mag_obp) * W
        A_ssha = F.softplus(self.mag_ssha) * W
        
        return A_obp, A_ssha, W
    
    def forward(self, s):
        s = s + 1e-6
        
        A_obp, A_ssha, W = self.maps()
        
        obp = torch.einsum('bk,khw->bhw', s, A_obp).unsqueeze(1)
        ssha = torch.einsum('bk,khw->bhw', s, A_ssha).unsqueeze(1)
        
        return obp, ssha, W, A_obp, A_ssha

class BetaVAE_Fingerprint(nn.Module):
    def __init__(self, in_ch: int, H: int, W: int, cfg: Config):
        super().__init__()
        self.H, self.W = H, W
        self.cfg = cfg
        
        K = cfg.n_basins
        self.encoder = SpatialEncoder(in_ch, K, cfg.latent_dim_steric, cfg.latent_dim_dyn)
        self.mass_head = MassFactorizedHead(K, H, W)
        
        self.dec_steric = DecoderSteric(cfg.latent_dim_steric)
        self.dec_ssha_dyn = DecoderSSHA_Dyn(cfg.latent_dim_dyn, cfg.latent_dim_steric)
    
    def forward(self, x):
        C = x.size(1)
        (mu_m, lv_m), (mu_s, lv_s), (mu_d, lv_d) = self.encoder(x)
        z_m = reparam(mu_m, lv_m) 
        z_s = reparam(mu_s, lv_s)
        z_d = reparam(mu_d, lv_d)
        
        steric_hat = self.dec_steric(z_s, self.H, self.W) if C >= 3 else None
        ssha_dyn_hat = self.dec_ssha_dyn(z_d, z_s if C >= 3 else torch.zeros_like(z_d), self.H, self.W)
        
        obp_hat, ssha_mass_hat, W, A_obp, A_ssha = self.mass_head(z_m)
        ssha_hat = ssha_mass_hat + ssha_dyn_hat
        
        return {
            'mu_m': mu_m, 'lv_m': lv_m, 'z_m': z_m,
            'mu_s': mu_s, 'lv_s': lv_s, 'z_s': z_s,
            'mu_d': mu_d, 'lv_d': lv_d, 'z_d': z_d,
            'obp_hat': obp_hat,
            'ssha_mass_hat': ssha_mass_hat,
            'ssha_dyn_hat': ssha_dyn_hat,
            'ssha_hat': ssha_hat,
            'steric_hat': steric_hat,
            's_basin': z_m,
            'W': W, 'A_obp': A_obp, 'A_ssha': A_ssha
        }

def kld(mu, logvar):
    return -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())

def hsic_gaussian(x, y, sigma=None):
    B = x.size(0)
    if sigma is None:
        with torch.no_grad():
            d = torch.cdist(x, x).median()
            sigma = d.detach() + 1e-6
    Kx = torch.exp(-torch.cdist(x, x)**2 / (2*sigma**2 + 1e-8))
    Ky = torch.exp(-torch.cdist(y, y)**2 / (2*sigma**2 + 1e-8))
    H = torch.eye(B, device=x.device) - (1.0/B) * torch.ones(B, B, device=x.device)
    Kc = H @ Kx @ H; Lc = H @ Ky @ H
    hsic = torch.trace(Kc @ Lc) / ((B-1)**2 + 1e-8)
    return hsic

def masked_mse(pred, target, mask):
    w = mask
    num = torch.sum(w * (pred - target)**2)
    den = torch.sum(w) + 1e-8
    return num / den

def global_mean(field, lat):
    w = torch.cos(torch.deg2rad(lat)).view(1,1,-1,1).to(field.device)
    num = torch.sum(field * w); den = torch.sum(w) + 1e-8
    return num / den

def pairwise_hsic(Z):
    K = Z.size(1)
    out = 0.0
    for i in range(K):
        for j in range(i+1, K):
            out = out + hsic_gaussian(Z[:,i:i+1], Z[:,j:j+1])
    return out / max(1, K*(K-1)/2)

def tv(img):  
    return (torch.mean((img[:,1:]-img[:,:-1])**2) + torch.mean((img[1:,:]-img[:-1,:])**2))

def train_model(cfg: Config):
    os.makedirs(cfg.outdir, exist_ok=True)
    with open(os.path.join(cfg.outdir, 'config.json'), 'w') as f:
        json.dump(asdict(cfg), f, indent=2)
    
    X, masks, meta = load_and_preprocess(cfg)
    T, C, H, W = X.shape
    
    idx = np.arange(T)
    idx_train, idx_tmp = train_test_split(idx, test_size=cfg.val_split + cfg.test_split, 
                                          random_state=cfg.seed, shuffle=True)
    rel = cfg.test_split / (cfg.val_split + cfg.test_split)
    idx_val, idx_test = train_test_split(idx_tmp, test_size=rel, 
                                         random_state=cfg.seed, shuffle=True)
    
    def subset(ii):
        return SeaLevelDataset(X[ii], {k: v for k, v in masks.items()})
    
    dl_train = DataLoader(subset(idx_train), batch_size=cfg.batch_size, shuffle=True)
    dl_val = DataLoader(subset(idx_val), batch_size=cfg.batch_size)
    
    model = BetaVAE_Fingerprint(in_ch=C, H=H, W=W, cfg=cfg).to(cfg.device)
    
    param_groups = [
        {'params': model.mass_head.parameters(), 'lr': cfg.lr * 5}, 
        {'params': model.encoder.parameters(), 'lr': cfg.lr},
        {'params': model.dec_steric.parameters(), 'lr': cfg.lr},
        {'params': model.dec_ssha_dyn.parameters(), 'lr': cfg.lr},
    ]
    opt = torch.optim.AdamW(param_groups)
    
    def lr_lambda(epoch):
        if epoch < 10:
            return (epoch + 1) / 10
        return 0.5 * (1 + np.cos(np.pi * (epoch - 10) / (cfg.epochs - 10)))
    
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    
    lat = torch.from_numpy(meta['lat']).to(cfg.device)
    mask_ssha = masks['ssha'].to(cfg.device)
    mask_obp = masks['obp'].to(cfg.device)
    has_steric = ('steric' in masks)
    mask_ster = masks['steric'].to(cfg.device) if has_steric else None
    
    history = {'train': [], 'val': []}
    best_val = float('inf')
    
    def get_reg_weight(epoch, base_weight):
        warmup_epochs = 20
        if epoch < warmup_epochs:
            return base_weight * (epoch + 1) / warmup_epochs
        return base_weight
    
    for epoch in range(cfg.epochs):
        model.train()
        tr_loss = 0.0
        
        sums = {
            'L_ssha': 0.0, 'L_obp': 0.0, 'L_ster': 0.0,
            'Lk_m': 0.0, 'Lk_s': 0.0, 'Lk_d': 0.0,
            'L_hsic': 0.0, 'L_ortho': 0.0, 'L_mean': 0.0,
            'L_time_indep': 0.0, 'L_spatial': 0.0, 'L_entropy': 0.0, 'L_tv': 0.0
        }
        n_batches = 0
        
        spatial_weight = get_reg_weight(epoch, cfg.lambda_spatial_overlap)
        entropy_weight = get_reg_weight(epoch, cfg.lambda_entropy)
        temporal_weight = get_reg_weight(epoch, cfg.lambda_temporal_indep)
        
        for xb, _ in dl_train:
            xb = xb.to(cfg.device)
            out = model(xb)
            
            tgt_ssha = xb[:, 0:1]
            tgt_obp = xb[:, 1:2]
            tgt_st = xb[:, 2:3] if has_steric else None
            
            L_ssha = masked_mse(out['ssha_hat'], tgt_ssha, mask_ssha)
            L_obp = masked_mse(out['obp_hat'], tgt_obp, mask_obp)
            L_ster = torch.tensor(0.0, device=cfg.device)
            if has_steric:
                L_ster = masked_mse(out['steric_hat'], tgt_st, mask_ster)
            
            Lk_m = kld(out['mu_m'], out['lv_m']) * cfg.beta_mass
            Lk_s = kld(out['mu_s'], out['lv_s']) * cfg.beta_steric
            Lk_d = kld(out['mu_d'], out['lv_d']) * cfg.beta_dyn
            
            L_hsic = hsic_gaussian(out['z_m'], out['z_s']) * cfg.hsic_lambda
            
            xm = out['ssha_mass_hat'] - out['ssha_mass_hat'].mean(dim=[2,3], keepdim=True)
            xd = out['ssha_dyn_hat'] - out['ssha_dyn_hat'].mean(dim=[2,3], keepdim=True)
            L_ortho = torch.mean((xm * xd)) * cfg.orthogonality_lambda
            
            gm_mass = global_mean(out['ssha_mass_hat'], lat)
            gm_obp = global_mean(out['obp_hat'], lat)
            L_mean = ((gm_mass - gm_obp)**2) * cfg.mean_align_lambda
            
            L_time_indep = temporal_weight * pairwise_hsic(out['s_basin'])
            
            W = out['W']
            ov = 0.0
            for i in range(cfg.n_basins):
                for j in range(i+1, cfg.n_basins):
                    ov = ov + torch.mean(W[i] * W[j])
            L_spatial_overlap = spatial_weight * ov
            
            eps = 1e-8
            Hpx = -torch.sum(W * torch.log(W + eps), dim=0).mean()
            L_entropy = -entropy_weight * Hpx 
            
            Aobp, Assha = out['A_obp'], out['A_ssha']
            L_tv = 0.0
            for k in range(cfg.n_basins):
                L_tv = L_tv + tv(Aobp[k]) + tv(Assha[k])
            L_tv = cfg.lambda_tv * L_tv
            
            loss = (L_ssha + L_obp + L_ster + Lk_m + Lk_s + Lk_d +
                   L_hsic + L_ortho + L_mean + L_time_indep +
                   L_spatial_overlap + L_entropy + L_tv)
            
            opt.zero_grad()
            loss.backward()
            
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            
            opt.step()
            
            tr_loss += loss.item()  
            
            sums['L_ssha'] += L_ssha.item()
            sums['L_obp'] += L_obp.item()
            sums['L_ster'] += L_ster.item()
            sums['Lk_m'] += Lk_m.item()
            sums['Lk_s'] += Lk_s.item()
            sums['Lk_d'] += Lk_d.item()
            sums['L_hsic'] += L_hsic.item()
            sums['L_ortho'] += L_ortho.item()
            sums['L_mean'] += L_mean.item()
            sums['L_time_indep'] += L_time_indep.item()
            sums['L_spatial'] += L_spatial_overlap.item()
            sums['L_entropy'] += L_entropy.item()
            sums['L_tv'] += L_tv.item()
            n_batches += 1
        
        scheduler.step()
        
        if n_batches > 0:
            means = {k: v/n_batches for k, v in sums.items()}
            print(f"   Epoch {epoch+1} terms: " + 
                  ', '.join(f"{k}={means[k]:.3f}" for k in means.keys()))
        
        tr_loss /= max(1, len(dl_train))
        
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for xb, _ in dl_val:
                xb = xb.to(cfg.device)
                out = model(xb)
                
                tgt_ssha = xb[:, 0:1]
                tgt_obp = xb[:, 1:2]
                tgt_st = xb[:, 2:3] if has_steric else None
                
                L = 0.0
                L += masked_mse(out['ssha_hat'], tgt_ssha, mask_ssha)
                L += masked_mse(out['obp_hat'], tgt_obp, mask_obp)
                if has_steric:
                    L += masked_mse(out['steric_hat'], tgt_st, mask_ster)
                
                L += kld(out['mu_m'], out['lv_m']) * cfg.beta_mass
                L += kld(out['mu_s'], out['lv_s']) * cfg.beta_steric
                L += kld(out['mu_d'], out['lv_d']) * cfg.beta_dyn
                
                L += hsic_gaussian(out['z_m'], out['z_s']) * cfg.hsic_lambda
                
                xm = out['ssha_mass_hat'] - out['ssha_mass_hat'].mean(dim=[2,3], keepdim=True)
                xd = out['ssha_dyn_hat'] - out['ssha_dyn_hat'].mean(dim=[2,3], keepdim=True)
                L += torch.mean(xm * xd) * cfg.orthogonality_lambda
                
                gm_mass = global_mean(out['ssha_mass_hat'], lat)
                gm_obp = global_mean(out['obp_hat'], lat)
                L += ((gm_mass - gm_obp)**2) * cfg.mean_align_lambda
                
                L += temporal_weight * pairwise_hsic(out['s_basin'])
                
                W = out['W']
                Aobp, Assha = out['A_obp'], out['A_ssha']
                ov = 0.0
                for i in range(cfg.n_basins):
                    for j in range(i+1, cfg.n_basins):
                        ov = ov + torch.mean(W[i] * W[j])
                L += spatial_weight * ov
                
                eps = 1e-8
                Hpx = -torch.sum(W * torch.log(W + eps), dim=0).mean()
                L += -entropy_weight * Hpx
                
                Ltv = 0.0
                for k in range(cfg.n_basins):
                    Ltv = Ltv + tv(Aobp[k]) + tv(Assha[k])
                L += cfg.lambda_tv * Ltv
                
                val_loss += L.item()
        
        val_loss /= max(1, len(dl_val))
        
        history['train'].append(tr_loss)
        history['val'].append(val_loss)
        
        print(f"Epoch {epoch+1}/{cfg.epochs} | train {tr_loss:.4f} | val {val_loss:.4f} | "
              f"LR={scheduler.get_last_lr()[0]:.6f}")
        
        if val_loss < best_val:
            best_val = val_loss
            torch.save({'model': model.state_dict(), 'cfg': asdict(cfg)},
                      os.path.join(cfg.outdir, 'best.pt'))
            print(f"Saved best checkpoint (val={best_val:.4f})")
        
        torch.save({'model': model.state_dict(), 'cfg': asdict(cfg)},
                   os.path.join(cfg.outdir, 'last.pt'))
    
    with open(os.path.join(cfg.outdir, 'history.json'), 'w') as f:
        json.dump(history, f, indent=2)
    
    print(f"Training complete. Best validation loss: {best_val:.4f}")
    return model, history

def parse_args():
    ap = argparse.ArgumentParser(description="Train unsupervised fingerprint VAE")
    ap.add_argument("--ssha",  dest="ssha_path",  required=True)
    ap.add_argument("--obp",   dest="obp_path",   required=True)
    ap.add_argument("--steric",dest="steric_path", default=None)
    ap.add_argument("--outdir", default="runs/exp")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--n_basins", type=int, default=4)
    ap.add_argument("--lowpass_win", type=int, default=13)
    ap.add_argument("--smooth_sigma_deg", type=float, default=0.0)
    ap.add_argument("--beta_mass", type=float, default=2.0)
    ap.add_argument("--beta_steric", type=float, default=2.0)
    ap.add_argument("--beta_dyn", type=float, default=2.0)
    ap.add_argument("--hsic_lambda", type=float, default=1.0)
    ap.add_argument("--orthogonality_lambda", type=float, default=1.0)
    ap.add_argument("--laplacian_lambda", type=float, default=2e-3)
    ap.add_argument("--lambda_temporal_indep", type=float, default=1.0)
    ap.add_argument("--lambda_spatial_overlap", type=float, default=1e-3)
    ap.add_argument("--lambda_entropy", type=float, default=1e-3)
    ap.add_argument("--lambda_tv", type=float, default=2e-4)
    ap.add_argument("--val_split", type=float, default=0.15)
    ap.add_argument("--test_split", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    return Config(**vars(ap.parse_args()))

if __name__ == '__main__':
    cfg = parse_args()
    print('[runner] starting…', flush=True)
    train_model(cfg)