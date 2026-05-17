import random
from contextlib import contextmanager

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_default_dtype(torch.float32)
    return None

def adjust_learning_rate(optimizer, scheduler, epoch, args, printout=True):
    # lr = args.learning_rate * (0.2 ** (epoch // 2))
    if args.lradj == 'type1':
        lr_adjust = {epoch: args.learning_rate * (0.5 ** ((epoch - 1) // 1))}
    elif args.lradj == 'type2':
        lr_adjust = {
            2: 5e-5, 4: 1e-5, 6: 5e-6, 8: 1e-6,
            10: 5e-7, 15: 1e-7, 20: 5e-8
        }
    elif args.lradj == 'type3':
        lr_adjust = {epoch: args.learning_rate if epoch < 3 else args.learning_rate * (0.9 ** ((epoch - 3) // 1))}
    elif args.lradj == 'constant':
        lr_adjust = {epoch: args.learning_rate}
    elif args.lradj == '3':
        lr_adjust = {epoch: args.learning_rate if epoch < 10 else args.learning_rate * 0.1}
    elif args.lradj == '4':
        lr_adjust = {epoch: args.learning_rate if epoch < 15 else args.learning_rate * 0.1}
    elif args.lradj == '5':
        lr_adjust = {epoch: args.learning_rate if epoch < 25 else args.learning_rate * 0.1}
    elif args.lradj == '6':
        lr_adjust = {epoch: args.learning_rate if epoch < 5 else args.learning_rate * 0.1}
    elif args.lradj == 'TST':
        lr_adjust = {epoch: scheduler.get_last_lr()[0]}
    else:
        raise ValueError

    if epoch in lr_adjust.keys():
        lr = lr_adjust[epoch]
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr
        if printout: print('Updating learning rate to {}'.format(lr))


class EarlyStopping:
    def __init__(self, patience=7, verbose=False, delta=0):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.Inf
        self.delta = delta

    def __call__(self, val_loss, model, path):
        score = -val_loss
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model, path)
        elif score < self.best_score + self.delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model, path)
            self.counter = 0

    def save_checkpoint(self, val_loss, model, path):
        torch.save(model.state_dict(), path + '/' + 'checkpoint.pth')
        self.val_loss_min = val_loss

def add_noise(tensor, noise_level):
    noise = np.random.normal(scale=noise_level, size=tensor.shape)
    noisy_tensor = tensor + noise
    return noisy_tensor

SAX_BPS = {
    3:  [-0.4307273, 0.4307273],
    4:  [-0.67448975, 0.0, 0.67448975],
    5:  [-0.84162123, -0.2533471, 0.2533471, 0.84162123],
    6:  [-0.96742157, -0.4307273, 0.0, 0.4307273, 0.96742157],
    7:  [-1.0675705, -0.5659488, -0.18001237, 0.18001237, 0.5659488, 1.0675705],
    8:  [-1.150349, -0.67448975, -0.31863936, 0.0, 0.31863936, 0.67448975, 1.150349],
    9:  [-1.2206403, -0.7647097, -0.4307273, -0.1397103, 0.1397103, 0.4307273, 0.7647097, 1.2206403],
    10: [-1.2815516, -0.84162123, -0.5244005, -0.2533471, 0.0, 0.2533471, 0.5244005, 0.84162123, 1.2815516]
}

def z_norm(x, time_dim=1, eps=1e-8):
    m = x.mean(dim=time_dim, keepdim=True)
    s = x.std(dim=time_dim, keepdim=True) + eps
    return (x - m) / s

def to_paa(x, w, time_dim=1):
    if time_dim != 1:
        x = x.transpose(time_dim, 1)
    N, L, C = x.shape
    x_flat = x.permute(0,2,1).reshape(-1,1,L)           # [N*C, 1, L]
    paa = F.adaptive_avg_pool1d(x_flat, w).squeeze(1)   # [N*C, w]
    paa = paa.view(N, C, w).permute(0,2,1)              # [N, w, C]
    return paa

def sax_symbols(paa, alphabet=7, device=None):
    bps = torch.tensor(SAX_BPS[alphabet], device=device or paa.device, dtype=paa.dtype)
    sym = torch.bucketize(paa, bps)  # [N,w,C]
    return sym.to(torch.int16)

def hamming_min_update(sym, chosen_sym):
    a = sym.unsqueeze(1) != chosen_sym.unsqueeze(0)  # [N,M,w,C] bool
    d = a.float().mean(dim=(-1,-2))                  # [N,M]
    return d

def fps_on_symbols(sym, K, seed_idx=0):
    N = sym.size(0)
    chosen = [seed_idx]
    min_dist = torch.full((N,), float('inf'), device=sym.device)
    min_dist = torch.minimum(min_dist, hamming_min_update(sym, sym[seed_idx:seed_idx+1]).squeeze(1))
    while len(chosen) < K:
        cand = torch.argmax(min_dist).item()
        chosen.append(cand)
        d_new = hamming_min_update(sym, sym[cand:cand+1]).squeeze(1)
        min_dist = torch.minimum(min_dist, d_new)
        min_dist[cand] = -1.0
    return torch.tensor(chosen, device=sym.device, dtype=torch.long)

def select_diverse_by_sax(x, K, w=16, alphabet=7, time_dim=1):
    xz = z_norm(x, time_dim=time_dim)
    paa = to_paa(xz, w=w, time_dim=time_dim)                  # [N,w,C]
    sym = sax_symbols(paa, alphabet=alphabet, device=x.device)
    var_per_seq = xz.var(dim=time_dim).mean(dim=-1)           # [N]
    seed = torch.argmax(var_per_seq).item()
    idx = fps_on_symbols(sym, K, seed_idx=seed)               # [K]
    return idx


def get_ts_dataset(args, train_data, N=500):
    train_loader = DataLoader(
        train_data,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        drop_last=False,
        pin_memory=True)
    xs, ys = [], []
    for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(train_loader):
        xs.append(batch_x)
        ys.append(batch_y)

    x = torch.cat(xs, dim=0)
    y = torch.cat(ys, dim=0)

    total = x.size(0)
    K = min(N, total)
    idx = torch.randperm(total)[:K]
    # idx = select_diverse_by_sax(x, K, w=16, alphabet=7, time_dim=1)

    x_sys = torch.index_select(x, 0, idx)
    y_sys = torch.index_select(y, 0, idx)


    return x_sys, y_sys


class ModelEMA:
    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.shadow = {n: p.clone().detach() for n, p in model.named_parameters() if p.requires_grad}
        self.backup = None

    @torch.no_grad()
    def update(self, model):
        for n, p in model.named_parameters():
            if not p.requires_grad:
                continue
            self.shadow[n].mul_(self.decay).add_(p.detach(), alpha=1.0 - self.decay)

    @contextmanager
    def average_parameters(self, model):
        # swap to EMA params
        self.backup = {}
        for n, p in model.named_parameters():
            if not p.requires_grad:
                continue
            self.backup[n] = p.data.clone()
            p.data.copy_(self.shadow[n])
        try:
            yield
        finally:
            # restore
            for n, p in model.named_parameters():
                if not p.requires_grad:
                    continue
                p.data.copy_(self.backup[n])
            self.backup = None

def build_imputation_mask(x, mask_rate=0.2):
    device = x.device
    base_mask = torch.ones_like(x, device=device)

    if torch.isnan(x).any():
        base_mask = (~torch.isnan(x)).float()

    if mask_rate <= 0:
        mask = base_mask
    else:
        rand = torch.rand_like(x, device=device)
        rand_mask = (rand > mask_rate).float()
        mask = base_mask * rand_mask

    obs_per_series = mask.sum(dim=1, keepdim=True)  # [B, 1, C]
    need_fix = (obs_per_series == 0)
    if need_fix.any():
        mask[:, 0, :][need_fix.squeeze(1)] = 1.0

    return mask

def init_synthetic_dataset(args, train_data):
    train_loader = DataLoader(
        train_data,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        drop_last=False,
        pin_memory=True
    )
    xs, ys = [], []
    for batch_x, batch_y, batch_x_mark, batch_y_mark in train_loader:
        xs.append(batch_x)
        ys.append(batch_y)

    x_all = torch.cat(xs, dim=0)  # [N_real, seq_len, C]
    y_all = torch.cat(ys, dim=0)  # [N_real, pred_len, C_out]

    total = x_all.size(0)
    if total == 0:
        raise RuntimeError("No training samples found when initializing synthetic dataset.")

    K = 96
    if K > total:
        K = total

    mode = 'dcddm_real'

    if mode == "noise":
        x_sys = torch.randn(K, x_all.size(1), x_all.size(2), device=args.device)
        y_sys = torch.randn(K, y_all.size(1), y_all.size(2), device=args.device)
        return x_sys, y_sys

    if mode == "dcddm_real":
        perm = torch.randperm(total)[:K]
        idx = perm
    else:
        if K >= total:
            idx = torch.arange(total)
        else:
            start = torch.randint(0, total - K, (1,)).item()
            idx = torch.arange(start, start + K)

    x_sys = x_all[idx].to(args.device).contiguous()
    y_sys = y_all[idx].to(args.device).contiguous()
    return x_sys, y_sys