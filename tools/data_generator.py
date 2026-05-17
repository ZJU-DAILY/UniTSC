import torch
import torch.nn as nn
import numpy as np
import os


def _ensure_tensor(data, device, dtype):
    if isinstance(data, dict) and "feat_syn" in data:
        data = data["feat_syn"]
    tensor = data if torch.is_tensor(data) else torch.as_tensor(data)
    if tensor.dtype != dtype:
        tensor = tensor.to(dtype=dtype)
    return tensor.to(device=device)


class ForecastDataGenerator(nn.Module):
    def __init__(self, true_series, args, device="cuda", inter_step=4):
        super().__init__()
        self.args = args
        self.device = device
        self.inter_step = inter_step

        self.true_series = true_series.detach().clone().to(device)

        window_size = self.args.seq_len + self.args.pred_len
        self.num_windows = self.args.N_syn
        self.dist_L = window_size + (self.num_windows - 1) * self.inter_step

        self.num_channels = self.true_series.shape[0]  # C

        self.feat_syn = nn.Parameter(
            torch.zeros(self.num_channels, 1, self.dist_L, device=self.device)
        )

        self.reset_parameters()

        self.optimizer_feat = torch.optim.Adam([self.feat_syn], lr=args.lr_ts)
        self.optimizer_feat.zero_grad()

        print('feat_sym: ({})'.format(self.feat_syn.shape))

    def reset_parameters(self):
        with torch.no_grad():
            total_real_len = self.true_series.shape[2]

            if total_real_len < self.dist_L:
                repeat_times = (self.dist_L // total_real_len) + 1
                temp_data = self.true_series.repeat(1, 1, repeat_times)
                start_idx = 0
            else:
                start_idx = torch.randint(
                    0,
                    total_real_len - self.dist_L + 1,
                    (1,),
                    device=self.device,
                ).item()
                temp_data = self.true_series

            self.feat_syn.copy_(temp_data[:, :, start_idx:start_idx + self.dist_L])

    @staticmethod
    def _generate_windows(
        X: torch.Tensor,
        num_timesteps_input: int,
        num_timesteps_output: int,
        inter_step: int,
    ):
        X = X[:, :, :]
        window = num_timesteps_input + num_timesteps_output

        indices = [
            (i, i + window)
            for i in range(0, X.shape[2] - window + 1, inter_step)
        ]

        features, target = [], []
        for i, j in indices:
            features.append(X[:, :, i:i + num_timesteps_input].permute(0, 2, 1))
            target.append(X[:, 0, i + num_timesteps_input:j])

        x = torch.stack(features, dim=0)
        y = torch.stack(target, dim=0)
        return x, y

    def get_synthetic_dataset(self):
        syn_X_raw, syn_Y_raw = self._generate_windows(
            self.feat_syn,
            num_timesteps_input=self.args.seq_len,
            num_timesteps_output=self.args.pred_len,
            inter_step=self.inter_step,
        )

        syn_X_total = syn_X_raw.squeeze(-1).permute(0, 2, 1).contiguous()
        syn_Y_total = syn_Y_raw.permute(0, 2, 1).contiguous()

        return syn_X_total, syn_Y_total

    def save_syn(self, save_dir: str, name: str):
        os.makedirs(save_dir, exist_ok=True)
        torch.save(self.feat_syn.detach().cpu(), os.path.join(save_dir, f"feat_{name}.pt"))

    def load_syn(self, save_dir: str, name: str = "best"):
        path = os.path.join(save_dir, f"feat_{name}.pt")
        syn_feat = torch.load(path, map_location="cpu")
        syn_feat = _ensure_tensor(syn_feat, self.device, self.feat_syn.dtype)
        with torch.no_grad():
            self.feat_syn.copy_(syn_feat)


class ImputationDataGenerator(nn.Module):
    def __init__(self, true_series, args, device="cuda", inter_step=4):
        super().__init__()
        self.args = args
        self.device = device
        self.inter_step = inter_step

        # true_series: [C, 1, L]
        self.true_series = true_series.detach().clone().to(device)

        self.num_windows = getattr(self.args, "N_syn", 96)
        self.dist_L = self.args.seq_len + (self.num_windows - 1) * self.inter_step

        self.num_channels = self.true_series.shape[0]  # C

        self.feat_syn = nn.Parameter(
            torch.zeros(self.num_channels, 1, self.dist_L, device=self.device)
        )

        self.reset_parameters()

        self.optimizer_feat = torch.optim.Adam([self.feat_syn], lr=args.lr_ts)
        self.optimizer_feat.zero_grad()

        print('feat_syn (imputation): ({})'.format(self.feat_syn.shape))

    def reset_parameters(self):
        with torch.no_grad():
            total_real_len = self.true_series.shape[2]

            if total_real_len < self.dist_L:
                repeat_times = (self.dist_L // total_real_len) + 1
                temp_data = self.true_series.repeat(1, 1, repeat_times)
                start_idx = 0
            else:
                start_idx = torch.randint(
                    0,
                    total_real_len - self.dist_L + 1,
                    (1,),
                    device=self.device,
                ).item()
                temp_data = self.true_series

            self.feat_syn.copy_(temp_data[:, :, start_idx:start_idx + self.dist_L])

    def get_synthetic_dataset(self):
        X = self.feat_syn  # [C, 1, L]
        seq_len = self.args.seq_len

        indices = [
            i
            for i in range(0, X.shape[2] - seq_len + 1, self.inter_step)
        ]

        indices = indices[: self.num_windows]

        windows = []
        for i in indices:
            win = X[:, :, i:i + seq_len].permute(0, 2, 1)  # [C, seq_len, 1]
            windows.append(win)

        syn_X_raw = torch.stack(windows, dim=0)  # [B, C, seq_len, 1]
        syn_X_total = syn_X_raw.squeeze(-1).permute(0, 2, 1).contiguous()  # [B, seq_len, C]
        syn_Y_total = syn_X_total.clone()

        return syn_X_total, syn_Y_total

    def save_syn(self, save_dir: str, name: str):
        os.makedirs(save_dir, exist_ok=True)
        torch.save(self.feat_syn.detach().cpu(), os.path.join(save_dir, f"feat_{name}.pt"))

    def load_syn(self, save_dir: str, name: str = "best"):
        path = os.path.join(save_dir, f"feat_{name}.pt")
        syn_feat = torch.load(path, map_location="cpu")
        syn_feat = _ensure_tensor(syn_feat, self.device, self.feat_syn.dtype)
        with torch.no_grad():
            self.feat_syn.copy_(syn_feat)


class ClassificationDataGenerator(nn.Module):
    def __init__(self, train_loader, num_class, args, device, spc=10):
        super().__init__()
        self.args = args
        self.device = device
        self.num_class = int(num_class)
        self.spc = int(spc)
        self.seq_len = int(args.seq_len)
        self.enc_in = int(args.enc_in)

        self.feat_syn = nn.Parameter(
            torch.zeros(self.num_class * self.spc, self.seq_len, self.enc_in, device=self.device)
        )

        self.syn_labels = torch.tensor(
            [c for c in range(self.num_class) for _ in range(self.spc)],
            dtype=torch.long, device=self.device
        )

        self.reset_parameters(train_loader)
        self.optimizer_feat = torch.optim.Adam([self.feat_syn], lr=args.lr_ts)

    @staticmethod
    def _unpack_xy(batch):
        if isinstance(batch, dict):
            x = batch.get("x", None) or batch.get("X", None) or batch.get("data", None)
            y = batch.get("y", None) or batch.get("Y", None) or batch.get("label", None) or batch.get("labels", None)
            if x is None or y is None:
                vals = list(batch.values())
                if len(vals) < 2:
                    raise ValueError("Cannot unpack batch dict: expected at least 2 values.")
                x, y = vals[0], vals[1]
            return x, y
        if isinstance(batch, (list, tuple)):
            if len(batch) < 2:
                raise ValueError("Cannot unpack batch tuple/list: expected at least (x, y).")
            return batch[0], batch[1]
        return batch

    def _normalize_labels(self, y: torch.Tensor) -> torch.Tensor:
        y = torch.as_tensor(y).long().view(-1)

        # Prefer an explicit offset detected in distill_cls.py if present.
        offset = int(getattr(self.args, "label_offset", 0))
        if offset != 0:
            return y - offset

        # Auto-detect common case: 1..K
        if y.numel() > 0:
            y_min, y_max = int(y.min().item()), int(y.max().item())
            if y_min == 1 and y_max == self.num_class:
                return y - 1

        return y

    def _fix_x_shape(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.as_tensor(x).float()

        # Handle single sample without batch dim: [L,C] or [C,L]
        if x.dim() == 2:
            if x.size(1) == self.enc_in:
                x = x.unsqueeze(0)  # [1, L, C]
            elif x.size(0) == self.enc_in:
                x = x.t().unsqueeze(0)  # [1, L, C]
            else:
                x = x.unsqueeze(0)

        if x.dim() != 3:
            raise ValueError(f"Unexpected x dim={x.dim()}, shape={tuple(x.shape)}")

        # Convert [B,C,L] -> [B,L,C] when needed
        if x.size(1) == self.enc_in and x.size(2) == self.seq_len:
            x = x.permute(0, 2, 1).contiguous()

        # Enforce last dim = enc_in
        if x.size(-1) != self.enc_in:
            if x.size(1) == self.enc_in:
                x = x.permute(0, 2, 1).contiguous()
            if x.size(-1) != self.enc_in:
                raise ValueError(f"Feature dim mismatch: expected enc_in={self.enc_in}, got shape {tuple(x.shape)}")

        # Pad/truncate time dimension to seq_len
        L = x.size(1)
        if L < self.seq_len:
            pad_len = self.seq_len - L
            pad = torch.zeros(x.size(0), pad_len, self.enc_in, dtype=x.dtype, device=x.device)
            x = torch.cat([x, pad], dim=1)
        elif L > self.seq_len:
            x = x[:, : self.seq_len, :]

        return x

    def reset_parameters(self, train_loader):
        with torch.no_grad():
            per_class = {c: [] for c in range(self.num_class)}
            any_samples = []

            for batch in train_loader:
                x, y = self._unpack_xy(batch)
                x = self._fix_x_shape(x)  # [B, seq_len, enc_in]
                y = self._normalize_labels(y)

                any_samples.append(x.detach().cpu())
                y_cpu = y.detach().cpu()

                for c in range(self.num_class):
                    need = self.spc - sum(t.size(0) for t in per_class[c])
                    if need <= 0:
                        continue
                    idx = (y_cpu == c).nonzero(as_tuple=False).view(-1)
                    if idx.numel() == 0:
                        continue
                    take = min(need, idx.numel())
                    perm = torch.randperm(idx.numel())[:take]
                    sel = idx[perm]
                    per_class[c].append(x.index_select(0, sel.to(x.device)).detach().cpu())

                if all(sum(t.size(0) for t in per_class[c]) >= self.spc for c in range(self.num_class)):
                    break

            if len(any_samples) == 0:
                raise RuntimeError("train_loader produced no batches; cannot initialize synthetic data.")

            any_pool = torch.cat(any_samples, dim=0)  # [N, seq_len, enc_in] on CPU

            for c in range(self.num_class):
                base = c * self.spc
                if len(per_class[c]) == 0:
                    print(f"[Warn] Class {c} has 0 real samples in train split. "
                          f"Init synthetic data by sampling from other classes.")
                    x_c = any_pool
                else:
                    x_c = torch.cat(per_class[c], dim=0)

                if x_c.size(0) >= self.spc:
                    sel = torch.randperm(x_c.size(0))[: self.spc]
                    x_sel = x_c.index_select(0, sel)
                else:
                    idx = torch.randint(0, x_c.size(0), (self.spc,))
                    x_sel = x_c.index_select(0, idx)

                self.feat_syn[base:base + self.spc].copy_(x_sel.to(self.device))

    def get_synthetic_dataset(self):
        return self.feat_syn, self.syn_labels

    def save_syn(self, save_dir: str, name: str):
        os.makedirs(save_dir, exist_ok=True)
        torch.save(self.feat_syn.detach().cpu(), os.path.join(save_dir, f"feat_{name}.pt"))
        torch.save(self.syn_labels.detach().cpu(), os.path.join(save_dir, f"label_{name}.pt"))


class AnomalyDataGenerator(nn.Module):
    def __init__(self, true_series, args, device="cuda", inter_step=4):
        super().__init__()
        self.args = args
        self.device = device
        self.inter_step = inter_step

        # true_series: [C, 1, L]
        self.true_series = true_series.detach().clone().to(device)

        self.num_windows = getattr(self.args, "N_syn", 96)
        self.dist_L = self.args.seq_len + (self.num_windows - 1) * self.inter_step

        self.num_channels = self.true_series.shape[0]  # C

        self.feat_syn = nn.Parameter(
            torch.zeros(self.num_channels, 1, self.dist_L, device=self.device)
        )

        self.reset_parameters()
        self.optimizer_feat = torch.optim.Adam([self.feat_syn], lr=args.lr_ts)
        self.optimizer_feat.zero_grad()

        print("feat_syn (anomaly): ({})".format(self.feat_syn.shape))

    def reset_parameters(self):
        with torch.no_grad():
            total_real_len = self.true_series.shape[2]
            if total_real_len < self.dist_L:
                repeat_times = (self.dist_L // total_real_len) + 1
                temp_data = self.true_series.repeat(1, 1, repeat_times)
                start_idx = 0
            else:
                start_idx = torch.randint(
                    0, total_real_len - self.dist_L + 1, (1,), device=self.device
                ).item()
                temp_data = self.true_series

            self.feat_syn.copy_(temp_data[:, :, start_idx:start_idx + self.dist_L])

    def get_synthetic_dataset(self):
        X = self.feat_syn  # [C, 1, dist_L]
        seq_len = self.args.seq_len

        indices = [i for i in range(0, X.shape[2] - seq_len + 1, self.inter_step)]
        indices = indices[: self.num_windows] 

        windows = []
        for i in indices:
            win = X[:, :, i:i + seq_len].permute(0, 2, 1)  # [C, seq_len, 1]
            windows.append(win)

        syn_X_raw = torch.stack(windows, dim=0)  # [B, C, seq_len, 1]
        syn_X_total = syn_X_raw.squeeze(-1).permute(0, 2, 1).contiguous()  # [B, seq_len, C]
        syn_Y_total = syn_X_total.clone()
        return syn_X_total, syn_Y_total

    def save_syn(self, save_dir: str, name: str):
        os.makedirs(save_dir, exist_ok=True)
        torch.save(self.feat_syn.detach().cpu(), os.path.join(save_dir, f"feat_{name}.pt"))

    def load_syn(self, save_dir: str, name: str = "best"):
        path = os.path.join(save_dir, f"feat_{name}.pt")
        syn_feat = torch.load(path, map_location="cpu")
        syn_feat = _ensure_tensor(syn_feat, self.device, self.feat_syn.dtype)
        with torch.no_grad():
            self.feat_syn.copy_(syn_feat)
