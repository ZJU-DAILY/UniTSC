import torch
from torch import nn

from .layers import Encoder, EncoderLayer, FullAttention, AttentionLayer, FourierMixBlock
from .embed import PatchEmbedding


class Transpose(nn.Module):
    def __init__(self, *dims, contiguous: bool = False):
        super().__init__()
        self.dims = dims
        self.contiguous = contiguous

    def forward(self, x):
        x = x.transpose(*self.dims)
        if self.contiguous:
            x = x.contiguous()
        return x


class FlattenHead(nn.Module):
    def __init__(self, n_vars: int, nf: int, target_window: int, head_dropout: float = 0.0):
        super().__init__()
        self.n_vars = n_vars
        self.flatten = nn.Flatten(start_dim=-2)
        self.linear = nn.Linear(nf, target_window)
        self.dropout = nn.Dropout(head_dropout)

    def forward(self, x):
        # x: [B, N, d_model, P_total]
        x = self.flatten(x)        # [B, N, nf]
        x = self.linear(x)         # [B, N, target_window]
        x = self.dropout(x)
        return x


class moving_avg(nn.Module):
    def __init__(self, kernel_size: int, stride: int):
        super().__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=stride, padding=0)

    def forward(self, x):
        # x: [B, L, C]
        B, L, C = x.shape
        pad = (self.kernel_size - 1) // 2
        if pad > 0:
            front = x[:, 0:1, :].repeat(1, pad, 1)
            end = x[:, -1:, :].repeat(1, self.kernel_size - 1 - pad, 1)
            x = torch.cat([front, x, end], dim=1)  # [B, L + kernel_size -1, C]
        x = x.permute(0, 2, 1)                     # [B, C, L']
        x = self.avg(x)                            # [B, C, L]
        x = x.permute(0, 2, 1)                     # [B, L, C]
        return x


class series_decomp(nn.Module):
    """Series decomposition block"""
    def __init__(self, kernel_size: int):
        super().__init__()
        self.moving_avg = moving_avg(kernel_size, stride=1)

    def forward(self, x):
        moving_mean = self.moving_avg(x)
        res = x - moving_mean
        return res, moving_mean


class Model(nn.Module):
    """Multi-scale PatchTST-style backbone with cross-scale fusion + symbolic relation field."""
    def __init__(self, configs):
        super().__init__()
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.use_freq = getattr(configs, "use_freq", True)

        self.decomp = bool(getattr(configs, "decomposition", False))
        if self.decomp:
            self.decomp_module = series_decomp(configs.kernel_size)

        self.patch_len_1 = configs.patch_len
        self.stride_1 = configs.stride
        padding_1 = self.stride_1

        default_patch_len2 = max(2, self.patch_len_1 // 2)
        default_stride2 = max(1, self.stride_1 // 2)
        self.patch_len_2 = getattr(configs, "patch_len2", default_patch_len2)
        self.stride_2 = getattr(configs, "stride2", default_stride2)
        padding_2 = self.stride_2

        self.patch_num_1 = int((self.seq_len - self.patch_len_1) / self.stride_1 + 2)
        self.patch_num_2 = int((self.seq_len - self.patch_len_2) / self.stride_2 + 2)
        self.total_patch_num = self.patch_num_1 + self.patch_num_2

        self.enc_embedding_1 = PatchEmbedding(
            configs.d_model, self.patch_len_1, self.stride_1, padding_1, configs.dropout
        )
        self.enc_embedding_2 = PatchEmbedding(
            configs.d_model, self.patch_len_2, self.stride_2, padding_2, configs.dropout
        )

        self.fourier_block_1 = FourierMixBlock(
            patch_num=self.patch_num_1,
            d_model=configs.d_model,
            max_modes=32,
            p_dropout=configs.dropout,
        )
        self.fourier_block_2 = FourierMixBlock(
            patch_num=self.patch_num_2,
            d_model=configs.d_model,
            max_modes=32,
            p_dropout=configs.dropout,
        )

        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(
                            False,
                            configs.factor,
                            attention_dropout=configs.dropout,
                            output_attention=False,
                        ),
                        configs.d_model,
                        configs.n_heads,
                    ),
                    configs.d_model,
                    configs.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation,
                )
                for _ in range(configs.e_layers)
            ],
            norm_layer=nn.Sequential(
                Transpose(1, 2),
                nn.BatchNorm1d(configs.d_model),
                Transpose(1, 2),
            ),
        )

        self.head_nf = configs.d_model * self.total_patch_num
        if self.task_name in ["long_term_forecast", "short_term_forecast"]:
            self.head = FlattenHead(
                configs.enc_in,
                self.head_nf,
                configs.pred_len,
                head_dropout=configs.dropout,
            )
        elif self.task_name == "anomaly_detection":
            self.head = FlattenHead(
                configs.enc_in,
                self.head_nf,
                configs.seq_len,
                head_dropout=configs.dropout,
            )
        elif self.task_name == "classification":
            self.flatten = nn.Flatten(start_dim=-2)
            self.dropout = nn.Dropout(configs.dropout)
            self.projection = nn.Linear(
                configs.d_model * configs.enc_in, configs.num_class
            )
        elif self.task_name == "imputation":
            self.head = FlattenHead(
                configs.enc_in,
                self.head_nf,
                configs.seq_len,
                head_dropout=configs.dropout,
            )

        self.num_symbols = int(getattr(configs, "num_symbols", 8))
        self.return_symbol = bool(getattr(configs, "return_symbol", False))
        self.rel_attn = nn.MultiheadAttention(
            embed_dim=configs.d_model,
            num_heads=min(configs.n_heads, 4),
            batch_first=True,
        )
        self.symbol_proj = nn.Linear(configs.d_model, self.num_symbols)

    def _multiscale_encode(self, x_enc: torch.Tensor):
        x_enc = x_enc.to(self.enc_embedding_1.value_embedding.weight.dtype)
        # x_enc -> [B, C, L]
        x_enc = x_enc.permute(0, 2, 1)

        enc_out_1, n_vars = self.enc_embedding_1(x_enc)   # [B*N, P1, d]
        enc_out_2, _ = self.enc_embedding_2(x_enc)        # [B*N, P2, d]

        if self.use_freq:
            enc_out_1 = self.fourier_block_1(enc_out_1)
            enc_out_2 = self.fourier_block_2(enc_out_2)

        enc_out_1, _ = self.encoder(enc_out_1)            # [B*N, P1, d]
        enc_out_2, _ = self.encoder(enc_out_2)            # [B*N, P2, d]

        B = x_enc.shape[0]
        enc_out_1 = enc_out_1.view(
            B, n_vars, enc_out_1.shape[-2], enc_out_1.shape[-1]
        )                                                 # [B, N, P1, d]
        enc_out_1 = enc_out_1.permute(0, 1, 3, 2)         # [B, N, d, P1]

        enc_out_2 = enc_out_2.view(
            B, n_vars, enc_out_2.shape[-2], enc_out_2.shape[-1]
        )                                                 # [B, N, P2, d]
        enc_out_2 = enc_out_2.permute(0, 1, 3, 2)         # [B, N, d, P2]

        enc_fused = torch.cat([enc_out_1, enc_out_2], dim=-1)  # [B, N, d, P1+P2]
        return enc_fused, n_vars

    def _relation_symbol(self, enc_fused: torch.Tensor) -> torch.Tensor:
        var_feat = enc_fused.mean(dim=-1)                 # [B, N, d]
        rel_feat, _ = self.rel_attn(var_feat, var_feat, var_feat)  # [B, N, d]
        global_rel = rel_feat.mean(dim=1)                 # [B, d]
        symbol_logits = self.symbol_proj(global_rel)      # [B, K]
        return symbol_logits

    def forecast(self, x_enc: torch.Tensor):
        season, trend = self.decomp_module(x_enc)     # [B, L, C]

        s_mean = season.mean(1, keepdim=True).detach()
        s_norm = season - s_mean
        s_std = torch.sqrt(
            torch.var(s_norm, dim=1, keepdim=True, unbiased=False) + 1e-5
        )
        s_norm = s_norm / s_std

        t_mean = trend.mean(1, keepdim=True).detach()
        t_norm = trend - t_mean
        t_std = torch.sqrt(
            torch.var(t_norm, dim=1, keepdim=True, unbiased=False) + 1e-5
        )
        t_norm = t_norm / t_std

        x_norm = torch.cat([s_norm, t_norm], dim=2)   # [B, L, 2C]

        enc_fused, _ = self._multiscale_encode(x_norm)   # [B, N, d, P_total]
        symbol_logits = self._relation_symbol(enc_fused) # [B, K]

        dec_out = self.head(enc_fused)               # [B, N, Lpred]
        dec_out = dec_out.permute(0, 2, 1)           # [B, Lpred, N=2C]

        C2 = dec_out.shape[-1] // 2
        dec_s, dec_t = dec_out[..., :C2], dec_out[..., C2:]  # [B, Lpred, C] each

        dec_s = dec_s * (s_std[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
        dec_s = dec_s + (s_mean[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))

        dec_t = dec_t * (t_std[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
        dec_t = dec_t + (t_mean[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))

        y = dec_s + dec_t

        if self.return_symbol:
            return y, symbol_logits
        else:
            return y

    def anomaly_detection(self, x_enc: torch.Tensor):
        means = x_enc.mean(1, keepdim=True).detach()
        x_enc = x_enc - means
        stdev = torch.sqrt(
            torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5
        )
        x_enc = x_enc / stdev

        enc_fused, _ = self._multiscale_encode(x_enc)   # [B, N, d, P_total]
        symbol_logits = self._relation_symbol(enc_fused)  # [B, K]

        dec_out = self.head(enc_fused)                  # [B, N, L]
        dec_out = dec_out.permute(0, 2, 1)              # [B, L, N]

        dec_out = dec_out * (
            stdev[:, 0, :].unsqueeze(1).repeat(1, self.seq_len, 1)
        )
        dec_out = dec_out + (
            means[:, 0, :].unsqueeze(1).repeat(1, self.seq_len, 1)
        )

        if self.return_symbol:
            return dec_out, symbol_logits
        else:
            return dec_out

    def classification(self, x_enc: torch.Tensor):
        enc_fused, n_vars = self._multiscale_encode(x_enc)  # [B, N, d, P_total]
        symbol_logits = self._relation_symbol(enc_fused)    # [B, K]

        # flatten + MLP
        enc_out = enc_fused.mean(dim=-1)                    # [B, N, d]
        enc_out = enc_out.reshape(enc_out.shape[0], -1)     # [B, N*d]
        enc_out = self.dropout(enc_out)
        output = self.projection(enc_out)                   # [B, num_classes]

        if self.return_symbol:
            return output, symbol_logits
        else:
            return output

    def imputation(self, x_enc: torch.Tensor, mask: torch.Tensor):
        means = torch.sum(x_enc, dim=1) / torch.sum(mask == 1, dim=1)
        means = means.unsqueeze(1).detach()
        x_enc = x_enc - means
        x_enc = x_enc.masked_fill(mask == 0, 0)
        stdev = torch.sqrt(
            torch.sum(x_enc * x_enc, dim=1) /
            torch.sum(mask == 1, dim=1) + 1e-5
        )
        stdev = stdev.unsqueeze(1).detach()
        x_enc /= stdev

        enc_fused, _ = self._multiscale_encode(x_enc)     # [B, N, d, P]
        symbol_logits = self._relation_symbol(enc_fused)  # [B, K]

        dec_out = self.head(enc_fused)
        dec_out = dec_out.permute(0, 2, 1)                # [B, L, N]

        dec_out = dec_out * (
            stdev[:, 0, :].unsqueeze(1).repeat(1, self.seq_len, 1)
        )
        dec_out = dec_out + (
            means[:, 0, :].unsqueeze(1).repeat(1, self.seq_len, 1)
        )

        if self.return_symbol:
            return dec_out, symbol_logits
        else:
            return dec_out

    def forward(self, x_enc, mask=None):
        if self.task_name in ["long_term_forecast", "short_term_forecast"]:
            if self.return_symbol:
                dec_out, symbol_logits = self.forecast(x_enc)
                dec_out = dec_out[:, -self.pred_len :, :]  # [B, L, D]
                return dec_out, symbol_logits
            else:
                dec_out = self.forecast(x_enc)
                return dec_out[:, -self.pred_len :, :]     # [B, L, D]
        if self.task_name == "anomaly_detection":
            return self.anomaly_detection(x_enc)
        if self.task_name == "classification":
            return self.classification(x_enc)
        if self.task_name == "imputation":
            return self.imputation(x_enc, mask)
        return None
