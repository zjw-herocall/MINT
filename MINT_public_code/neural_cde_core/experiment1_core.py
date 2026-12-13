
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple, Dict
import logging

logger = logging.getLogger(__name__)

class ContinuousTimePositionalEncoding(nn.Module):
    """
    Continuous-time positional encoding via Fourier features.
    Input: timestamps [B,T] float
    Output: time_embed [B,T,d_model]
    """
    def __init__(self, d_model: int, n_freq: int = 32, learnable: bool = True):
        super().__init__()
        self.n_freq = n_freq
        if learnable:
            self.omega = nn.Parameter(torch.randn(n_freq) * 0.1)
        else:
            # log-spaced fixed frequencies
            omega = torch.exp(torch.linspace(math.log(1e-2), math.log(1e2), n_freq))
            self.register_buffer("omega", omega)
        self.proj = nn.Linear(2 * n_freq, d_model)

    def forward(self, timestamps: torch.Tensor) -> torch.Tensor:
        # timestamps: [B,T]
        t = timestamps
        t0 = t[:, :1]
        denom = (t[:, -1:] - t0).clamp_min(1e-8)
        tn = (t - t0) / denom  # normalize to [0,1] per sample

        angles = tn.unsqueeze(-1) * self.omega.view(1, 1, -1)  # [B,T,K]
        feat = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)  # [B,T,2K]
        return self.proj(feat)  # [B,T,d_model]

class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        self.d_model = d_model
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() *
                             (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor, timestamps: Optional[torch.Tensor] = None) -> torch.Tensor:
        batch_size, seq_len, features = x.shape
        if timestamps is not None:
            normalized_timestamps = timestamps / timestamps.max() * (self.pe.size(1) - 1)
            normalized_timestamps = torch.clamp(normalized_timestamps, 0, self.pe.size(1) - 1)
            time_indices = normalized_timestamps.long()
            pe_expanded = self.pe.expand(batch_size, -1, -1).to(x.device)
            time_indices = time_indices.to(x.device)
            time_encoding = pe_expanded.gather(1, time_indices.unsqueeze(-1).expand(-1, -1, self.d_model))
            if features != self.d_model:
                if not hasattr(self, 'feature_projection'):
                    self.feature_projection = nn.Linear(self.d_model, features).to(x.device)
                time_encoding = self.feature_projection(time_encoding)
            return x + time_encoding
        else:
            seq_len = x.size(1)
            pe = self.pe[:, :seq_len, :].to(x.device)
            if features != self.d_model:
                if not hasattr(self, 'feature_projection'):
                    self.feature_projection = nn.Linear(self.d_model, features).to(x.device)
                pe = self.feature_projection(pe)
            return x + pe

class ObservationAwareEncoder(nn.Module):

    def __init__(self, d_inp: int, d_model: int, max_len: int = 200, time_encoding_type: str = "ctpe"):
        super().__init__()
        self.d_model = d_model
        self.time_encoding_type = time_encoding_type
        self.value_encoder = nn.Linear(d_inp, d_model)
        self.observation_encoder = nn.Sequential(
            nn.Linear(d_inp, d_model // 4),
            nn.ReLU(),
            nn.Linear(d_model // 4, d_model)
        )
        if time_encoding_type == "ctpe":
            self.ctpe = ContinuousTimePositionalEncoding(d_model=d_model, n_freq=32, learnable=True)
        else:
            self.positional_encoding = PositionalEncoding(d_model, max_len)
        self.fusion_gate = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.Sigmoid()
        )
        self.layer_norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, mask: torch.Tensor, timestamps: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        batch_size, seq_len, n_features = x.shape
        value_embed = self.value_encoder(x)
        obs_embed = self.observation_encoder(mask)
        if timestamps is not None:
            if self.time_encoding_type == "ctpe":
                time_embed = self.ctpe(timestamps)  # [B,T,d_model]
            else:
                time_embed = self.positional_encoding(x, timestamps)
        else:
            positions = torch.arange(seq_len, device=x.device).unsqueeze(0).expand(batch_size, -1)
            time_embed = self.positional_encoding(x, positions)
        if time_embed.shape[-1] != self.d_model:
            if not hasattr(self, 'time_projection'):
                self.time_projection = nn.Linear(time_embed.shape[-1], self.d_model).to(x.device)
            time_embed = self.time_projection(time_embed)
        concat_embed = torch.cat([value_embed, obs_embed, time_embed], dim=-1)
        gate = self.fusion_gate(concat_embed)
        mask_aggregate = mask.mean(dim=-1, keepdim=True)
        value_weight = gate * mask_aggregate
        obs_weight = gate * (1 - mask_aggregate)
        encoded = (value_weight * value_embed +
                  obs_weight * obs_embed +
                  time_embed)
        encoded = self.layer_norm(encoded)
        observation_info = {
            'mask_ratio': mask.float().mean(dim=-1),
            'feature_mask': mask,
            'observation_embed': obs_embed
        }
        return encoded, observation_info


# ===== Neural CDE (Piecewise Linear) =====
class NeuralCDEVectorField(nn.Module):
    def __init__(self, hidden_channels: int, input_channels: int, vf_hidden: int = 128, dropout: float = 0.1):
        super().__init__()
        self.hidden_channels = hidden_channels
        self.input_channels = input_channels
        self.net = nn.Sequential(
            nn.Linear(hidden_channels, vf_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(vf_hidden, vf_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(vf_hidden, hidden_channels * input_channels)
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        B, H = h.shape
        out = self.net(h)
        return out.view(B, self.hidden_channels, self.input_channels)

class NeuralCDEEncoder(nn.Module):
    def __init__(
        self,
        d_model: int,
        use_time_channel: bool = True,
        use_mask_ratio: bool = True,
        vf_hidden: int = 128,
        dropout: float = 0.1,
        layer_norm: bool = True
    ):
        super().__init__()
        self.d_model = d_model
        self.use_time_channel = use_time_channel
        self.use_mask_ratio = use_mask_ratio
        input_channels = d_model
        if use_time_channel:
            input_channels += 1
        if use_mask_ratio:
            input_channels += 1
        self.input_channels = input_channels
        self.init = nn.Linear(input_channels, d_model)
        self.vf = NeuralCDEVectorField(
            hidden_channels=d_model,
            input_channels=input_channels,
            vf_hidden=vf_hidden,
            dropout=dropout
        )
        self.dropout = nn.Dropout(dropout)
        self.ln = nn.LayerNorm(d_model) if layer_norm else None

    @staticmethod
    def _normalize_timestamps(timestamps: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
        t0 = timestamps[:, :1]
        t1 = timestamps[:, -1:]
        denom = (t1 - t0).clamp_min(eps)
        return (timestamps - t0) / denom

    def forward(
        self,
        x_encoded: torch.Tensor,
        timestamps: Optional[torch.Tensor] = None,
        observation_info: Optional[Dict[str, torch.Tensor]] = None,
        return_sequence: bool = True
    ) -> torch.Tensor:
        B, T, D = x_encoded.shape
        device = x_encoded.device
        X_parts = [x_encoded]
        if self.use_time_channel:
            if timestamps is None:
                t = torch.linspace(0, 1, T, device=device).unsqueeze(0).repeat(B, 1)
            else:
                t = self._normalize_timestamps(timestamps.to(device))
            X_parts.append(t.unsqueeze(-1))
        if self.use_mask_ratio:
            if observation_info is None or 'mask_ratio' not in observation_info:
                mr = torch.ones(B, T, device=device)
            else:
                mr = observation_info['mask_ratio'].to(device)
            X_parts.append(mr.unsqueeze(-1))
        X = torch.cat(X_parts, dim=-1)
        with torch.cuda.amp.autocast(enabled=False):
            h = self.init(X[:, 0, :])
            h = h.to(self.init.weight.dtype)
        if self.ln is not None:
            h = self.ln(h)
        if not return_sequence:
            for i in range(T - 1):
                dX = X[:, i + 1, :] - X[:, i, :]
                with torch.cuda.amp.autocast(enabled=False):
                    A = self.vf(h)
                    dh = torch.bmm(A, dX.unsqueeze(-1)).squeeze(-1)
                    h = h + self.dropout(dh)
                    if self.ln is not None:
                        h = self.ln(h)
            return h
        h_seq = [h]
        for i in range(T - 1):
            dX = X[:, i + 1, :] - X[:, i, :]
            with torch.cuda.amp.autocast(enabled=False):
                A = self.vf(h)
                dh = torch.bmm(A, dX.unsqueeze(-1)).squeeze(-1)
                dh = torch.clamp(dh, min=-1e2, max=1e2)
                h = h + self.dropout(dh)
                if self.ln is not None:
                    h = self.ln(h)
            h_seq.append(h)
        return torch.stack(h_seq, dim=1).contiguous()

class NeuralCDEDualDynamics(nn.Module):

    def __init__(
        self,
        d_model: int,
        use_time_channel: bool = True,
        use_mask_ratio: bool = True,
        vf_hidden: int = 128,
        dropout: float = 0.1,
        layer_norm: bool = True
    ):
        super().__init__()
        self.d_model = d_model // 2  
        self.use_time_channel = use_time_channel
        self.use_mask_ratio = use_mask_ratio

        val_input_channels = d_model // 2
        if use_time_channel:
            val_input_channels += 1
        self.val_input_channels = val_input_channels
        self.val_init = nn.Linear(val_input_channels, self.d_model)
        self.vf_val = NeuralCDEVectorField(
            hidden_channels=self.d_model,
            input_channels=val_input_channels,
            vf_hidden=vf_hidden,
            dropout=dropout
        )

        miss_input_channels = d_model // 2 + 1  # mask + mask_ratio
        self.miss_input_channels = miss_input_channels
        self.miss_init = nn.Linear(miss_input_channels, self.d_model)
        self.vf_miss = NeuralCDEVectorField(
            hidden_channels=self.d_model,
            input_channels=miss_input_channels,
            vf_hidden=vf_hidden,
            dropout=dropout
        )

        self.dropout = nn.Dropout(dropout)
        self.ln_val = nn.LayerNorm(self.d_model) if layer_norm else None
        self.ln_miss = nn.LayerNorm(self.d_model) if layer_norm else None

    @staticmethod
    def _normalize_timestamps(timestamps: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
        t0 = timestamps[:, :1]
        t1 = timestamps[:, -1:]
        denom = (t1 - t0).clamp_min(eps)
        return (timestamps - t0) / denom

    def forward(
        self,
        x_encoded: torch.Tensor,
        mask: torch.Tensor,
        timestamps: Optional[torch.Tensor] = None,
        observation_info: Optional[Dict[str, torch.Tensor]] = None,
        return_sequence: bool = True
    ) -> torch.Tensor:
        B, T = x_encoded.shape[:2]
        device = x_encoded.device

        if observation_info is None or 'z_val' not in observation_info or 'z_miss' not in observation_info:
            raise ValueError("NeuralCDEDualDynamics requires separate value and missing streams in observation_info")


        X_val_base = observation_info['z_val']  # [B, T, d_model//2]
        X_miss_base = observation_info['z_miss']  # [B, T, d_model//2]

        if self.use_time_channel:
            if timestamps is None:
                t = torch.linspace(0, 1, T, device=device).unsqueeze(0).repeat(B, 1)
            else:
                t = self._normalize_timestamps(timestamps.to(device))
            X_val = torch.cat([X_val_base, t.unsqueeze(-1)], dim=-1)  # [B, T, d_model//2 + 1]
        else:
            X_val = X_val_base  # [B, T, d_model//2]

        mask_float = mask.float()
        if observation_info is not None and 'mask_ratio' in observation_info:
            mr = observation_info['mask_ratio'].to(device)
        else:
            mr = mask_float.mean(dim=-1)
        X_miss = torch.cat([X_miss_base, mr.unsqueeze(-1)], dim=-1)  # [B, T, d_model//2 + 1]

        with torch.cuda.amp.autocast(enabled=False):
            h_val = self.val_init(X_val[:, 0, :])
            h_miss = self.miss_init(X_miss[:, 0, :])
            h_val = h_val.to(self.val_init.weight.dtype)
            h_miss = h_miss.to(self.miss_init.weight.dtype)

        if not return_sequence:
            for i in range(T - 1):
                dX_val = X_val[:, i + 1, :] - X_val[:, i, :]
                dX_miss = X_miss[:, i + 1, :] - X_miss[:, i, :]

                with torch.cuda.amp.autocast(enabled=False):
                    A_val = self.vf_val(h_val)
                    A_miss = self.vf_miss(h_miss)

                    dh_val = torch.bmm(A_val, dX_val.unsqueeze(-1)).squeeze(-1)
                    dh_miss = torch.bmm(A_miss, dX_miss.unsqueeze(-1)).squeeze(-1)

                    h_val = h_val + self.dropout(dh_val)
                    h_miss = h_miss + self.dropout(dh_miss)
                    if self.ln_val is not None:
                        h_val = self.ln_val(h_val)
                    if self.ln_miss is not None:
                        h_miss = self.ln_miss(h_miss)

            return torch.cat([h_val, h_miss], dim=-1)

        h_seq = [torch.cat([h_val, h_miss], dim=-1)]
        for i in range(T - 1):
            dX_val = X_val[:, i + 1, :] - X_val[:, i, :]
            dX_miss = X_miss[:, i + 1, :] - X_miss[:, i, :]

            with torch.cuda.amp.autocast(enabled=False):
                A_val = self.vf_val(h_val)
                A_miss = self.vf_miss(h_miss)

                dh_val = torch.bmm(A_val, dX_val.unsqueeze(-1)).squeeze(-1)
                dh_miss = torch.bmm(A_miss, dX_miss.unsqueeze(-1)).squeeze(-1)

                dh_val = torch.clamp(dh_val, min=-1e2, max=1e2)
                dh_miss = torch.clamp(dh_miss, min=-1e2, max=1e2)

                h_val = h_val + self.dropout(dh_val)
                h_miss = h_miss + self.dropout(dh_miss)

                if self.ln_val is not None:
                    h_val = self.ln_val(h_val)
                if self.ln_miss is not None:
                    h_miss = self.ln_miss(h_miss)

            h_seq.append(torch.cat([h_val, h_miss], dim=-1))

        return torch.stack(h_seq, dim=1).contiguous()

class ValueEncoder(nn.Module):
    def __init__(self, d_inp: int, d_model: int):
        super().__init__()
        self.proj = nn.Linear(d_inp, d_model)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)

class MissingnessEncoder(nn.Module):
    def __init__(self, d_inp: int, d_model: int, use_dual_dynamics: bool = False):
        super().__init__()
        if use_dual_dynamics:
            self.net = nn.Sequential(
                nn.Linear(d_inp + 1, d_model // 2),
                nn.ReLU(),
                nn.Linear(d_model // 2, d_model)
            )
        else:
            self.net = nn.Sequential(
                nn.Linear(d_inp + 1, d_model // 2),
                nn.ReLU(),
                nn.Linear(d_model // 2, d_model)
            )
    def forward(self, mask: torch.Tensor) -> torch.Tensor:
        mr = mask.float().mean(dim=-1, keepdim=True)
        feat = torch.cat([mask.float(), mr], dim=-1)
        return self.net(feat)

class TwoStreamFusion(nn.Module):
    def __init__(self, d_model: int, use_dual_dynamics: bool = False):
        super().__init__()
        if use_dual_dynamics:

            gate_input_dim = d_model
            self.gate = nn.Sequential(nn.Linear(gate_input_dim, d_model // 2), nn.Sigmoid())
            self.ln = nn.LayerNorm(d_model // 2)
        else:
            gate_input_dim = d_model * 2
            self.gate = nn.Sequential(nn.Linear(gate_input_dim, d_model), nn.Sigmoid())
            self.ln = nn.LayerNorm(d_model)
    def forward(self, z_val: torch.Tensor, z_miss: torch.Tensor, z_time: torch.Tensor) -> torch.Tensor:
        g = self.gate(torch.cat([z_val, z_miss], dim=-1))
        z = g * z_val + (1 - g) * z_miss + z_time
        return self.ln(z)

class FocalLoss(nn.Module):
    """Focal Loss for addressing class imbalance"""
    def __init__(self, alpha=1, gamma=2, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        """
        Args:
            inputs: [N, C] 
            targets: [N] 
        """
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)  # p_t
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

class TwoStreamObservationEncoder(nn.Module):
    def __init__(self, d_inp: int, d_model: int, use_dual_dynamics: bool = False):
        super().__init__()
        self.use_dual_dynamics = use_dual_dynamics

        if use_dual_dynamics:

            self.value_encoder = ValueEncoder(d_inp, d_model // 2)
            self.miss_encoder = MissingnessEncoder(d_inp, d_model // 2, use_dual_dynamics=True)
            self.ctpe = ContinuousTimePositionalEncoding(d_model=d_model // 2, n_freq=32, learnable=True)
            self.fusion = TwoStreamFusion(d_model, use_dual_dynamics=True)
        else:
            self.value_encoder = ValueEncoder(d_inp, d_model)
            self.miss_encoder = MissingnessEncoder(d_inp, d_model, use_dual_dynamics=False)
            self.ctpe = ContinuousTimePositionalEncoding(d_model=d_model, n_freq=32, learnable=True)
            self.fusion = TwoStreamFusion(d_model, use_dual_dynamics=False)

    def forward(self, x, mask, timestamps, return_separate_streams=False):
        z_val = self.value_encoder(x * mask)  
        z_miss = self.miss_encoder(mask)      
        z_time = self.ctpe(timestamps) if timestamps is not None else torch.zeros_like(z_val)

        if return_separate_streams:
            observation_info = {
                'mask_ratio': mask.float().mean(dim=-1),
                'feature_mask': mask,
                'z_val': z_val,
                'z_miss': z_miss,
                'z_time': z_time
            }
            return z_val, observation_info
        else:
            x_encoded = self.fusion(z_val, z_miss, z_time)
            observation_info = {
                'mask_ratio': mask.float().mean(dim=-1),
                'feature_mask': mask,
                'missing_embed': z_miss
            }
            return x_encoded, observation_info

class ODERNNVectorField(nn.Module):
    def __init__(self, hidden_dim: int, input_dim: int, vf_hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, vf_hidden),
            nn.Tanh(), 
            nn.Linear(vf_hidden, vf_hidden),
            nn.Tanh(),  
            nn.Linear(vf_hidden, hidden_dim)
        )
        self.input_proj = nn.Linear(input_dim, hidden_dim) if input_dim != hidden_dim else nn.Identity()

        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.1)  
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, h: torch.Tensor, x: Optional[torch.Tensor] = None) -> torch.Tensor:

        h = torch.clamp(h, min=-10.0, max=10.0)
        
        dh = self.net(h)
        
        if x is not None:
            x = torch.clamp(x, min=-10.0, max=10.0)
            dx = self.input_proj(x)
            dh = dh + dx

        dh = torch.clamp(dh, min=-1.0, max=1.0)
        
        return dh


class ODERNNEncoder(nn.Module):
    def __init__(
        self,
        d_model: int,
        input_dim: int,
        vf_hidden: int = 64,
        dropout: float = 0.1,
        solver_method: str = 'euler',
        use_torchdiffeq: bool = True
    ):
        super().__init__()
        self.d_model = d_model
        self.input_dim = input_dim

        self.input_proj = nn.Linear(input_dim, d_model)
        self.dropout = nn.Dropout(dropout)
        self.ln = nn.LayerNorm(d_model)

        self.vf = ODERNNVectorField(d_model, d_model, vf_hidden)

        if self.use_torchdiffeq:
            logger.info("Using torchdiffeq for ODE solving")
        else:
            logger.info("Using custom ODE solver")

    def forward(
        self,
        x: torch.Tensor,
        timestamps: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
        return_sequence: bool = True
    ) -> torch.Tensor:

        B, T, D_in = x.shape
        device = x.device

        if timestamps is None:
            t = torch.linspace(0, 1, T, device=device)
        else:
         
            if timestamps.dim() == 2:
                t = timestamps[0]  # [T]
            else:
                t = timestamps

        x_proj = self.input_proj(x)  # [B, T, D]
        x_proj = self.dropout(x_proj)
        x_proj = self.ln(x_proj)

        h0 = torch.zeros(B, self.d_model, device=device)

        if self.use_torchdiffeq:
            def vf_func(t_val, h):
                t_idx = torch.argmin(torch.abs(t - t_val))
                x_t = x_proj[:, t_idx, :]  # [B, D]
                return self.vf(h, x_t)

            h_seq = torchdiffeq.odeint(vf_func, h0, t, method='rk4')  # [T, B, D]
            h_seq = h_seq.permute(1, 0, 2)  # [B, T, D]
        else:
            h_seq = self.solver(h0, t)  # [B, T, D]

        if return_sequence:
            return h_seq
        else:
            return h_seq[:, -1, :]


class LatentODEVectorField(nn.Module):
    def __init__(self, hidden_dim: int, vf_hidden: int = 128, num_layers: int = 2):
        super().__init__()
        layers = []
        layers.append(nn.Linear(hidden_dim, vf_hidden))
        layers.append(nn.Tanh())  

        for _ in range(num_layers - 1):
            layers.append(nn.Linear(vf_hidden, vf_hidden))
            layers.append(nn.Tanh())  

        layers.append(nn.Linear(vf_hidden, hidden_dim))
        self.net = nn.Sequential(*layers)

        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.1)  
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, h: torch.Tensor, t: Optional[torch.Tensor] = None) -> torch.Tensor:

        h = torch.clamp(h, min=-10.0, max=10.0)
        dh = self.net(h)
        dh = torch.clamp(dh, min=-1.0, max=1.0)
        return dh


class LatentODEEncoder(nn.Module):
    def __init__(
        self,
        d_model: int,
        input_dim: int,
        vf_hidden: int = 128,
        num_layers: int = 2,
        dropout: float = 0.1,
        solver_method: str = 'rk4',
        use_torchdiffeq: bool = True
    ):
        super().__init__()
        self.d_model = d_model
        self.input_dim = input_dim

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, vf_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(vf_hidden, d_model)
        )

        self.vf = LatentODEVectorField(d_model, vf_hidden, num_layers)

        self.output_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.ln = nn.LayerNorm(d_model)

        if self.use_torchdiffeq:
            logger.info("Using torchdiffeq for Latent ODE")
        else:
            logger.info("Using custom ODE solver for Latent ODE")

    def forward(
        self,
        x: torch.Tensor,
        timestamps: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
        return_sequence: bool = True
    ) -> torch.Tensor:
        B, T, D_in = x.shape
        device = x.device

        if timestamps is None:
            t = torch.linspace(0, 1, T, device=device)
        else:
            if timestamps.dim() == 2:
                t = timestamps[0]  # [T]
            else:
                t = timestamps

        x_encoded = self.encoder(x.view(-1, D_in)).view(B, T, -1)  # [B, T, D]
        h0 = x_encoded.mean(dim=1)  # [B, D]

        if self.use_torchdiffeq:
            h_seq = torchdiffeq.odeint(self.vf, h0, t, method='rk4')  # [T, B, D]
            h_seq = h_seq.permute(1, 0, 2)  # [B, T, D]
        else:
            h_seq = self.solver(h0, t)  # [B, T, D]
        h_seq = self.output_proj(h_seq)
        h_seq = self.dropout(h_seq)
        h_seq = self.ln(h_seq)

        if return_sequence:
            return h_seq
        else:
            return h_seq[:, -1, :]


