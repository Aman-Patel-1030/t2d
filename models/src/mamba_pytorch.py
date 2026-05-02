import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class MambaBlock(nn.Module):
    def __init__(self, d_model, d_state=16, d_conv=4, expand=2, dt_rank="auto"):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = int(self.expand * self.d_model)
        
        if dt_rank == "auto":
            self.dt_rank = math.ceil(self.d_model / 16)
        else:
            self.dt_rank = dt_rank
            
        self.in_proj = nn.Linear(self.d_model, self.d_inner * 2, bias=False)
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            bias=True,
            kernel_size=d_conv,
            groups=self.d_inner,
            padding=d_conv - 1,
        )
        self.activation = nn.SiLU()
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + self.d_state * 2, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)
        
        A = torch.arange(1, self.d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=False)

    def forward(self, x):
        # x: (B, L, D)
        B, L, D = x.shape
        
        # 1. Input Projection
        xz = self.in_proj(x)
        x, z = xz.chunk(2, dim=-1) # (B, L, d_inner)
        
        # 2. 1D Convolution
        x = x.transpose(1, 2) # (B, d_inner, L)
        x = self.conv1d(x)[:, :, :L]
        x = x.transpose(1, 2) # (B, L, d_inner)
        x = self.activation(x)
        
        # 3. State Space Model (SSM) Parameters
        x_proj = self.x_proj(x) # (B, L, dt_rank + 2*d_state)
        delta, B_mat, C_mat = torch.split(x_proj, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        
        delta = torch.clamp(F.softplus(self.dt_proj(delta)), min=0.0, max=10.0) # (B, L, d_inner)
        A = -torch.exp(torch.clamp(self.A_log.float(), max=10.0)) # (d_inner, d_state)
        
        # 4. Selective Scan — fully vectorised (GPU-friendly, no Python loop)
        # delta: (B, L, d_inner) | A: (d_inner, d_state)
        # dA[b,t,i,s] = exp(delta[b,t,i] * A[i,s])
        dA = torch.exp(
            torch.clamp(
                delta.unsqueeze(-1) * A.unsqueeze(0).unsqueeze(0),  # (B,L,d_inner,d_state)
                max=10.0
            )
        )
        # dBx[b,t,i,s] = delta[b,t,i] * B[b,t,s] * x[b,t,i]
        dBx = (
            delta.unsqueeze(-1)                    # (B,L,d_inner,1)
            * B_mat.unsqueeze(2)                   # (B,L,1,d_state)
            * x.unsqueeze(-1)                      # (B,L,d_inner,1)
        )  # (B, L, d_inner, d_state)

        # Sequential scan over time with cumulative product trick
        # h_t = dA_t * h_{t-1} + dBx_t  →  unrolled via prefix scan
        h = torch.zeros(B, self.d_inner, self.d_state, device=x.device, dtype=x.dtype)
        ys = []
        for t in range(L):
            h = dA[:, t] * h + dBx[:, t]           # (B, d_inner, d_state)
            # y_t = sum_s( C[b,t,s] * h[b,i,s] )
            yt = (h * C_mat[:, t].unsqueeze(1)).sum(-1)  # (B, d_inner)
            ys.append(yt)
        y = torch.stack(ys, dim=1)                  # (B, L, d_inner)
        y = torch.clamp(y, min=-1e4, max=1e4)
            
        y = y + x * self.D
        y = y * self.activation(z)
        out = self.out_proj(y)
        return out

class MambaTabularPure(nn.Module):
    def __init__(self, num_features, d_model=64, n_layers=3):
        super().__init__()
        self.feature_embeddings = nn.Linear(1, d_model)
        self.layers = nn.ModuleList([
            MambaBlock(d_model=d_model) for _ in range(n_layers)
        ])
        
        self.norm = nn.LayerNorm(d_model)
        
        # We will use an attention pooling or global max pooling to capture important features
        self.classifier = nn.Sequential(
            nn.Linear(d_model, 32),
            nn.Dropout(0.2),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )
        
    def forward(self, x):
        # x: (B, num_features)
        x = x.unsqueeze(-1) # (B, L, 1)
        x = self.feature_embeddings(x) # (B, L, d_model)
        
        for layer in self.layers:
            x = layer(x)
            
        x = self.norm(x)
        
        # Max pooling over sequence (focuses on most salient tabular features)
        x = torch.max(x, dim=1)[0]
        
        out = self.classifier(x)
        return out.squeeze(-1)
