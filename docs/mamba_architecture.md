# Mamba State Space Model -- Architecture Deep Dive

## What is Mamba?

Mamba is a **Selective State Space Model (SSM)** introduced by Gu & Dao (2023) as a linear-time alternative to Transformers. Unlike Transformers which have O(n^2) attention complexity, Mamba processes sequences in O(n) time by maintaining a compressed hidden state that is selectively updated.

**Key innovation:** The **selective scan mechanism** -- SSM parameters (B, C, delta) are input-dependent, allowing the model to dynamically decide what information to keep or forget at each timestep.

---

## Architecture in This Project

We adapt Mamba for **cross-sectional tabular data** -- each of the 57 clinical features is treated as one "token" in a sequence.

### Overall Pipeline

```
Raw Features (B, 57)
    |
    v
[Feature Embedding]  -- Linear(1, 64) per feature
    |                    Each scalar feature -> 64-dim vector
    v
(B, 57, 64)          -- 57 "tokens", each 64-dim
    |
    v
[MambaBlock x 3]     -- 3 stacked Mamba blocks
    |
    v
(B, 57, 64)
    |
    v
[LayerNorm]
    |
    v
[Max Pooling]        -- Select most salient feature representation
    |
    v
(B, 64)
    |
    v
[Classifier]         -- Linear(64,32) -> Dropout(0.3) -> ReLU -> Linear(32,1)
    |
    v
logit (B,)           -- BCEWithLogitsLoss applies sigmoid
```

---

## MambaBlock Internals

Each MambaBlock consists of 5 stages:

### Stage 1: Input Projection

```
x: (B, L, D)  where L=57, D=64

xz = Linear(D, 2*D_inner)(x)    # D_inner = expand * D = 128
x, z = chunk(xz, dim=-1)         # x: (B, L, 128), z: (B, L, 128)
```

The input is split into two streams: `x` goes through the SSM, `z` is used for gating.

### Stage 2: Depthwise 1D Convolution

```
x = x.transpose(1, 2)                # (B, 128, L)
x = Conv1d(128, 128, kernel=4,       # Depthwise (groups=128)
           padding=3)(x)[:, :, :L]   # Causal masking
x = x.transpose(1, 2)                # (B, L, 128)
x = SiLU(x)                          # Swish activation
```

Local context mixing across adjacent features. Kernel size 4 means each position sees itself + 3 neighbors.

### Stage 3: SSM Parameter Computation

```
proj = Linear(128, dt_rank + 2*d_state)(x)   # dt_rank=4, d_state=16
delta, B_mat, C_mat = split(proj, [4, 16, 16])

delta = softplus(Linear(4, 128)(delta))       # (B, L, 128) -- step size
delta = clamp(delta, 0.0, 10.0)               # Numerical stability

A = -exp(A_log)                               # (128, 16) -- state transition
                                               # Initialized as -log(1..16)
```

**delta (step size):** Controls how much the state is updated. Large delta = strong update, small delta = rely on memory.

**B (input projection):** How input is projected into state space. Input-dependent (selective).

**C (output projection):** How state is projected to output. Input-dependent (selective).

**A (state transition):** How the previous state decays. Learned but input-INdependent. Negative exponential ensures stability.

### Stage 4: Selective Scan (Core SSM)

```python
h = zeros(B, 128, 16)    # Hidden state

for t in range(L):        # L = 57 features
    # Discretize continuous SSM
    A_t = exp(delta_t * A)              # (B, 128, 16) -- discretized A

    # State update (recurrence)
    h = A_t * h + delta_t * B_t * x_t   # h_t = A_bar * h_{t-1} + B_bar * x_t

    # Output
    y_t = sum(h * C_t, dim=-1)           # y_t = C_t * h_t
```

This is the **heart of Mamba** -- a linear recurrence that processes the sequence one step at a time:
- `A_t * h` -- decays the old state (controlled by learned A and input-dependent delta)
- `delta_t * B_t * x_t` -- adds new information from current input
- `C_t * h_t` -- reads out relevant information from the state

The `delta`, `B`, and `C` are all **input-dependent** (computed from x), which makes this a **selective** scan -- the model chooses what to remember and what to output based on the current input.

### Stage 5: Residual + Gating

```
y = y + x * D            # Skip connection (D is a learned per-channel scale)
y = y * SiLU(z)          # Gating with the other branch
out = Linear(128, 64)(y) # Project back to d_model
```

---

## Parameter Count

| Component | Parameters |
|-----------|-----------|
| Feature Embedding | 1 x 64 = 64 |
| Per MambaBlock: | |
| -- in_proj | 64 x 256 = 16,384 |
| -- conv1d | 128 x 4 + 128 = 640 |
| -- x_proj | 128 x 36 = 4,608 |
| -- dt_proj | 4 x 128 + 128 = 640 |
| -- A_log | 128 x 16 = 2,048 |
| -- D | 128 |
| -- out_proj | 128 x 64 = 8,192 |
| MambaBlock subtotal | ~32,640 |
| 3 MambaBlocks | ~97,920 |
| LayerNorm | 128 |
| Classifier | 64x32 + 32 + 32x1 + 1 = 2,113 |
| **Total** | **~100,225** |

---

## Why Mamba Underperforms on Tabular Data (AUC=0.770)

### 1. No Inherent Sequential Structure

Features like [Age, BMI, HbA1c, eGFR, ...] have no natural ordering. The model processes them as a sequence, but "Age followed by BMI" has no more meaning than "BMI followed by Age." The selective scan's ability to maintain and update hidden state across positions is wasted.

### 2. Short Sequence Length

With only 57 features, the "sequence" is very short. Mamba excels on long sequences (1K-100K tokens) where its O(n) complexity advantage matters. At L=57, even quadratic attention is fast.

### 3. Inductive Bias Mismatch

- **Mamba's bias:** Sequential dependencies, temporal patterns, positional relationships
- **Tabular data's structure:** Axis-aligned decision boundaries, feature interactions, heterogeneous feature types

Tree-based models (XGBoost, RF, LightGBM) have the right inductive bias for tabular data -- they naturally learn axis-aligned splits and feature interactions.

### 4. When Mamba WOULD Excel

- **Longitudinal EHR data:** Patient visits over time (lab values, diagnoses, medications as temporal sequences)
- **Continuous glucose monitoring:** Time-series glucose readings
- **Clinical note sequences:** Sequential processing of medical text

---

## Comparison with Attention-Based Approaches

| Property | Mamba SSM | Transformer | Tree Models |
|----------|-----------|-------------|-------------|
| Complexity | O(n) | O(n^2) | O(n * depth) |
| Sequential bias | Strong | Weak (positional) | None |
| Tabular performance | Poor (0.770) | Moderate | Excellent (0.942) |
| Long sequences | Excellent | Memory-limited | N/A |
| Feature interactions | Implicit via state | Explicit via attention | Explicit via splits |
| Interpretability | Low | Moderate (attention) | High (SHAP, feature importance) |

---

## Code Reference

**File:** `models/src/mamba_pytorch.py`

```python
class MambaBlock(nn.Module):
    """Single Mamba block with selective scan."""
    def __init__(self, d_model, d_state=16, d_conv=4, expand=2, dt_rank="auto")
    def forward(self, x)  # x: (B, L, D) -> (B, L, D)

class MambaTabularPure(nn.Module):
    """Full Mamba model for tabular classification."""
    def __init__(self, num_features, d_model=64, n_layers=3)
    def forward(self, x)  # x: (B, num_features) -> (B,) probabilities
```

**Note:** In the pipeline, `MambaTabularPure` is wrapped by `MambaTabularLogits` which removes the final `nn.Sigmoid()` layer so that `BCEWithLogitsLoss` can apply sigmoid internally with proper numerical stability for the `pos_weight` class imbalance handling.
