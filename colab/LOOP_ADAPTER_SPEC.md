# Glacier Looped-Layer Adapter + LoopCD Companion Specification (`v1`)

This specification defines the exact mathematical formulation, companion GGUF v3 binary format, and causal KV-cache contract shared between the Colab trainer (`Gemma4_26B_Looped_Adapter_Lab.ipynb`) and the future `Glacier.Inference` runtime loader (`Gemma4VulkanModel` / `--loop-adapter`).

---

## 1. Target Model & Default Loop Slice

- **Base Model:** `google/gemma-4-26B-A4B-it` (`gemma4` architecture)
  - `block_count`: `30` layers (`0..29`)
  - `embedding_length (E)`: `2816`
  - `rms_eps`: `1e-6` (`9.999999974752427e-07`)
  - Attention layout: `5` repeating 6-layer blocks of `[5 × SWA (window=1024, head_dim=256, kv_heads=8) + 1 × Global (head_dim=512, kv_heads=2)]`
  - FFN layout: Dense GeGLU (`2112`) + Sparse MoE (`128` experts, `top-8`, `704` per expert)
- **Pilot A Loop Slice (Default):** `L_start = 18`, `L_end = 23` (`6` layers — 1 complete `[5 SWA + 1 Global]` block, `+20%` per-token layer compute, `< 96 MB` Pass-2 KV cache at `8192` context).
- **Pilot B Option:** `L_start = 12`, `L_end = 23` (`12` layers — 2 complete blocks, `+40%` compute).

---

## 2. Architecture & Exact Forward Equations

Let $E = 2816$ and bottleneck $r = 1024$. Define Gemma-4 weighted RMSNorm:

$$\operatorname{RMSNorm}(x, w) = \frac{x}{\sqrt{\frac{1}{E}\sum_{i=1}^{E} x_i^2 + \varepsilon}} \odot w, \qquad \varepsilon = 10^{-6}$$

During token step $t$ (or sequence prefill), let:
- $h_{\text{pre}}$ be the hidden state entering layer $L_{\text{start}}$ (`h_in` of Pass 1).
- Run layers $L_{\text{start}} \dots L_{\text{end}}$ once using **Pass-1 KV cache** to produce $h_{\text{pass1}}$.

### 2.1 Loop Entry Adapter (`loop.entry.*`)

Transforms $h_{\text{pass1}}$ and $h_{\text{pre}}$ into the Pass-2 entry state $h_{\text{in,pass2}}$:

$$u = \operatorname{RMSNorm}(h_{\text{pass1}}, \text{loop.entry.norm})$$

$$\text{gate} = \sigma\big(\text{loop.entry.gate\_proj}(u) + \text{loop.entry.gate\_bias}\big)$$

$$\Delta = \text{loop.entry.down}\Big(\operatorname{SiLU}\big(\text{loop.entry.gate\_up\_gate}(u)\big) \odot \text{loop.entry.gate\_up\_up}(u)\Big)$$

$$h_{\text{in,pass2}} = h_{\text{pre}} + \text{gate} \odot \Delta$$

- Initialization: `loop.entry.norm = 1`, `loop.entry.gate_bias = -2.0` ($\sigma(-2) \approx 0.119$), `loop.entry.down = 0`, small truncated-normal init on projections.

### 2.2 Per-Layer Pass-2 FiLM Modulation (`loop.layer.{l}.*`)

Before running each layer $l \in [L_{\text{start}}, L_{\text{end}}]$ on **Pass 2 only**, modulate its hidden state input $x^{(l)}$:

$$\tilde{x}^{(l)} = x^{(l)} \odot \big(1 + \text{loop.layer.}\{l\}.\text{scale}\big) + \text{loop.layer.}\{l\}.\text{shift}$$

- Initialization: `scale = 0`, `shift = 0` (exact identity at step 0).

### 2.3 Loop Exit Gate & Refinement (`loop.exit.*`)

After layers $L_{\text{start}} \dots L_{\text{end}}$ finish on Pass 2 using the dedicated **Pass-2 KV cache**, producing $h_{\text{out,pass2}}$:

$$u_1 = \operatorname{RMSNorm}(h_{\text{pass1}}, \text{loop.exit.norm1}), \qquad u_2 = \operatorname{RMSNorm}(h_{\text{out,pass2}}, \text{loop.exit.norm2})$$

$$g = \tanh(\text{loop.exit.alpha}) \odot \sigma\big(\text{loop.exit.gate\_w1}(u_1) + \text{loop.exit.gate\_w2}(u_2) + \text{loop.exit.gate\_bias}\big)$$

$$\text{corr} = \text{loop.exit.down}\Big(\operatorname{SiLU}\big(\text{loop.exit.mlp\_gate}(u_2)\big) \odot \text{loop.exit.mlp\_up}(u_2)\Big)$$

$$h_{\text{final}} = h_{\text{pass1}} + g \odot \big((h_{\text{out,pass2}} - h_{\text{pass1}}) + \text{corr}\big)$$

- Initialization: `loop.exit.alpha = 0` (`[E]`, $\tanh(0) = 0$), `loop.exit.down = 0`, `loop.exit.norm1 = 1`, `loop.exit.norm2 = 1`, `loop.exit.gate_bias = 0`.
- **Exact Step-0 Identity Property:** Because `loop.exit.alpha = 0` gives $g = 0$, $h_{\text{final}} \equiv h_{\text{pass1}}$ bit-for-bit at initialization (`max_abs_diff(logits_pass1, logits_pass2) == 0`).
- Tail layers $L_{\text{end}}+1 \dots 29$, final RMSNorm, and `lm_head` run on $h_{\text{final}}$ to yield $z_2$.

---

## 3. Causal Isomorphism & LoopCD Decoding

### 3.1 Dedicated Pass-2 KV Cache Contract
For exact parity between HuggingFace full-sequence training and autoregressive GGUF token-by-token generation:
- Layers $0 \dots L_{\text{start}}-1$ and $L_{\text{end}}+1 \dots 29$ read/write standard Pass-1 KV caches.
- Layers $L_{\text{start}} \dots L_{\text{end}}$ read/write **Pass-1 KV cache on Pass 1** (strictly causal self-attention over `h_pre..`) and a **separate Pass-2 KV cache bank on Pass 2** (strictly causal self-attention over Pass-2 hidden states). Pass 2 never contaminates Pass-1's KV state.

### 3.2 Optional LoopCD Inference (`--loop-cd-alpha`)
When LoopCD is enabled with plausibility threshold $\beta \in (0, 1]$ (default `0.1`) and strength $\alpha \ge 0$ (e.g., `0.35`):
1. Run tail layers $L_{\text{end}}+1 \dots 29$, final norm, and `lm_head` on $h_{\text{pass1}}$ (with its own Pass-1 tail KV cache) to produce exact stock Pass-1 logits $z_1$, alongside looped Pass-2 logits $z_2$.
2. Compute Pass-2 log-probabilities $\ell_2 = \operatorname{log\_softmax}(z_2)$ and mask tokens outside the plausible head:
   $$\mathcal{V}_{\text{valid}} = \Big\{v : \ell_{2,v} \ge \max_k(\ell_{2,k}) + \ln(\beta)\Big\}$$
3. Combine logits on $\mathcal{V}_{\text{valid}}$ (setting filtered tokens to $-\infty$):
   $$z_{\text{CD},v} = z_{2,v} + \alpha (z_{2,v} - z_{1,v}) \quad \text{for } v \in \mathcal{V}_{\text{valid}}$$

---

## 4. GGUF v3 Companion Binary Format (`glacier-loop-adapter`)

### 4.1 Required Metadata Keys
| Key | GGUF Type | Value (Pilot A Default) |
| :--- | :--- | :--- |
| `general.architecture` | `STRING (8)` | `"glacier-loop-adapter"` |
| `loop.base_architecture` | `STRING (8)` | `"gemma4"` |
| `loop.base_model` | `STRING (8)` | `"google/gemma-4-26B-A4B-it"` |
| `loop.start_layer` | `UINT32 (4)` | `18` |
| `loop.end_layer` | `UINT32 (4)` | `23` |
| `loop.hidden_size` | `UINT32 (4)` | `2816` |
| `loop.bottleneck_size` | `UINT32 (4)` | `1024` |
| `loop.rms_eps` | `FLOAT32 (6)` | `1e-6` |
| `loop.default_cd_alpha` | `FLOAT32 (6)` | `0.35` |
| `loop.default_cd_beta` | `FLOAT32 (6)` | `0.1` |

### 4.2 Tensor Directory (`27` tensors for `L=18..23`, `41,141,760` params, `78.57 MiB` / `82.4 MB`)

*Note on GGUF layout:* `PyTorch Shape` is C-contiguous `[rows, cols]` (`[out_features, in_features]` for linear weights $y = W x$); `GGUF ne[]` header dimensions are written in ggml column-major order `[in_features, out_features]` (`ne[0] = cols`, `ne[1] = rows`) with 32-byte data alignment.

| Tensor Name | PyTorch Shape `(rows, cols)` | GGUF `ne` | GGML Dtype | Params (`E=2816, r=1024`) |
| :--- | :--- | :--- | :--- | ---: |
| `loop.entry.norm` | `[E]` | `[2816]` | `F32 (0)` | `2,816` |
| `loop.entry.gate_proj` | `[E, E]` | `[2816, 2816]` | `F16 (1)` | `7,929,856` |
| `loop.entry.gate_bias` | `[E]` | `[2816]` | `F32 (0)` | `2,816` |
| `loop.entry.gate_up_gate` | `[r, E]` | `[2816, 1024]` | `F16 (1)` | `2,883,584` |
| `loop.entry.gate_up_up` | `[r, E]` | `[2816, 1024]` | `F16 (1)` | `2,883,584` |
| `loop.entry.down` | `[E, r]` | `[1024, 2816]` | `F16 (1)` | `2,883,584` |
| `loop.layer.{l}.scale` (`l=18..23`) | `[E]` | `[2816]` | `F32 (0)` | `16,896` (`6 × 2,816`) |
| `loop.layer.{l}.shift` (`l=18..23`) | `[E]` | `[2816]` | `F32 (0)` | `16,896` (`6 × 2,816`) |
| `loop.exit.norm1` | `[E]` | `[2816]` | `F32 (0)` | `2,816` |
| `loop.exit.norm2` | `[E]` | `[2816]` | `F32 (0)` | `2,816` |
| `loop.exit.alpha` | `[E]` | `[2816]` | `F32 (0)` | `2,816` |
| `loop.exit.gate_w1` | `[E, E]` | `[2816, 2816]` | `F16 (1)` | `7,929,856` |
| `loop.exit.gate_w2` | `[E, E]` | `[2816, 2816]` | `F16 (1)` | `7,929,856` |
| `loop.exit.gate_bias` | `[E]` | `[2816]` | `F32 (0)` | `2,816` |
| `loop.exit.mlp_gate` | `[r, E]` | `[2816, 1024]` | `F16 (1)` | `2,883,584` |
| `loop.exit.mlp_up` | `[r, E]` | `[2816, 1024]` | `F16 (1)` | `2,883,584` |
| `loop.exit.down` | `[E, r]` | `[1024, 2816]` | `F16 (1)` | `2,883,584` |
