# Ray_WAN — Front-Conditioned Multi-View Driving Video Generation

> **Repo root**: `/scratch/project/prj-02-phai-lab/lulin/longtail/Ray_WAN`
> **Backbone**: [`Wan-AI/Wan2.2-I2V-A14B`](https://huggingface.co/Wan-AI/Wan2.2-I2V-A14B) (MoE Image-to-Video, dual-expert)
> **Status**: 工程交付稿。本文档是 coding agent 实施 V1 的唯一权威设计参考。
> **任务范畴**: front-conditioned multi-view NVS (novel view synthesis) over time —— **不是** driving world model，**不是** image-to-video。

---

## 0. TL;DR

给定**完整的 front 视角视频**（81 帧 RGB）和 6 个相机的 GT 内外参，生成其它 5 个目标视角的视频。这 5 个视角呈现的是**同一时刻、同一真实场景**从不同相机看的样子——不是预测未来、不是改变场景。

```
Input  (train + infer 一致):
  6 cam GT video clips  (B, 6, T=81, 3, 480, 832)   # train: 6 view; infer: 只 view 0 (front)
  K_all                 (B, 6, 3, 3)                 # rig GT，每个 UUID 常量
  E_all                 (B, 6, 4, 4) sensor→vehicle  # rig GT
  text_emb / text_mask  (B, 256, 4096) / (B, 256)    # umT5 离线缓存 (per UUID, VLM caption)

Output:
  5 target view videos (5, 3, 81, 480, 832)
```

**核心机制**:
1. **Frozen Wan2.2-I2V-A14B (MoE)** 作为视频先验，**两个 expert 各自独立训 LoRA**（先 low、再 high，共享新模块在 low 阶段后冻结）
2. **跨视角注意力** 4 块（dim=2048，gated init），**6 边 rig 相邻视角图**
3. **Plücker rays in vehicle frame**（不用 ego_pose，时间不变；front RGB 提供 temporal 信号）
4. **Single-σ masked flow matching**：5 个目标视角共享同一 σ，front σ=0、loss=0
5. **trainable ~205M**，远小于 BEV_WAN 的 683M

---

## 1. 任务范畴与设计原则

### 1.1 任务

**front-conditioned multi-view NVS for driving rig**：

- 输入是**完整 front 视角视频**（不是单帧）
- 输出是同时刻同场景的 5 个目标视角视频
- "同一时刻" + "front 视频已含完整 temporal evolution" 推导出几何上：
  - 每帧 t 是空间问题（given W_t in front, render W_t in target view）
  - temporal 一致性自动从 front 视频继承
  - 模型不需要"理解车在世界里走多远"
  - **不需要 ego_pose，不需要 odom，Plücker rays 用 vehicle frame**

### 1.2 文献同源工作

这个任务范式有走通的先例：
- **ReCamMaster** (你 repo 已有)：单 view → 多 view，相机参数 condition
- **MagicDrive-V2**：driving multi-view + BEV，相机 condition
- **Vista**：driving world model + multi-view 模式
- **StreetGen / Panacea**：driving 多视角生成

它们的核心机制都是 frozen 强 prior + LoRA + 跨视角 attention + 相机几何 condition。Ray_WAN 是这套范式针对 Wan2.2-I2V (MoE) 的具体化。

### 1.3 设计原则

1. **小、可解释、可关闭**。每个新模块通过 config flag 关闭。
2. **不发明新的潜空间**：不搞 BEV grid、不搞 World Encoder、不搞 NeRF。多视角共享世界状态完全靠 (a) Wan2.2-I2V 的 image cond + (b) 6 视角共享 batch 维 + (c) cross-view attention。
3. **训练分布 = 推理分布**：single-σ + masked flow matching 让 train/infer 严格对齐。
4. **MoE 必须显式分阶段处理**：先训 low LoRA + 共享模块，再训 high LoRA（共享冻结）。
5. **工程在前，架构在后**：不过 stage gate 不进下一阶段。

---

## 2. 跟 BEV_WAN 的对照（教训表）

| 教训 | BEV_WAN 证据 | Ray_WAN 回应 |
|---|---|---|
| 16 GPU NCCL hang on `Numel=1 ALLREDUCE` (step 8) | `prod_v1_t65_nooffload_16gpu` step 8 backward 死锁 | §6.5 工程合同：`find_unused=True` + `use_reentrant=True` + 禁 0-dim trainable param + NCCL env vars |
| Cross-view attention 占 92% 可训参数，scaling 差 | 16 GPU 110s/step vs 2 GPU 53s/step | §5.3 缩到 dim=2048, heads=16, 4 块（vs BEV_WAN 5120/40/6） |
| CVA 零初始化 + Plücker 零初始化 → 早期梯度 ≈ 0 | diag10 ablation CVA 影响仅 +3.6% | §5.3 / §5.4 用 **gated init**（小 std 高斯 + 可学 gate 初始化为 0） |
| Wan2.1 T2V backbone 不天然支持 image cond | BEV_WAN 用 latent 替换 hack | §3 直接用 **Wan2.2-I2V-A14B**，front 整段 t=0 走原生 image cond 路径 |
| MoE 双 expert 同时训 → 显存翻倍 + DDP 路径复杂 | （BEV_WAN 没用 MoE，但 Ray_WAN 升级到了 Wan2.2） | §4.2 **顺序训**：先 low LoRA + 共享模块，再 high LoRA（共享冻结） |
| `bev_wan` package 入口结构跟 broken DDP 配置纠缠 | BEV_WAN 修不掉根本性 bug | §10 **Ray_WAN 全新独立 repo**，工具代码从 BEV_WAN 拷贝（不 import） |
| Per-view σ 跟 single-σ 选择不清 | BEV_WAN 用 per-view（Diffusion Forcing 风格） | §6.1 V1 用 **single-σ**（NVS 任务，5 视角同时刻同步去噪） |

---

## 3. Backbone：Wan2.2-I2V-A14B

### 3.1 关键架构事实

来源：`Ray_WAN/Wan2.2/wan/configs/wan_i2v_A14B.py`

| 项 | 值 |
|---|---|
| 类型 | **MoE Image-to-Video**, 2 个 expert，每个 14B |
| `low_noise_checkpoint` | `low_noise_model/` —— σ ≤ `boundary` 时 active |
| `high_noise_checkpoint` | `high_noise_model/` —— σ > `boundary` 时 active |
| `boundary` | `0.900` (in σ-space) → `t ≈ 0.643` (in t-space, shift=5.0) |
| `dim / num_heads / num_layers / ffn_dim` | `5120 / 40 / 40 / 13824` |
| `vae_stride` | `(4, 8, 8)` |
| `patch_size` | `(1, 2, 2)` |
| `sample_shift / sample_steps` | `5.0 / 40` |
| `sample_guide_scale` (low, high) | `(3.5, 3.5)` |
| `t5_checkpoint` | `models_t5_umt5-xxl-enc-bf16.pth`（与 Wan2.1 共用） |
| `vae_checkpoint` | `Wan2.1_VAE.pth`（与 Wan2.1 共用） |

### 3.2 I2V image conditioning 在 Ray_WAN 的用法

Wan2.2-I2V 原生支持 "1 帧 anchor + 81 帧生成"，但 Ray_WAN 把 **front 整段 81 帧** 当 anchor：

- 训练时：front view 整段 σ=0、t=0、loss=0
- 推理时：front view 整段在每个 denoise 步都被强制写回干净 latent

Wan2.2-I2V 的 patch embedding 输入是 **36 channels**：

```
ch [0:16]   = noisy latent x
ch [16:20]  = mask (4 ch, indicates anchor frames)
ch [20:36]  = image_cond_latent (16 ch, VAE encode of conditioning video)
```

Ray_WAN 的 6-view NVS 扩展：

```
Front view (view 0):
  noisy_x[0]            = z_all[:, 0]                       # already clean (σ=0)
  mask[0]               = ones(4, T', lat_h, lat_w)         # entire clip is anchor
  image_cond_latent[0]  = z_all[:, 0]                       # reuse front GT latent

Target views (view 1..5):
  noisy_x[v]            = (1-σ)·z_all[:, v] + σ·noise       # standard masked FM
  mask[v]               = zeros(4, T', lat_h, lat_w)        # no anchor
  image_cond_latent[v]  = blank_latent                      # global cached constant
                          = VAE.encode(zeros(3, 81, H, W))
```

最终送入 `backbone.patch_embedding` 的输入：

```
input = concat([noisy_x, mask, image_cond_latent], dim=channel)
      # (B, 6, 36, T'=21, lat_h, lat_w)
      → reshape to (B*6, 36, T'=21, lat_h, lat_w)
```

backbone 不知道哪个视角是 cond / 哪个是 target。**6 个视角拼在 batch 维**送进 DiT，靠 per-view 的 timestep 和 cross-view attention 让它们对齐。

### 3.3 Checkpoint 路径

| 资产 | 环境变量 | 默认值 |
|---|---|---|
| Wan2.1 VAE | `RAY_WAN_VAE_PATH` | `BEV_WAN/checkpoints/Wan2.1-T2V-14B/Wan2.1_VAE.pth` |
| umT5-xxl | `RAY_WAN_UMT5_PATH` | `BEV_WAN/checkpoints/Wan2.1-T2V-14B/models_t5_umt5-xxl-enc-bf16.pth` |
| umT5 tokenizer | `RAY_WAN_UMT5_TOKENIZER` | `BEV_WAN/checkpoints/Wan2.1-T2V-14B/google/umt5-xxl/` |
| Wan2.2-I2V low_noise_model | `RAY_WAN_WAN22_LOW_DIR` | `Ray_WAN/checkpoints/Wan2.2-I2V-A14B/low_noise_model/`（待下载） |
| Wan2.2-I2V high_noise_model | `RAY_WAN_WAN22_HIGH_DIR` | `Ray_WAN/checkpoints/Wan2.2-I2V-A14B/high_noise_model/`（待下载） |

下载命令：

```bash
huggingface-cli download Wan-AI/Wan2.2-I2V-A14B \
    --include "low_noise_model/*" "high_noise_model/*" \
    --local-dir Ray_WAN/checkpoints/Wan2.2-I2V-A14B/
```

VAE/T5 不重复下载，复用 BEV_WAN 已有路径。

---

## 4. MoE 训练策略：顺序训两个 LoRA

### 4.1 总览

```
Stage A.0  T=33 warmup            5k step    train: low LoRA + 共享模块
Stage A.1  T=81 production        20k step   train: low LoRA + 共享模块
                                             ───────────────────────────────
                                             共享模块训完，下一阶段冻结
Stage B    T=81                   5k step    train: high LoRA only (low LoRA + 共享 frozen)
                                             ───────────────────────────────
推理时:    low + high LoRA + 共享模块全部 in-mem，按 σ 路由
```

### 4.2 Stage A：训 low expert 的 LoRA + 共享新模块

**显存里的内容**：
- low_noise_model (frozen, bf16, ~28 GB)
- LoRA on low_noise_model (params + optim state, ~0.3 GB)
- 共享新模块 (Plücker MLP + Cam ID + Cross-view × 4，~0.4 GB)
- VAE + activations + optimizer state ≈ ~10 GB
- **total: ~40 GB（H200 96 GB margin 充足）**

**训练时只采** `t ~ U(0, 0.643)`，对应 `σ ∈ (0, 0.900)`。

backbone forward 永远只走 low_noise_model（high 根本不加载到显存）。

DDP forward path 在所有 rank 完全一致 → 不会出 BEV_WAN 那种 `Numel=1 ALLREDUCE` 死锁。

### 4.3 Stage B：训 high expert 的 LoRA（共享冻结）

**显存里的内容**：
- high_noise_model (frozen, bf16, ~28 GB)
- LoRA on high_noise_model (params + optim state, ~0.3 GB)
- 共享新模块（**load Stage A 的，frozen**，~0.4 GB）
- VAE + activations ≈ ~10 GB
- **total: ~40 GB**

**训练时只采** `t ~ U(0.643, 1.0)`，对应 `σ ∈ (0.900, 1.0)`。

Stage A 训完的共享新模块在这一阶段是 frozen 的——理由：

- 共享模块（Plücker MLP / Cam ID / Cross-view attention）的功能是**几何对齐**，应当跟 σ 无关
- 让 Stage A 决定共享模块的"标准答案"，Stage B 仅让 high LoRA 适应已固定的几何嵌入
- 防止两个 σ 段拉扯共享模块朝不同语义方向

### 4.4 推理时的双 expert + 双 LoRA

```python
# 一次性加载（推理初始化）
low_expert  = load_wan22(low_path);   inject_lora(low_expert,  low_lora_ckpt)
high_expert = load_wan22(high_path);  inject_lora(high_expert, high_lora_ckpt)
shared = load_shared(shared_modules_ckpt)   # 跟 low LoRA 同一组

# 推理 loop
for sigma in scheduler.sigmas_descending(40):
    expert = high_expert if sigma > 0.900 else low_expert
    v_pred = ray_wan_dit(expert, ..., shared)
    z = scheduler.step(z, v_pred, sigma)
```

推理时双 expert 同时 in-mem ≈ 58 GB params + ~5 GB activation = ~63 GB。H200 96 GB 安全。

### 4.5 LoRA 注入

- target substrings: `("self_attn.q", "self_attn.k", "self_attn.v", "self_attn.o")`
- rank=32, alpha=16
- 每个 expert 注入 40 blocks × 4 linears = 160 LoRALinear
- per LoRA: 40 × 4 × (32·5120 + 5120·32) = **52.4M**
- **不** LoRA cross-attn-with-text，**不** LoRA FFN

### 4.6 Optimizer

| 参数池 | optimizer | lr | wd |
|---|---|---|---|
| 共享新模块（Stage A 训，Stage B 冻结） | `bnb.optim.AdamW8bit` | 1e-4 | 0.1 |
| LoRA params（每 stage 各自） | `torch.optim.AdamW` (fp32) | 2e-5 | 0.0 |
| betas | (0.9, 0.95) | | |
| grad_clip | 1.0 | | |
| LR schedule | warmup 2000 → cosine to 0.1× | | |

`HybridOptimizer` 包装两个 optimizer。

---

## 5. 模型结构

### 5.1 整体数据流

```
6 cam RGB clip (B, 6, 81, 3, 480, 832)
  │
  └─ Wan2.1 VAE encode (frozen, no_grad, per-view loop)
     → z_all (B, 6, 16, T'=21, h_lat=60, w_lat=104)

5 target views: σ ~ logit_shift(t), single-σ across 5 view
front view: σ=0 (整段 81 帧 t=0，masked flow matching)
  │
  └─ z_in     (B, 6, 16, 21, 60, 104)
  └─ v_target (B, 6, 16, 21, 60, 104)  (front 置零，loss 不算)

Plücker rays in vehicle frame (no_grad geometry, time-invariant):
  cam_to_vehicle[v]   = E[v]                        # (B, 6, 4, 4)
  plucker_per_view[v] = (dir_world, origin × dir)   # (B, 6, 6, h_tok=30, w_tok=52)
  plucker             = broadcast over T'           # (B, 6, 21, 6, 30, 52)

──────────────  RayWanDiT.forward(expert, z_in, sigma, ..., plucker, view_ids)  ──────────────
  mask/image cond:
    front  mask=ones,  image_cond_latent=z_all[:,0]
    target mask=zeros, image_cond_latent=blank_latent
    input_to_patch_embedding = concat([z_in, mask, image_cond_latent], dim=channel)

  patchify     : Conv3d (36 → 5120, kernel=stride=(1,2,2))
  + PluckerMLP(6 → 256 → 5120)            # 加在 patch embedding 上
  + CamIDEmbed(6 × 5120)                  # 加在 patch embedding 上
  → hidden (B*6, S=21*30*52=32760, 5120)

  for blk_idx in 0..39:
    hidden = expert.blocks[blk_idx](hidden, e0, freqs, context, ...)   # frozen base + LoRA
    if blk_idx in {7, 15, 23, 31}:
      delta = RayCrossViewAttention[k](hidden, plucker)
      hidden = hidden + tanh(gate) * delta                              # gated cross-view

  velocity_pred = expert.head(hidden, e); unpatchify
  → velocity_pred (B, 6, 16, 21, 60, 104)
─────────────────────────────────────────────────────────────────────────────────────────

masked flow matching loss:
  view_mask = [False, True, True, True, True, True]      # 仅 5 target view
  loss = ((v_pred[:, view_mask] - v_target[:, view_mask]) ** 2).mean()
```

### 5.2 关键张量形状

T_rgb=81, latent T'=21, latent H/W=60×104, patch (1,2,2) → token grid 21×30×52, total tokens per view S=32760。

| 张量 | shape |
|---|---|
| `rgb` | (B, 6, 81, 3, 480, 832) |
| `z_all` (VAE latent) | (B, 6, 16, 21, 60, 104) |
| `K`, `E` | (B, 6, 3, 3), (B, 6, 4, 4) |
| `text_emb`, `text_mask` | (B, 256, 4096), (B, 256) |
| `plucker` | (B, 6, 21, 6, 30, 52) |
| `mask` | (B, 6, 4, 21, 60, 104) |
| `image_cond_latent` | (B, 6, 16, 21, 60, 104) |
| `input_to_patch_embedding` | (B, 6, 36, 21, 60, 104) |
| `hidden` (after patchify) | (B*6, 32760, 5120) |
| `v_pred` | (B, 6, 16, 21, 60, 104) |

### 5.3 RayCrossViewAttention（gated, dim=2048）

```python
GRAPH_EDGES = (
    (0, 1),   # front <-> front_left
    (0, 2),   # front <-> front_right
    (1, 3),   # front_left <-> rear_left
    (3, 5),   # rear_left <-> rear_tele
    (5, 4),   # rear_tele <-> rear_right
    (4, 2),   # rear_right <-> front_right
)

class RayCrossViewAttention(nn.Module):
    def __init__(self, dim_in=5120, dim_attn=2048, heads=16, view_edges=GRAPH_EDGES):
        super().__init__()
        self.proj_in = nn.Linear(dim_in, dim_attn)
        self.norm    = nn.LayerNorm(dim_attn)
        self.to_q    = nn.Linear(dim_attn, dim_attn, bias=False)
        self.to_k    = nn.Linear(dim_attn, dim_attn, bias=False)
        self.to_v    = nn.Linear(dim_attn, dim_attn, bias=False)
        self.to_out  = nn.Linear(dim_attn, dim_attn)
        self.proj_out= nn.Linear(dim_attn, dim_in)
        # 全部小 std 高斯初始化（**不**零初始化）
        for m in [self.proj_in, self.to_q, self.to_k, self.to_v, self.to_out, self.proj_out]:
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None: nn.init.zeros_(m.bias)
        # 唯一零初始化的：Plücker ray-distance attention bias 的 alpha
        self.alpha = nn.Parameter(torch.ones(1))   # 1-D, NOT 0-dim (避免 BEV_WAN NCCL hang)
        # gated cross-view: forward 第 0 步严格等价 baseline backbone
        self.gate  = nn.Parameter(torch.zeros(1))  # 1-D, init 0
        self.view_edges = view_edges

    def forward(self, hidden, plucker, num_views=6, ...):
        # hidden: (B*V, S, 5120) → down to 2048
        # 按 view_edges 做有向消息传递（双向各一次，共 12 次 SDPA）
        # attn bias = -alpha * pairwise_ray_distance_between(plucker_q, plucker_k)
        # 累积所有边的输出，最后归一化（degree normalize）
        # 输出回 5120 维
        out = ...
        return out  # 残差由外层 + tanh(gate) * out 加
```

**关键点**：
- 所有 inner layers 用 std=0.02 高斯初始化（**不**零初始化）→ 早期梯度信号有效
- `gate` 初始化为 0，`tanh(gate)` 让 forward 第 0 步严格等价 baseline backbone
- backward 时 gate 收到梯度 → 渐进激活
- `alpha` 是 ray-distance bias 的强度参数，**1-D（shape `(1,)`）**，绝不能是 0-dim scalar（BEV_WAN 在这上面 NCCL 死锁过）

### 5.4 PluckerMLP / CamIDEmbed

```python
class PluckerMLP(nn.Module):
    def __init__(self, in_dim=6, hidden=256, out_dim=5120):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.fc2 = nn.Linear(hidden, out_dim)
        self.act = nn.SiLU()
        # **小 std 高斯初始化**（不零初始化），早期 Plücker 信号有效
        nn.init.normal_(self.fc1.weight, std=0.02); nn.init.zeros_(self.fc1.bias)
        nn.init.normal_(self.fc2.weight, std=0.02); nn.init.zeros_(self.fc2.bias)
    def forward(self, plucker):
        return self.fc2(self.act(self.fc1(plucker)))

class CamIDEmbed(nn.Module):
    def __init__(self, num_views=6, dim=5120):
        super().__init__()
        self.embedding = nn.Embedding(num_views, dim)
        nn.init.normal_(self.embedding.weight, std=0.02)
    def forward(self, view_ids):
        return self.embedding(view_ids)
```

### 5.5 Plücker rays 计算

Plücker rays in **vehicle frame**（time-invariant，不依赖 ego_pose）：

```python
def compute_plucker_rays(K, E, h_tok=30, w_tok=52):
    """
    K: (B, 6, 3, 3)
    E: (B, 6, 4, 4)  sensor → vehicle
    Returns: plucker (B, 6, 6, h_tok, w_tok)  — last dim is (dir, moment) ∈ R^6
    """
    # K_tok: K 缩到 token 网格（VAE stride 8 + patch 2 = 16 倍下采样）
    K_tok = K.clone()
    K_tok[..., 0, :] /= 16.0
    K_tok[..., 1, :] /= 16.0
    inv_K = torch.linalg.inv(K_tok)

    # 像素网格 (h_tok × w_tok)
    grid_y, grid_x = meshgrid(arange(h_tok), arange(w_tok))
    pixels = stack([grid_x + 0.5, grid_y + 0.5, ones], dim=-1).reshape(-1, 3)

    # 相机系方向
    dirs_cam = einsum("bvij,nj->bvni", inv_K, pixels)
    # vehicle 系方向（用 E 的旋转部分）
    dirs_vehicle = einsum("bvij,bvnj->bvni", E[..., :3, :3], dirs_cam)
    dirs_vehicle = F.normalize(dirs_vehicle, dim=-1)

    # 相机原点 in vehicle frame
    origin = E[..., :3, 3].unsqueeze(-2)              # (B, 6, 1, 3)
    moment = cross(origin.expand_as(dirs_vehicle), dirs_vehicle, dim=-1)

    plucker = cat([dirs_vehicle, moment], dim=-1)     # (B, 6, h_tok*w_tok, 6)
    plucker = plucker.reshape(B, 6, h_tok, w_tok, 6).permute(0, 1, 4, 2, 3)
    # (B, 6, 6, h_tok, w_tok)

    # broadcast over time (T'=21)
    plucker = plucker.unsqueeze(2).expand(-1, -1, 21, -1, -1, -1)
    return plucker  # (B, 6, 21, 6, 30, 52)
```

### 5.6 视角图（6 边 rig 相邻）

```
sensor 顺序（view_id 0..5）:
  0: camera_front_wide_120fov_undistorted    (front)
  1: camera_cross_left_120fov_undistorted    (front_left)
  2: camera_cross_right_120fov_undistorted   (front_right)
  3: camera_rear_left_70fov_undistorted      (rear_left)
  4: camera_rear_right_70fov_undistorted     (rear_right)
  5: camera_rear_tele_30fov_undistorted      (rear, tele)

边集 (双向):
  (0, 1)  front  <-> front_left      ←  视野重叠（车前左侧）
  (0, 2)  front  <-> front_right     ←  视野重叠（车前右侧）
  (1, 3)  fl     <-> rear_left       ←  视野重叠（车左侧）
  (3, 5)  rl     <-> rear            ←  视野重叠（车后左方）
  (5, 4)  rear   <-> rear_right      ←  视野重叠（车后右方）
  (4, 2)  rr     <-> front_right     ←  视野重叠（车右侧）
```

**注意 sensor 5 (rear_tele) 是 30° FoV**，跟 front 120° 物理上视野完全不重叠 → V1 已知 rear_tele 是最难视角，per-view loss 不会一样，验收标准对 rear_tele 单独标注。

### 5.7 参数量预算（V1）

| 模块 | 状态 | 参数量 |
|---|---|---|
| Wan2.1 VAE | frozen | ~0.4 B |
| umT5-xxl | frozen, **离线预算到 text_cache/，不进显存** | ~11 B |
| Wan2.2-I2V low_noise_model | frozen base | ~14 B |
| Wan2.2-I2V high_noise_model | frozen base | ~14 B |
| **LoRA on low_noise_model** (40 blocks × 4 linear, rank 32) | train (Stage A) | **52.4 M** |
| **LoRA on high_noise_model** (同) | train (Stage B) | **52.4 M** |
| **PluckerMLP** (6→256→5120) | train (Stage A) → frozen (Stage B) | **1.32 M** |
| **CamIDEmbed** (6×5120) | train (Stage A) → frozen (Stage B) | **0.031 M** |
| **RayCrossViewAttention × 4** (dim=2048, heads=16, 含 5120↔2048 投影) | train (Stage A) → frozen (Stage B) | **~100 M** |
| **可训总计** | Stage A | **~154 M** |
| | Stage B | **~52 M** |

任何 stage 显存里只有一个 expert（28 GB），训练显存峰值 ~40 GB。

---

## 6. 训练 Pipeline

### 6.1 Single-σ masked flow matching

V1 决定用 **single-σ across 5 target views**（与推理对齐）。代码：

```python
def sample_sigma_for_stage(B, stage, device):
    """
    Stage A: t ~ U(0, 0.643)  → σ ∈ (0, 0.900)，走 low_noise_model
    Stage B: t ~ U(0.643, 1.0) → σ ∈ (0.900, 1.0)，走 high_noise_model
    Stage A.0 warmup: 同 Stage A (T=33 时仍采 low 段)
    """
    if stage in ("A.0", "A.1"):
        t = torch.rand(B, device=device) * 0.643
    elif stage == "B":
        t = torch.rand(B, device=device) * (1.0 - 0.643) + 0.643
    sigma = (5.0 * t) / (1.0 + 4.0 * t)              # logit-shift, shift=5.0
    return sigma                                       # (B,) 标量 per sample，5 view 共享
```

```python
def add_masked_flow_matching_noise(z_all, sigma, front_idx=0):
    """
    z_all: (B, 6, 16, 21, 60, 104)
    sigma: (B,) — single per sample
    """
    sigma_b = sigma.view(-1, 1, 1, 1, 1, 1)            # broadcast 到所有 view
    eps = torch.randn_like(z_all)
    z_noisy  = (1 - sigma_b) * z_all + sigma_b * eps
    v_target = eps - z_all
    # mask front (front 整段 σ=0、loss=0)
    z_noisy[:, front_idx]  = z_all[:, front_idx]
    v_target[:, front_idx] = 0
    return z_noisy, v_target
```

### 6.2 一个 training step 的完整 trace

```python
# === step k ===

# 1) Load batch
batch = next(loader)
# rgb: (B, 6, 81, 3, 480, 832)
# K: (B, 6, 3, 3), E: (B, 6, 4, 4)
# text_emb: (B, 256, 4096), text_mask: (B, 256)

# 2) VAE encode (frozen, no_grad, per-view loop)
with torch.no_grad():
    z_all = []
    for v in range(6):
        z_v = vae.encode(rearrange(rgb[:, v], "b t c h w -> b c t h w"))
        z_all.append(z_v)
    z_all = torch.stack(z_all, dim=1)
    torch.cuda.empty_cache()

# 3) Plücker rays (no_grad, time-invariant, vehicle frame)
plucker = compute_plucker_rays(K, E, h_tok=30, w_tok=52)   # (B, 6, 21, 6, 30, 52)

# 4) Sample noise (single-σ)
sigma = sample_sigma_for_stage(B, stage, device)
z_noisy, v_target = add_masked_flow_matching_noise(z_all, sigma, front_idx=0)

# 5) Text dropout for CFG (10% null prompt)
if torch.rand(1).item() < 0.10:
    text_emb  = null_text_emb_cached.expand(B, -1, -1)
    text_mask = null_text_mask_cached.expand(B, -1)

# 6) Forward
expert = low_expert if stage in ("A.0", "A.1") else high_expert
with autocast(bf16):
    v_pred = ray_wan_dit(
        backbone_expert=expert,
        z_input=z_noisy, sigma=sigma,
        text_emb=text_emb, text_mask=text_mask,
        plucker=plucker, view_ids=arange(6),
    )
# v_pred: (B, 6, 16, 21, 60, 104)

# 7) Loss (single MSE on 5 target views, equal weight)
view_mask = torch.tensor([False, True, True, True, True, True])
loss = ((v_pred[:, view_mask] - v_target[:, view_mask]) ** 2).mean()

# 8) Per-view monitoring loss (detached)
for v_idx, v_name in [(1,"cross_left"),(2,"cross_right"),(3,"rear_left"),
                       (4,"rear_right"),(5,"rear_tele")]:
    log[f"flow_{v_name}"] = ((v_pred[:,v_idx] - v_target[:,v_idx])**2).mean().detach()

# 9) Backward + optimizer
loss.backward()
clip_grad_norm_(trainable_params, 1.0)
optimizer.step()
lr_scheduler.step()
```

### 6.3 Front 视角的 t=0 处理

backbone 每个 WanBlock 用 timestep `t` 调制 AdaLN。多视角时 timestep 是 per-view 的 `t_per_view ∈ R^V`：

```python
# RayWanDiT 内部
t_per_view = sigma.unsqueeze(1).expand(B, V).clone()  # (B, V)
t_per_view[:, 0] = 0.0                                 # front 整段 t=0

# 反 logit-shift 拿到 backbone 期望的 t
# σ = 5t/(1+4t) → t = σ/(5-4σ)
t_real = sigma / (5.0 - 4.0 * sigma)
# 同样 broadcast 到 V 维，front 那一份也是 0

# backbone 的 _prepare_time 对每个 (B*V,) 算 sinusoidal embedding + projection
e, e0 = backbone._prepare_time(t_real_per_view.flatten())
```

### 6.4 Hyperparameters

| 项 | 值 |
|---|---|
| Resolution | **480×832** (Wan2.2-I2V 官方支持) |
| FPS | 16 |
| Clip length T | 81（latent T'=21）。Stage A.0 warmup: **T=33**（latent T'=9） |
| Batch size per GPU | 1 |
| Stage A.0 warmup steps | 5,000（T=33） |
| Stage A.1 production steps | 20,000（T=81） |
| Stage B steps | 5,000（T=81） |
| save_every | 2,000 |
| LR (新模块) | 1e-4，warmup 2000，cosine to 0.1× |
| LR (LoRA) | 2e-5，warmup 2000，cosine to 0.1× |
| optimizer | bnb AdamW8bit (新) + AdamW (LoRA) |
| betas | (0.9, 0.95) |
| weight decay | 0.1 (新模块) / 0.0 (LoRA) |
| grad_clip | 1.0 |
| 精度 | bf16 compute (autocast)，fp32/8-bit Adam state |
| LoRA | rank 32, alpha 16，仅 self-attn QKVO |
| Cross-view 插入点 | blocks {7, 15, 23, 31} |
| Cross-view dim_attn | 2048 |
| Cross-view heads | 16 |
| Cross-view 视角图 | 6 边 rig 相邻 |
| Text dropout (CFG) | 10% null prompt |
| MoE boundary | σ = 0.900 (t = 0.643) |

### 6.5 工程合同（修复 BEV_WAN 所有已知坑）

**DDP 配置**（不可妥协）:

```python
DistributedDataParallel(
    module,
    device_ids=[local_rank],
    output_device=local_rank,
    broadcast_buffers=False,
    find_unused_parameters=True,           # ← 关键，BEV_WAN 用 False 死锁
    gradient_as_bucket_view=True,
    static_graph=False,
)
```

**Gradient checkpointing**:

```python
checkpoint(_run_block, hidden, use_reentrant=True)   # ← 关键，不要 False
```

**禁止 0-dim trainable param**：所有 `nn.Parameter` 至少 1-D（shape `(1,)` 而不是 `()`）。

**NCCL 环境变量**（sbatch 必带）:

```bash
export NCCL_DEBUG=INFO
export NCCL_DEBUG_SUBSYS=COLL,INIT
export NCCL_ASYNC_ERROR_HANDLING=1
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export TORCH_DISTRIBUTED_DEBUG=DETAIL
export TORCH_NCCL_TRACE_BUFFER_SIZE=2000
export TORCH_NCCL_DUMP_ON_TIMEOUT=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
```

**Aux metrics 异步访问规则**：任何只在 rank 0 跑的耗时操作（LPIPS、VAE.decode、preview 渲染）**前后必须加 `dist.barrier()`**：

```python
if compute_aux_metrics:
    dist.barrier(device_ids=[local_rank])
    if is_main_process():
        metrics = compute_lpips_psnr(...)
    dist.barrier(device_ids=[local_rank])
```

**Aux metrics 触发频率**：仅在 step 1, save_every, last_step 触发。中间所有 step 都跳过。

---

## 7. 数据 Pipeline

### 7.1 数据集真实路径

```
/scratch/project/prj-02-phai-lab/lulin/longtail/data_ft/by_uuid/<UUID>/
  ├── all_views_undistorted_simplecalib/
  │   ├── camera/
  │   │   ├── camera_front_wide_120fov_undistorted/
  │   │   │   ├── <UUID>.camera_front_wide_120fov_undistorted.mp4
  │   │   │   └── <UUID>.camera_front_wide_120fov_undistorted.timestamps.parquet
  │   │   ├── camera_cross_left_120fov_undistorted/
  │   │   ├── camera_cross_right_120fov_undistorted/
  │   │   ├── camera_rear_left_70fov_undistorted/
  │   │   ├── camera_rear_right_70fov_undistorted/
  │   │   ├── camera_rear_tele_30fov_undistorted/
  │   │   └── camera_front_tele_30fov_undistorted/   # 不用
  │   └── calibration/
  │       ├── camera_intrinsics/<...>.parquet
  │       └── sensor_extrinsics.offline/<...>.parquet
  └── vlm_caption.txt                                # VLM 生成的 caption
```

`data_10chunk/by_uuid/` 同 schema，UUID 不同（额外的 chunk）。

V1 用 `all_views_undistorted_simplecalib/`（已去畸变，尺寸跟模型直接匹配）。

### 7.2 6 个 sensor 选择

```python
SENSOR_ORDER = [
    "camera_front_wide_120fov_undistorted",   # view_id 0 (front)
    "camera_cross_left_120fov_undistorted",   # view_id 1
    "camera_cross_right_120fov_undistorted",  # view_id 2
    "camera_rear_left_70fov_undistorted",     # view_id 3
    "camera_rear_right_70fov_undistorted",    # view_id 4
    "camera_rear_tele_30fov_undistorted",     # view_id 5 (rear)
]
# 注意：不用 camera_front_tele_30fov_undistorted（前望远）
```

### 7.3 时间对齐

6 个相机时间戳 ~30 Hz，硬件同步但软件可能 ~10ms 抖动。

对齐策略（沿用 BEV_WAN 做法）：

```python
# 1) 以 front (view 0) timestamps 为基准
front_ts = read_timestamps(metadata.camera_timestamp_paths["front"])  # (~3000,) int64

# 2) 抽 81 帧 clip
clip_start = sample_clip_start(len(front_ts), anchor_seconds=10.0, jitter_seconds=2.0)
front_clip_ts = front_ts[clip_start : clip_start + 81]                # (81,)

# 3) 16 fps resample (front 视频原 ~30 fps，需要降到 16 fps)
target_fps = 16
target_dt_ns = 1_000_000_000 // target_fps
target_ts = front_clip_ts[0] + np.arange(81) * target_dt_ns           # (81,)

# 4) 对每个相机找最近邻
for v_name in SENSOR_ORDER:
    cam_ts = read_timestamps(metadata.camera_timestamp_paths[v_name])
    frame_indices = nearest_indices(cam_ts, target_ts)                # (81,)
    frames = load_rgb_clip(mp4_path, frame_indices, output_size=(480, 832))
```

### 7.4 内外参加载

```python
# Intrinsics (全相机一份 parquet)
K_path = ".../calibration/camera_intrinsics/.../camera_intrinsics.parquet"
K_raw = pd.read_parquet(K_path)
# 按 sensor_name 取每个相机的 (fx, fy, cx, cy)，scale 到 (480, 832)
K_scaled = scale_intrinsics(K_raw, output_size=(480, 832))   # (6, 3, 3)

# Extrinsics (sensor → vehicle)
E_path = ".../calibration/sensor_extrinsics.offline/.../sensor_extrinsics.offline.parquet"
E_raw = pd.read_parquet(E_path)
# 按 sensor_name 取每个相机的 (qx, qy, qz, qw, x, y, z)，转成 4×4
E = quat_xyz_to_se3(E_raw)   # (6, 4, 4)
```

**V1 用 `.offline.parquet` 版本**（精标定）。

### 7.5 VLM caption + umT5 离线缓存

```python
# 离线步骤（一次性，不在训练循环内）
for uuid in all_uuids:
    caption = read(f"{uuid}/vlm_caption.txt")
    text_emb, text_mask = umT5.encode(caption)   # (256, 4096), (256,)
    save(f"text_cache/per_uuid/{uuid}.pt", {"text_emb": text_emb, "text_mask": text_mask})

# 另外缓存一个 null prompt（CFG 需要）
null_emb, null_mask = umT5.encode("")
save("text_cache/null.pt", ...)

# 训练时
text_emb, text_mask = load(f"text_cache/per_uuid/{uuid}.pt")
if random() < 0.10:  # 10% drop for CFG
    text_emb, text_mask = load("text_cache/null.pt")
```

**VLM caption 描述的是 front 视角的场景，会广播给 6 视角。这是已知 mismatch，V1 不处理**。如果 V1 ablation 显示 rear_tele 出现"前方车流" hallucination，V2 考虑 view-specific prefix。

### 7.6 Dataset 类签名

```python
@dataclass
class RayMultiViewDataConfig:
    data_root: Path                              # data_ft/by_uuid 或 data_10chunk/by_uuid
    text_emb_cache_root: Path                    # text_cache/
    uuid_allowlist_json: Path | None = None
    clip_length: int = 81                        # warmup 阶段改 33
    output_size: tuple[int, int] = (480, 832)
    target_fps: int = 16
    clip_anchor_seconds: float = 10.0
    clip_jitter_seconds: float = 2.0
    use_undistorted_simplecalib: bool = True     # 默认 True
    use_offline_extrinsics: bool = True          # 用 .offline.parquet
    text_drop_prob: float = 0.10                 # CFG null prompt 概率
    max_items: int | None = None
    num_workers: int = 4

class RaySixCamDataset(Dataset):
    def __getitem__(self, idx) -> dict:
        return {
            "uuid": str,
            "rgb": Tensor,                       # (6, 81, 3, 480, 832)
            "K": Tensor,                         # (6, 3, 3)
            "E": Tensor,                         # (6, 4, 4)
            "text_emb": Tensor,                  # (256, 4096)
            "text_mask": Tensor,                 # (256,)
            "view_ids": Tensor,                  # (6,) = [0,1,2,3,4,5]
            "clip_start_frame": Tensor,
        }
```

---

## 8. Stage Plan + Pass/Fail Gate

每个 stage 必须过 gate 才能进下一阶段。**不过 gate 就停下来分析、不许往后跑**。

### Stage 0：环境与 sanity check（≤ 半天）

7 个验证（不查 VAE roundtrip，VAE 是 frozen 官方 ckpt 不会有问题）：

1. 加载 Wan2.2-I2V-A14B low + high expert ckpt + Wan2.1 VAE + umT5
2. 跑官方 generate.py 跑通一段 demo 视频（验证 ckpt 能用）
3. Dataset 一个 UUID 完整加载 → shape 检查 + timestamps 同步 + K/E 数值合理
4. Plücker rays 数学验证：手算一个 ray vs 代码输出
5. LoRA injection on 一个 expert：验证可训参数 = 52.4M、frozen 部分对
6. Forward smoke 1 GPU, B=1, T=33, 480×832, bf16 → finite loss + shape 对 + 显存 < 80 GB
7. 2 GPU DDP smoke 50 step → 无 NCCL hang，loss finite

**Gate**: 7 项全过

### Stage A.0：T=33 warmup（5k step）

- 单卡 → 2 GPU → 8 GPU 渐进 scale
- 训 low LoRA + 共享新模块
- 仅采 t ~ U(0, 0.643)
- T=33（latent T'=9），480×832

**Gate**:
- loss 单调下降（rolling mean over 500 step）
- step_s 稳定（不递增 → 没有 memory leak）
- 8 GPU 跑 200 step 无 NCCL hang
- 显存 < 60 GB

### Stage A.1：T=81 production（20k step）

- 16 GPU 双节点
- 继承 Stage A.0 的 ckpt
- 切到 T=81

**Gate**:
- 16 GPU 跑 500 step 无 NCCL hang（**这是 BEV_WAN 死掉的地方**）
- step_s ≤ 90s
- loss 持续下降
- 中间 ckpt（每 2k step）能 reload

### Stage B：High LoRA（5k step）

- 16 GPU
- 加载 Stage A.1 共享模块 + low LoRA → frozen
- 注入 high LoRA on high expert
- 仅采 t ~ U(0.643, 1.0)
- 训 ~5k step

**Gate**:
- loss 收敛（high σ 段噪声大，loss 会比 low 段高，看趋势不看绝对值）
- 显存 < 50 GB（high expert 28 GB + LoRA + activation）
- 整段无 hang

### Stage 5：Inference 验收

训完后跑评测：

| 指标 | 阈值 |
|---|---|
| FVD on 5 target views vs naive baseline | ≤ 80% |
| LPIPS vs GT (rear_tele) | < 0.4 |
| LPIPS vs GT (其它 4 view) | < 0.3 |
| Cross-view consistency (沿 view_edges 的 hidden cosine) | > 0.5 |
| Camera ray shuffle test | 输出明显变化 |
| Camera id swap test | 输出主要由 rays 决定 |
| Inference time per clip (40 steps, B=1, 16 GPU) | < 10 min |

baseline = "5 个 target view 各自独立用 Wan2.2-I2V 拿 front 单帧当 image cond 生成"。

### Stage 6：Ablation（可选）

依次关掉每一项，跑 5k step 看 rear LPIPS / cross-view consistency 变化：

| Ablation | 关掉什么 |
|---|---|
| no_cva | 4 个 RayCrossViewAttention 的 gate 强制为 0 |
| no_plucker | PluckerMLP 输出全零 |
| no_camid | CamIDEmbed 输出全零 |
| less_edges | 视角图从 6 边降到 5 边（去掉 (1,3) 和 (4,2)） |
| no_lora | LoRA 不训（rank=0） |
| no_text | text_emb 永远 null |

---

## 9. 推理 Pipeline

### 9.1 Inference 算法

```python
def inference(
    front_rgb,       # (T_rgb=81, 3, 480, 832)
    K_all,           # (6, 3, 3) rig GT
    E_all,           # (6, 4, 4) rig GT
    text_prompt,     # str
    num_steps=40,
    guide_scale=3.5,
):
    # 1) Encode front
    z_front = vae.encode(front_rgb[None])  # (1, 16, 21, 60, 104)

    # 2) Init 5 targets from noise
    z_targets = torch.randn(1, 5, 16, 21, 60, 104, dtype=bf16)
    z = torch.cat([z_front[:, None], z_targets], dim=1)  # (1, 6, ...)

    # 3) Plücker (vehicle frame, time-invariant)
    plucker = compute_plucker_rays(K_all[None], E_all[None], h_tok=30, w_tok=52)

    # 4) Text encode
    text_emb, text_mask = umT5.encode(text_prompt)
    null_emb, null_mask = load_cached_null()

    # 5) Sigma schedule (logit-shift, descending)
    sigmas = scheduler.sigmas_descending(num_steps=40, shift=5.0)

    for sigma in sigmas:
        # 选 expert
        expert = high_expert if sigma > 0.900 else low_expert

        # 强制 front 干净
        z[:, 0] = z_front[0]

        # CFG: 双 forward
        v_cond   = ray_wan_dit(expert, z, sigma, text_emb,  text_mask, plucker, view_ids, shared)
        v_uncond = ray_wan_dit(expert, z, sigma, null_emb,  null_mask, plucker, view_ids, shared)
        v_pred = v_uncond + guide_scale * (v_cond - v_uncond)

        # ODE step
        z = scheduler.step(z, v_pred, sigma)
        z[:, 0] = z_front[0]   # 再保险

    # 6) Decode 5 targets
    target_rgb = vae.decode(rearrange(z[:, 1:6], "b v c t h w -> (b v) c t h w"))
    return target_rgb  # (5, 3, 81, 480, 832)
```

### 9.2 Train/Inference 对照（验证一致性）

| 项 | Train | Infer | 一致 |
|---|---|---|---|
| 6 view 拼 batch 维 | ✅ | ✅ | ✅ |
| z[:, 0] 干净 latent | ✅ | ✅ | ✅ |
| z[:, 1..5] 噪声 | (1-σ)·z + σ·noise | randn → iterative denoise | ✅ 分布一致 |
| σ schedule | uniform(0,1) per sample | descending 40 steps | ✅ 训练样本覆盖 [0,1] |
| Plücker | vehicle frame | vehicle frame | ✅ |
| Expert routing | by σ | by σ | ✅ |
| text 输入 | 90% caption + 10% null | 100% caption + 100% null (CFG 双 forward) | ✅ |
| Cross-view attention | gated (gate ≠ 0 训完) | 直接用 | ✅ |

### 9.3 推理时间估算

- VAE encode front: ~2 s
- 40 步 × 2 forward (CFG) × ~3 s/forward (B=1, H200): ~240 s
- VAE decode 5 targets: ~10 s
- **total: ~4-5 min per clip**

---

## 10. 文件 Layout

```
Ray_WAN/
├── Wan2.2/                                  # 用户已放进来的官方 repo（不动）
├── checkpoints/
│   └── Wan2.2-I2V-A14B/                     # 待 huggingface-cli download
│       ├── low_noise_model/
│       └── high_noise_model/
├── docs/
│   ├── DESIGN.md                            # ← 本文档
│   └── STAGE_LOG.md                         # 每个 stage gate 通过的证据（实施过程中写）
├── ray_wan/
│   ├── __init__.py
│   ├── configs/
│   │   ├── default.py                       # dataclass 配置（不用 yaml）
│   │   ├── smoke.py                         # 单卡/2-GPU smoke
│   │   ├── stage_a0.py                      # T=33 warmup
│   │   ├── stage_a1.py                      # T=81 production
│   │   └── stage_b.py                       # High LoRA
│   ├── data/
│   │   ├── multiview_dataset.py             # RaySixCamDataset
│   │   ├── rig_parquet.py                   # 6 sensor 元数据（拷自 BEV_WAN，改 sensor 列表）
│   │   ├── video_io.py                      # mp4 读取（拷自 BEV_WAN）
│   │   ├── text_emb_cache.py                # umT5 缓存
│   │   └── transforms.py                    # K scaling, time alignment
│   ├── models/
│   │   ├── __init__.py
│   │   ├── ray_wan_dit.py                   # 主 wrapper（持单 expert + LoRA + 共享模块）
│   │   ├── ray_cross_view_attention.py      # gated CVA, dim=2048
│   │   ├── camera_embed.py                  # PluckerMLP + CamIDEmbed
│   │   ├── plucker.py                       # 几何（vehicle frame，time-invariant）
│   │   ├── wan22_lora.py                    # LoRA 注入到单 expert
│   │   ├── wan22_backbone.py                # 加载 Wan2.2 expert + xformers fallback
│   │   └── wan_vae.py                       # Wan2.1 VAE bridge
│   ├── training/
│   │   ├── __init__.py
│   │   ├── train_ray.py                     # 主训练入口（按 stage 切分）
│   │   ├── forward_ray.py                   # training_step
│   │   ├── losses/
│   │   │   └── masked_flow_match.py         # single-σ 版本
│   │   ├── schedulers.py                    # logit-shift + descend
│   │   ├── distributed.py                   # NCCL setup, barrier helpers
│   │   └── checkpoint.py                    # save/load with stage awareness
│   ├── inference/
│   │   ├── __init__.py
│   │   ├── teacher.py                       # full inference loop
│   │   └── eval_metrics.py                  # FVD / LPIPS / cross-view consistency
│   └── scripts/
│       ├── sanity_check.py                  # Stage 0 7 项验证
│       ├── precompute_text_emb.py           # umT5 离线缓存
│       ├── verify_checkpoints.py
│       └── ray_shuffle_test.py              # camera ray shuffle test
├── slurm/
│   ├── stage0_sanity.sbatch
│   ├── stage_a0_2gpu.sbatch                 # T=33 warmup
│   ├── stage_a0_8gpu.sbatch
│   ├── stage_a1_16gpu.sbatch                # T=81 production
│   └── stage_b_16gpu.sbatch
└── tests/
    ├── test_ray_cross_view_attention.py
    ├── test_camera_embed.py
    ├── test_plucker.py
    ├── test_wan22_lora.py
    ├── test_masked_flow_match.py
    └── test_forward_smoke.py
```

**复用策略**：

- **拷贝**（不 import）：`rig_parquet.py`、`video_io.py`、`text_emb_cache.py` 从 BEV_WAN 取，**修改 SENSOR_ORDER 和路径常量**适配 Ray_WAN
- **绝不复用**：`wan_multiview_decoder.py`、`cross_view_attention.py`、`wan_lora.py`、`train_multiview.py`、`forward_multiview.py`——这些携带 BEV_WAN 的 NCCL bug，必须新写

---

## 11. Compute & 时间预算

### 11.1 显存（H200 96 GB，B=1，T=81，480×832，bf16）

| 项 | 显存 |
|---|---|
| Wan2.1 VAE (frozen) | ~0.8 GB |
| Wan2.2 expert (low **或** high，单 stage 只一个) | ~28 GB |
| LoRA (params + 8-bit Adam state) | ~0.3 GB |
| 共享新模块 (params + state) | ~0.4 GB |
| Activation (T=81, 6 view, gradient checkpoint) | ~10 GB |
| **base 总计** | **~40 GB** |
| H200 margin | **~56 GB**（充足） |

如果 actually OOM，回退到 T=65 或开 `activation_cpu_offload=True`。

### 11.2 训练时间（粗估）

| Stage | step 数 | step_s | 总时间（16 GPU） |
|---|---|---|---|
| 0 sanity | — | — | 半天 |
| A.0 warmup (T=33, 8 GPU) | 5,000 | ~30s | ~42 hours |
| A.1 production (T=81, 16 GPU) | 20,000 | ~70s | ~390 hours (~16 天) |
| B (T=81, 16 GPU) | 5,000 | ~70s | ~100 hours (~4 天) |
| **总训练** | | | **~21 天** |

如果不可接受，扩到 32 GPU → 总时间减半到 ~10 天。

### 11.3 推理速度

- 单 clip 40 step (CFG=3.5): ~5 min
- 单 clip 20 step + CFG=1.0 (no CFG): ~1.5 min
- 大规模 evaluation: 用 20 step + no CFG

---

## 12. Failure Modes & Mitigations

| Failure | 概率 | Mitigation |
|---|---|---|
| 16-GPU NCCL hang | 15-20% | §6.5 工程合同 + Stage A.1 16-GPU 500 step gate；hang 立刻用之前 5 假设诊断 prompt 定位 |
| Cross-view 一致性不够（rear 一致性差） | 20-30% | Stage 6 ablation 量化 cross-view 贡献；不够则增 dim 或加块 |
| MoE 显存爆 | 5-10% | 顺序训策略已经避开；极端情况开 cpu offload |
| Loss 不收敛 | 10% | Stage 0 7 项 sanity check 必过；任何 step nan/inf 立刻停 |
| 目标视角模糊 | 20% | LoRA rank 32→64；增加 cross-view dim |
| Plücker 被 ignore | 15% | Camera ray shuffle test；监控 `‖plucker_emb‖ / ‖patch_emb‖` |
| train/infer mismatch | 10% | Stage 0 mini-eval（训 100 step 后立刻跑一次 inference 看是否合理） |
| rear_tele (30° FoV) 跟其它视角不可比 | 高（已知） | per-view loss 监控；验收对 rear_tele 单独标准 |
| VLM caption 描述 front 但 broadcast 给 rear → hallucination | 中 | V1 接受，监控 rear_tele 是否出现"前方车流"现象；V2 考虑 view-specific caption |

---

## 13. Out of Scope V1（明确不做）

- ❌ Shared World Encoder / world tokens
- ❌ Camera-Aware World Decoder
- ❌ Camera dropout（V1 推理永远 front-only）
- ❌ ego_pose / odom / ego_predictor
- ❌ visibility head / mask
- ❌ graph loss / x0 reconstruction loss / temporal warping loss
- ❌ 学习的 SE(3) pose residual
- ❌ 显式 NeRF / 3D / depth 监督
- ❌ K+E augmentation（V1 仅评测自有数据，train/infer 都用 rig GT）
- ❌ 384×672（Wan2.2-I2V 不支持）
- ❌ 6 view 全部加噪去噪（front 必须永远干净）
- ❌ joint finetune Stage C（共享模块在 Stage A 已收敛，不再让 Stage B 联动）
- ❌ LoRA on cross-attn-with-text 或 FFN
- ❌ View-specific caption（V2 候选）
- ❌ 推理时支持 vipe K+E（V2 候选，需要 K+E augmentation 训练）

---

## 14. V1 决定全集（Quick Reference）

| 项 | 值 |
|---|---|
| Backbone | Wan2.2-I2V-A14B (MoE 双 expert) |
| LoRA target | self-attn QKVO, rank 32 alpha 16 |
| LoRA on cross-attn-with-text / FFN | 不做 |
| MoE 训练策略 | 顺序训：Stage A.0 warmup (T=33) → A.1 production (T=81) → B |
| 共享模块 (Plücker MLP + Cam ID + Cross-view) | Stage A 训，Stage B 冻结 |
| Stage A 用 expert | low_noise_model (high 不加载) |
| Stage B 用 expert | high_noise_model (low + shared frozen) |
| Stage A σ 范围 | (0, 0.900) → t ∈ (0, 0.643) |
| Stage B σ 范围 | (0.900, 1.0) → t ∈ (0.643, 1.0) |
| τ schedule | **single-σ**（5 view 共享，不是 per-view） |
| σ formula | logit-shift, shift=5.0 |
| Plücker 参考系 | **vehicle frame**, time-invariant |
| ego_pose | **不用**（NVS 任务，front RGB 提供 temporal） |
| K+E 来源 | rig parquet GT，train/infer 都用 |
| K+E augmentation | 不做 |
| 视角图 | 6 边 rig 相邻（沿用 BEV_WAN） |
| Cross-view dim_attn | 2048 |
| Cross-view heads | 16 |
| Cross-view 块数 / 插入点 | 4 / blocks {7, 15, 23, 31} |
| Cross-view 初始化 | 小 std 高斯 + tanh(gate) gating，gate 初始化 0 |
| Cross-view scalar param `alpha` | shape (1,) **不能** 0-dim |
| PluckerMLP 初始化 | 小 std 高斯（不零） |
| CamIDEmbed 初始化 | std=0.02 |
| Resolution | 480×832 |
| FPS | 16 |
| Clip length | 81 (warmup 33) |
| Front view σ | 整段 81 帧 t=0 |
| Text cond | per-UUID umT5 cache (VLM caption) |
| Text drop for CFG | 10% null prompt |
| View-specific caption | V2 候选 |
| Camera dropout | 不做 |
| dataset 路径 | `/scratch/.../longtail/data_ft/by_uuid/<UUID>/all_views_undistorted_simplecalib/` |
| 6 sensor | front_wide, cross_left, cross_right, rear_left, rear_right, **rear_tele** |
| 时间对齐 | 以 front timestamps 为基准最近邻，16 fps resample |
| 内外参 parquet | 用 `.offline.parquet` 版本（精标定） |
| DDP | `find_unused_parameters=True`, `gradient_as_bucket_view=True`, `static_graph=False` |
| Gradient checkpointing | `use_reentrant=True` |
| 0-dim trainable param | 禁止 |
| NCCL env vars | DEBUG=INFO, ASYNC_ERROR_HANDLING=1, TRACE_BUFFER=2000, DUMP_ON_TIMEOUT=1 |
| Aux metrics | rank 0 only，前后 dist.barrier，仅 step 1 / save_every / last |
| 推理 sigma steps | 40 |
| 推理 CFG guide_scale | 3.5 (low) / 3.5 (high)，Wan2.2 默认 |
| 推理双 expert + 双 LoRA | 同时 in-mem |
| 显存预算 (训练单 stage) | ~40 GB |
| 显存预算 (推理) | ~63 GB |
| 总训练时间预算 | ~21 天 @ 16 GPU |
| 单 clip 推理时间 | ~5 min @ 40 step CFG |

---

## 15. 实施顺序（给 coding agent 的指令）

按以下 Phase 1-8 顺序写代码，分 3 个 checkpoint 停止汇报。每个 phase 完成后追加记录到 `docs/STAGE_LOG.md`；只在 checkpoint 停止等待用户继续。

### Checkpoint 1: Phases 1 → 2 → 3

#### Phase 1: Infrastructure

- Step 1.1 `ray_wan/` Python package skeleton
- Step 1.2 `ray_wan/configs/default.py` dataclass configs
- Step 1.3 `ray_wan/training/distributed.py` DDP helpers and engineering contract
- Step 1.4 `ray_wan/training/schedulers.py` flow-match scheduler
- Step 1.5 `ray_wan/training/losses/masked_flow_match.py` single-σ masked flow matching
- Log "Phase 1 done" to `docs/STAGE_LOG.md`; continue immediately to Phase 2.

#### Phase 2: Data

- Step 2.1 `ray_wan/data/rig_parquet.py`
- Step 2.2 `ray_wan/data/video_io.py`
- Step 2.3 `ray_wan/data/text_emb_cache.py`
- Step 2.4 `ray_wan/data/transforms.py`
- Step 2.5 `ray_wan/data/multiview_dataset.py`
- Step 2.6 `ray_wan/scripts/precompute_text_emb.py`
- Step 2.7 `tests/test_dataset_loading.py`
- Log "Phase 2 done" and test results to `docs/STAGE_LOG.md`; continue immediately to Phase 3.

#### Phase 3: Models — geometry + new modules

- Step 3.1 `ray_wan/models/plucker.py`
- Step 3.2 `ray_wan/models/camera_embed.py`
- Step 3.3 `ray_wan/models/ray_cross_view_attention.py`
- Step 3.4 `tests/test_camera_embed.py`, `tests/test_plucker.py`, `tests/test_ray_cross_view_attention.py`
- Log "Phase 3 done" and test results to `docs/STAGE_LOG.md`.
- Stop at Checkpoint 1 and report; wait for user to say "continue" before Phase 4.

### Checkpoint 2: Phases 4 → 5

#### Phase 4: Models — backbone + LoRA

- Step 4.1 `ray_wan/models/wan_vae.py`
- Step 4.2 `ray_wan/models/wan22_backbone.py`
- Step 4.3 `ray_wan/models/wan22_lora.py`
- Step 4.4 `ray_wan/models/ray_wan_dit.py`
- Step 4.5 `tests/test_wan22_lora.py`, `tests/test_forward_smoke_cpu.py`
- This is the first phase touching the real Wan2.2 backbone API; if the interface is unclear after reading `Wan2.2/wan/modules/model.py`, stop and ask rather than guess.
- Log "Phase 4 done" and test results to `docs/STAGE_LOG.md`; continue immediately to Phase 5.

#### Phase 5: Training logic

- Step 5.1 `ray_wan/training/forward_ray.py`
- Step 5.2 `ray_wan/training/checkpoint.py`
- Step 5.3 `ray_wan/training/train_ray.py`
- Step 5.4 `ray_wan/configs/stage_a0.py`, `stage_a1.py`, `stage_b.py`
- Step 5.5 `ray_wan/configs/smoke.py`
- Log "Phase 5 done" to `docs/STAGE_LOG.md`.
- Stop at Checkpoint 2 and report; wait for user to say "continue" before Phase 6.

### Checkpoint 3: Phases 6 → 7 → 8

#### Phase 6: Inference

- Step 6.1 `ray_wan/inference/teacher.py`
- Step 6.2 `ray_wan/inference/eval_metrics.py`
- Step 6.3 `ray_wan/scripts/ray_shuffle_test.py`
- Log "Phase 6 done" to `docs/STAGE_LOG.md`; continue immediately to Phase 7.

#### Phase 7: Sanity check entry + sbatch

- Step 7.1 `ray_wan/scripts/sanity_check.py`
- Step 7.2 `slurm/stage0_sanity.sbatch`
- Step 7.3 `slurm/stage_a0_2gpu.sbatch`
- Step 7.4 `slurm/stage_a0_8gpu.sbatch`
- Step 7.5 `slurm/stage_a1_16gpu.sbatch`
- Step 7.6 `slurm/stage_b_16gpu.sbatch`
- Log "Phase 7 done" to `docs/STAGE_LOG.md`; continue immediately to Phase 8.

#### Phase 8: Smoke validation

- Step 8.1 Run `ray_wan/scripts/sanity_check.py` up to step 5 locally when GPU is available
- Step 8.2 Run `tests/test_forward_smoke_cpu.py`
- Step 8.3 Log "Phase 8 done" to `docs/STAGE_LOG.md`.
- Stop at Checkpoint 3 and report final status.

每完成一个文件：

- 运行对应 unit test（如有）
- 跑 lint + type check
- **不**做 git commit（让用户自己决定）

---

## 16. 一句话总结

> **Wan2.2-I2V-A14B (MoE) 作为 frozen backbone，按 σ 顺序训 low LoRA + 共享模块 → 再训 high LoRA（共享冻结）。前视整段 σ=0，5 个目标视角共享 single-σ 联合去噪，6 个视角拼 batch 维 + 4 块 gated cross-view attention（dim=2048，6 边 rig 相邻视角图）+ Plücker rays（vehicle frame，time-invariant，不用 ego_pose）。可训参数 Stage A ~154M / Stage B ~52M，工程合同保证 16-GPU 不再 NCCL hang。Train/infer 严格对齐：rig GT K+E、single-σ、front 整段 t=0、CFG 10% drop。**
