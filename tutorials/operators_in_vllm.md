# vLLM 推理链路中的算子分类详解

> 本文档梳理 vLLM 推理链路中使用的三类算子——**torch 原生算子**、**Triton 内核**、**vLLM 自定义 C++/CUDA 内核**，说明它们各自在推理链路的哪个环节发挥作用，为什么用这种算子，以及相互之间的协作关系。

---

## 目录

1. [三类算子总览](#1-三类算子总览)
2. [推理链路全景图](#2-推理链路全景图)
3. [各层次算子详解](#3-各层次算子详解)
   - [3.1 Embedding 层](#31-embedding-层)
   - [3.2 归一化层 (RMSNorm / LayerNorm)](#32-归一化层-rmsnorm--layernorm)
   - [3.3 注意力层 (Attention)](#33-注意力层-attention)
   - [3.4 线性投影层 (Linear)](#34-线性投影层-linear)
   - [3.5 MoE 层](#35-moe-层)
   - [3.6 KV Cache / 内存管理](#36-kv-cache--内存管理)
   - [3.7 分布式通信](#37-分布式通信)
   - [3.8 采样层 (Sampling)](#38-采样层-sampling)
   - [3.9 融合算子](#39-融合算子)
4. [三类算子的设计哲学](#4-三类算子的设计哲学)
5. [代码位置总表](#5-代码位置总表)

---

## 1. 三类算子总览

| 算子类型 | 关键词 | 特点 |
|----------|--------|------|
| **torch 原生** | `F.linear`, `F.embedding`, `F.softmax` | 通用性好，不依赖特殊硬件，作为基础算子和兜底方案 |
| **Triton** | `@triton.jit`, `triton_attn`, `triton_moe` | 跨 GPU 厂商可移植，开发效率高，性能接近手写 CUDA |
| **custom C++/CUDA** | `torch.ops._C`, `csrc/`, `_C_stable_libtorch` | 性能关键路径的极致优化，kernel fusion 减少 launch 开销 |

**选择逻辑**：能复用 PyTorch 原生时不重复造轮子→需要跨平台时优先 Triton→对性能最敏感的路径用手写 CUDA/C++。

---

## 2. 推理链路全景图

一次完整 forward pass 中三类算子的分布：

```
输入 tokens
   │
   ▼
┌── ❶ Embedding ──────────────────────────── torch native ────┐
│   F.embedding 查表 (无需特殊优化)                              │
└──────────────────────────────────────────────────────────────┘
   │
   ▼
┌── ❷ 每个 Transformer Block ─────────────────────────────────┐
│                                                               │
│  ┌─ RMSNorm ────────────────────── custom CUDA ───────────┐  │
│  │  rms_norm, fused_add_rms_norm (残差+归一融合)           │  │
│  └────────────────────────────────────────────────────────┘  │
│                                                               │
│  ┌─ Attention ──────────── 三类共存，最复杂的部分 ─────────┐  │
│  │                                                          │  │
│  │  后端 (Platform 根据硬件能力选择):                         │  │
│  │  ├── FlashAttention : 外部 CUDA 库 (flash_attn)          │  │
│  │  ├── FlashInfer     : 外部 CUDA 库 (flashinfer)          │  │
│  │  ├── Triton Attn    : ★ 纯 Triton 内核                   │  │
│  │  ├── FlexAttention  : torch native (PyTorch→Triton)      │  │
│  │  ├── CPU Attn       : custom C++                         │  │
│  │  └── ROCm Attn      : 外部 CUDA/ROCm 库 (aiter)          │  │
│  │                                                          │  │
│  │  辅助算子:                                                │  │
│  │  ├── RoPE           : ★ custom CUDA                     │  │
│  │  └── KV Cache 写入   : ★ custom CUDA + Triton 备选       │  │
│  └──────────────────────────────────────────────────────────┘  │
│                                                               │
│  ┌─ Linear (Q/K/V/O 投影) ─── 根据量化方案动态分发 ────────┐  │
│  │                                                          │  │
│  │  无量化      → torch native (F.linear)                   │  │
│  │  FP8         → ★ custom CUDA (CUTLASS scaled_mm)         │  │
│  │  AWQ/GPTQ    → ★ custom CUDA + Triton 备选               │  │
│  │  Marlin      → ★ custom CUDA                             │  │
│  │  Compressed  → ★ custom CUDA + Triton 备选               │  │
│  │  FP4/MXFP4   → ★ custom CUDA (CUTLASS 4.x, Qutlass)     │  │
│  │  CPU         → ★ custom C++ (oneDNN)                     │  │
│  └──────────────────────────────────────────────────────────┘  │
│                                                               │
│  ┌─ MoE Router (如适用) ───────── custom CUDA ─────────────┐  │
│  │  topk_softmax, moe_align_block_size                       │  │
│  └──────────────────────────────────────────────────────────┘  │
│                                                               │
│  ┌─ MoE Experts (如适用) ───────── 三类全覆盖 ─────────────┐  │
│  │  Triton MoE     : ★ 纯 Triton                            │  │
│  │  CUTLASS MoE    : ★ custom CUDA                          │  │
│  │  DeepGemm MoE   : 外部 CUDA 库                            │  │
│  │  Marlin MoE     : ★ custom CUDA                          │  │
│  │  TRT-LLM MoE    : 外部 CUDA 库                            │  │
│  │  Fallback       : torch native (F.linear 循环)            │  │
│  └──────────────────────────────────────────────────────────┘  │
│                                                               │
│  ┌─ 融合算子 ───────────── custom CUDA ─────────────────────┐  │
│  │  fusions: QK-Norm+RoPE, SiLU+Quant, Merge-Attn-States    │  │
│  └──────────────────────────────────────────────────────────┘  │
└──────────────────────────────────────────────────────────────┘
   │
   ▼
┌── ❸ LM Head (输出投影) ─── 同 Linear，按量化分发 ─────────────┐
└──────────────────────────────────────────────────────────────┘
   │
   ▼
┌── ❹ Sampling (采样) ───────── Triton + custom CUDA ─────────┐
│   topk_topp_triton.py (Triton)                                │
│   apply_repetition_penalties (custom CUDA)                    │
└──────────────────────────────────────────────────────────────┘
```

---

## 3. 各层次算子详解

### 3.1 Embedding 层

**全部使用 torch 原生算子**。

```python
# 简单的查表操作，PyTorch 已高度优化，无需自定义内核
F.embedding(input_, weight)
```

| 算子 | 类型 | 原因 |
|------|------|------|
| `F.embedding` | torch native | 查表操作无计算密集瓶颈，PyTorch 实现已足够 |

---

### 3.2 归一化层 (RMSNorm / LayerNorm)

**以 custom CUDA 为主，LayerNorm 用 torch 原生**。

| 归一化类型 | 算子类型 | 说明 |
|-----------|----------|------|
| **RMSNorm** | custom CUDA | `torch.ops._C.rms_norm` —— 高频调用，自定义内核减少 kernel launch 开销 |
| **Fused Add + RMSNorm** | custom CUDA | `torch.ops._C.fused_add_rms_norm` —— 将残差连接和 RMSNorm **融合为一个 kernel**，避免中间张量的读写 |
| **RMSNorm + 量化** | custom CUDA | `rms_norm_dynamic_per_token_quant` / `rms_norm_per_block_quant` —— 归一化+量化一步完成 |
| **LayerNorm** | torch native | `F.layer_norm` —— 使用频率远低于 RMSNorm，PyTorch 原生实现足够 |
| **RMSNormGated** | torch native | RMS + SiLU 门控，纯 PyTorch 组合实现 |

> **为什么 RMSNorm 不用 Triton？**
> RMSNorm 是逐元素操作（memory-bound），不是计算密集型（compute-bound）。瓶颈在显存带宽而非算力。手写 CUDA 可以做 register-level 优化和更好的 vectorized memory access。此外和残差连接、量化的融合也只有 CUDA 能做。

---

### 3.3 注意力层 (Attention)

**三类算子全覆盖，是整个推理链路中算子类型最丰富的部分**。

#### 3.3.1 Attention 计算本身

| Backend | 算子类型 | 硬件 | 说明 |
|---------|----------|------|------|
| **FlashAttention** | 外部 CUDA 库 | NVIDIA | `flash_attn_varlen_func` —— 业界标准的高效 attention 实现 |
| **FlashInfer** | 外部 CUDA 库 | NVIDIA | FlashInfer 的 attention 内核，针对特定场景优化 |
| **Triton Attention** | **纯 Triton** | 跨平台 | vLLM 自研 Triton attention，包括 decode/prefill/unified 三种变体 |
| **FlexAttention** | torch native (→Triton) | 跨平台 | `torch.nn.attention.flex_attention` —— PyTorch 2.5+ 内置，编译为 Triton |
| **CPU Attention** | custom C++ | CPU | `torch.ops._C.cpu_attention_with_kv_cache` |
| **ROCm Attention** | 外部 CUDA/ROCm | AMD | `torch.ops._rocm_C.paged_attention` + aiter 库 |

#### 3.3.2 MLA (Multi-head Latent Attention) 后端

MLA 是 DeepSeek 等模型使用的变体，有独立的算子实现：

| MLA Backend | 算子类型 | 说明 |
|-------------|----------|------|
| **CUTLASS MLA** | custom CUDA | `sm100_cutlass_mla_decode` —— SM100 架构优化 |
| **FlashAttn MLA** | 外部 CUDA 库 | flash_attn 的 MLA 支持 |
| **FlashInfer MLA** | 外部 CUDA 库 | FlashInfer 的 MLA 内核 |
| **FlashMLA** | 外部 CUDA 库 | NVIDIA flash_mla 库 |
| **Triton MLA** | **Triton** | 纯 Triton MLA，跨平台 |
| **Aiter Triton MLA** | **Triton** | ROCm aiter Triton MLA |

#### 3.3.3 Attention 辅助算子

| 算子 | 类型 | 说明 |
|------|------|------|
| **RoPE (旋转位置编码)** | custom CUDA | `torch.ops._C.rotary_embedding` —— 逐头旋转，高度优化 |
| **KV Cache 写入** | custom CUDA + Triton 备选 | `torch.ops._C_cache_ops.reshape_and_cache` (CUDA) / `triton_reshape_and_cache_flash.py` (Triton) |
| **Merge Attn States** | custom CUDA | `torch.ops._C.merge_attn_states` —— 合并 prefix + suffix attention 输出 (cascade attention) |

> **Triton Attention 的战略意义**：
> 对于非 NVIDIA 厂商（AMD、Intel GPU 等），手写 CUDA 不可用。Triton Attention 是他们获得高性能 attention 的关键路径——无需为每个平台重写内核，一套 Triton 代码即可在支持 Triton 的所有硬件上编译运行。

---

### 3.4 线性投影层 (Linear)

**根据量化方案动态分发到 torch native、custom CUDA 或 Triton**。

核心分发逻辑在 `layers/utils.py:dispatch_unquantized_gemm()`，量化方法的 `apply()` 各自决定用哪种算子。

| 量化方案 | 算子类型 | 说明 |
|----------|----------|------|
| **无量化** | **torch native** | `F.linear(x, weight, bias)` —— 直接调 PyTorch |
| **FP8 (W8A8)** | **custom CUDA** | `cutlass_scaled_mm` → `torch.ops._C` —— CUTLASS 3.x 高度优化的 FP8 GEMM |
| **AWQ (W4A16)** | **custom CUDA** + Triton 备选 | `torch.ops._C.awq_gemm` (CUDA)；`VLLM_USE_TRITON_AWQ` 时回退到 `awq_gemm_triton` (Triton) |
| **GPTQ (W4A16)** | **custom CUDA** | `torch.ops._C.gptq_gemm` |
| **Marlin (INT4/FP8)** | **custom CUDA** | `torch.ops._C.marlin_gemm` —— Marlin 是 GPTQ 的进一步优化 |
| **Compressed-Tensors** | **custom CUDA** + Triton 备选 | 优先 `cutlass_scaled_mm` (CUDA)；ROCm 上回退 `triton_scaled_mm` (Triton) |
| **FP4 / NVFP4** | **custom CUDA** | `cutlass_scaled_fp4_mm` (CUTLASS 4.x), `matmul_mxf4_bf16_tn` (Qutlass) |
| **MXFP4** | **custom CUDA** | Qutlass `matmul_mxf4_bf16_tn` + `fusedQuantizeMx` |
| **W4A8** | **custom CUDA** | `cutlass_w4a8_mm` |
| **Machete (W4A16等)** | **custom CUDA** | `machete_mm` |
| **CPU (OneDNN)** | **custom C++** | `torch.ops._C.onednn_mm`, `int8_scaled_mm_with_quant` |

> **Triton 在量化中的角色：兼容性桥梁**
> CUTLASS 的某些内核对矩阵形状有严格限制（要求 M、N、K 满足特定对齐）。当模型参数不满足这些约束时，回退到 Triton 实现。同时 ROCm 平台也更依赖 Triton 备选路径。

---

### 3.5 MoE 层

**三类算子全覆盖，根据场景和硬件选择最优实现**。

#### 3.5.1 MoE Router（门控路由）

| 算子 | 类型 | 说明 |
|------|------|------|
| `moe_align_block_size` | custom CUDA | 将 token 按 expert 对齐到 block size |
| `topk_softmax` / `topk_sigmoid` | custom CUDA | 门控函数 |
| `grouped_topk` | custom CUDA | 分组 top-k 路由 |
| `moe_sum` | custom CUDA | 各 expert 输出的加权求和 |
| `shuffle_rows` | custom CUDA | token 重排 |

> MoE Router 100% 使用 custom CUDA——这部分是 memory-bound 的排列/归约操作，需要精细的显存访问控制。

#### 3.5.2 MoE Experts

| 实现 | 算子类型 | 说明 |
|------|----------|------|
| **Triton MoE** | **纯 Triton** | `fused_moe_kernel`, `invoke_fused_moe_triton_kernel` —— vLLM 的主线 Triton MoE 实现 |
| **CUTLASS MoE** | custom CUDA | FP8 grouped GEMM，CUTLASS 优化 |
| **DeepGemm MoE** | 外部 CUDA 库 | DeepSeek `deep_gemm` 库 |
| **Marlin MoE** | custom CUDA | WNA16 (INT4 权重 + FP16 激活) MoE |
| **TRT-LLM MoE** | 外部 CUDA 库 | TensorRT-LLM 的 MoE（bf16/fp8/mxfp4/nvfp4） |
| **ROCm Aiter MoE** | 外部 ROCm 库 | AMD aiter MoE |
| **GPT OSS Triton MoE** | **Triton** | GPU-poor 优化的 Triton MoE |
| **Fused Batched MoE** | **Triton** | 批量 Triton MoE |
| **Fallback** | **torch native** | 循环调用 `F.linear` —— 当所有优化路径不可用时的兜底 |

> **为什么 MoE 是 Triton 的主战场？**
> MoE 涉及 token-to-expert 的动态调度和批量 GEMM，属于 "custom 算子" 的典型场景——PyTorch 没有原生 MoE 算子。Triton 相比 CUDA 开发成本低得多，且 MoE 的计算模式（grouped GEMM）在 Triton 中表达自然。对于常见精度（bf16/fp16），Triton MoE 性能已接近手写 CUDA。

---

### 3.6 KV Cache / 内存管理

**以 custom CUDA 为核心，Triton 提供备选**。

所有操作通过 `torch.ops._C_cache_ops` 分发，底层实现在 `csrc/libtorch_stable/cache_kernels.cu`。

| 操作 | 类型 | 说明 |
|------|------|------|
| `reshape_and_cache` | custom CUDA | KV cache 写入——将 attention 输出转换为 block 格式存入 cache |
| `reshape_and_cache_flash` | custom CUDA | FlashAttention 兼容的 KV cache 写入 |
| `concat_and_cache_mla` | custom CUDA | MLA 模型的 KV cache 拼接+写入 |
| `concat_and_cache_mla_rope_fused` | custom CUDA | MLA KV cache + RoPE 融合 |
| `swap_blocks` | custom CUDA | Block 交换（prefix caching 场景） |
| `swap_blocks_batch` | custom CUDA | 批量 block 交换（CUDA 12.8+ 使用 `cuMemcpyBatchAsync`） |
| `convert_fp8` | custom CUDA | FP8 KV cache 格式转换 |
| `gather_and_maybe_dequant_cache` | custom CUDA | 从 cache 读取时收集+反量化 |
| `cp_gather_cache` | custom CUDA | 上下文并行 (Context Parallelism) 时的 gather |
| **Triton KV Cache 备选** | **Triton** | `triton_reshape_and_cache_flash.py` —— CUDA 内核不可用时的备选 |
| **Triton CPU Swap** | **Triton** | CPU KV cache block 交换的 Triton 实现 |

> **为什么 KV Cache 几乎全是 custom CUDA？**
> KV Cache 操作是推理中最高频的显存操作之一。每个 token 生成后都需要写入 KV Cache。手写 CUDA 能做：
> 1. **向量化写入** —— 利用 128-bit loads/stores 最大化显存带宽利用率
> 2. **批量化** —— `swap_blocks_batch` 将多次 memcpy 合并为一次 `cuMemcpyBatchAsync`
> 3. **融合** —— `concat_and_cache_mla_rope_fused` 把拼接+RoPE+写入合为一步

---

### 3.7 分布式通信

| 操作 | 算子类型 | 说明 |
|------|----------|------|
| **Custom AllReduce** | custom CUDA | `torch.ops._C_custom_ar.all_reduce` —— 绕过 NCCL，通过 NVLink/NVSwitch 直接 allreduce |
| **QuickReduce** | custom CUDA | `torch.ops._C_custom_ar.qr_all_reduce` —— 量化 allreduce，减少通信量 |
| **TP AllGather** | 外部 NCCL | `tensor_model_parallel_all_gather` |
| **TP AllReduce** | 外部 NCCL | `tensor_model_parallel_all_reduce`，优先 Custom AllReduce 替代 |
| **Fused MiniMax AllReduce+RMS** | custom CUDA | `minimax_allreduce_rms` —— 通信+归一化融合 |

> **Custom AllReduce 的存在意义**：
> 在单机多卡场景下，NCCL 的 `allreduce` 需要通过 PCIe/NVLink 多次传输。vLLM 的 Custom AllReduce 利用 NVSwitch 全互联拓扑，将 allreduce 加速 ~30-50%，这对 TP (Tensor Parallelism) 场景的延迟影响显著。

---

### 3.8 采样层 (Sampling)

| 操作 | 类型 | 说明 |
|------|------|------|
| **Top-K + Top-P** | **Triton** | `topk_topp_triton.py` —— 在 GPU 上执行 top-k/top-p 过滤 |
| **Repetition Penalty** | custom CUDA + torch 备选 | `torch.ops._C.apply_repetition_penalties_` (CUDA) / PyTorch fallback |
| **Sampler** | custom CUDA | `csrc/libtorch_stable/sampler.cu` |

> **采样为什么用 Triton？**
> Top-K/Top-P 在 GPU 上做比在 CPU 上做快（避免 GPU→CPU 的数据传输），但不需要 CUDA 级别的极致优化——Triton 的编程效率优势在这里比性能差异更重要。

---

### 3.9 融合算子

**全部 custom CUDA —— 将多个操作融合为一个 kernel 以减少显存读写**。

| 融合算子 | 融合的操作 | 说明 |
|----------|-----------|------|
| `fused_add_rms_norm` | 残差连接 + RMSNorm | 每个 Transformer Block 必调用，消除中间张量 |
| `rms_norm_dynamic_per_token_quant` | RMSNorm + INT8 动态量化 | 量化推理时的融合 |
| `fused_qk_norm_rope` | QK 归一化 + RoPE | 某些模型的 Q/K 归一化与位置编码融合 |
| `fused_minimax_m3_qknorm_rope_kv_insert` | QK-Norm + RoPE + KV Cache 写入 | MiniMax 模型三步融合 |
| `dsv3_fused_a_gemm` | DeepSeek V3 QKV 投影融合 | SM90+ 小 batch 优化 |
| `silu_and_mul_per_block_quant` | SiLU 激活 + Mul + Block 量化 | MoE 推理中常见的融合 |
| `merge_attn_states` | Prefix + Suffix attention 合并 | Cascade attention 场景 |
| `hadacore_transform` | Hadamard 变换 | 量化预处理 |

> **融合的意义**：
> 在 GPU 上，memory bandwidth 是瓶颈（不是 compute）。将 3 个 kernel 融合为 1 个：
> - 消除 2 次中间结果的显存写+读
> - 减少 2 次 kernel launch 开销
> - 典型收益：`fused_add_rms_norm` 相比分开写节省 ~40% 延迟

---

## 4. 三类算子的设计哲学

```
                      ┌─────────────────────────┐
                      │    vLLM 算子选择策略      │
                      └───────────┬─────────────┘
                                  │
                是否已有 PyTorch 原生支持且性能足够？
                      ╱                     ╲
                    是                       否
                     │                        │
                     ▼                        ▼
             ┌──────────────┐     是否需要跨 GPU 厂商支持？
             │  torch native │          ╱              ╲
             │  直接用！      │        需要             不需要
             └──────────────┘        │                │
                                     ▼                ▼
                              ┌──────────────┐  ┌──────────────┐
                              │   Triton      │  │ custom CUDA  │
                              │   优先使用！    │  │  极致性能！   │
                              └──────────────┘  └──────────────┘
                              但如果是...       但提供 Triton
                              memory-bound      备选路径给非
                              操作？→ CUDA       NVIDIA 平台
```

**三者关系**：

| | torch native | Triton | custom C++/CUDA |
|---|---|---|---|
| **开发成本** | 零（直接调用） | 低~中 | 高 |
| **性能上限** | 中（通用实现） | 高 | 最高 |
| **硬件可移植性** | 最高 | 高（支持 Triton 的 GPU 均可） | 低（需为每种平台适配） |
| **维护成本** | 零 | 低 | 高 |
| **典型使用场景** | 非瓶颈操作、fallback | attention、MoE、量化备选 | RMSNorm、KV Cache、量化主路径、融合算子 |

---

## 5. 代码位置总表

### torch 原生算子

| 算子/操作 | 代码位置 |
|-----------|----------|
| `F.embedding` | [vllm/model_executor/layers/vocab_parallel_embedding.py](vllm/model_executor/layers/vocab_parallel_embedding.py) |
| `F.linear` (无量化 fallback) | [vllm/model_executor/layers/utils.py:92](vllm/model_executor/layers/utils.py#L92) — `dispatch_unquantized_gemm()` |
| `F.layer_norm` | [vllm/model_executor/layers/layernorm.py](vllm/model_executor/layers/layernorm.py) — `LayerNorm` 类 |
| `F.silu`, `F.sigmoid` (RMSNormGated) | [vllm/model_executor/layers/layernorm.py](vllm/model_executor/layers/layernorm.py) — `RMSNormGated` 类 |
| `F.linear` (MoE fallback) | [vllm/model_executor/layers/fused_moe/experts/fallback.py](vllm/model_executor/layers/fused_moe/experts/fallback.py) |
| FlexAttention (torch native → Triton 编译) | [vllm/v1/attention/backends/flex_attention.py](vllm/v1/attention/backends/flex_attention.py) |

### Triton 内核

**Attention 相关：**

| 算子 | 代码位置 |
|------|----------|
| Triton Unified Attention | [vllm/v1/attention/ops/triton_unified_attention.py](vllm/v1/attention/ops/triton_unified_attention.py) |
| Triton Decode Attention | [vllm/v1/attention/ops/triton_decode_attention.py](vllm/v1/attention/ops/triton_decode_attention.py) |
| Triton Prefill Attention | [vllm/v1/attention/ops/triton_prefill_attention.py](vllm/v1/attention/ops/triton_prefill_attention.py) |
| Triton Attention Backend | [vllm/v1/attention/backends/triton_attn.py](vllm/v1/attention/backends/triton_attn.py) |
| Triton KV Cache 写入 | [vllm/v1/attention/ops/triton_reshape_and_cache_flash.py](vllm/v1/attention/ops/triton_reshape_and_cache_flash.py) |
| Triton Merge Attn States | [vllm/v1/attention/ops/triton_merge_attn_states.py](vllm/v1/attention/ops/triton_merge_attn_states.py) |
| Triton TurboQuant Store | [vllm/v1/attention/ops/triton_turboquant_store.py](vllm/v1/attention/ops/triton_turboquant_store.py) |
| Triton TurboQuant Decode | [vllm/v1/attention/ops/triton_turboquant_decode.py](vllm/v1/attention/ops/triton_turboquant_decode.py) |
| Triton FP8 MQA Logits | [vllm/v1/attention/ops/triton_fp8_mqa_logits.py](vllm/v1/attention/ops/triton_fp8_mqa_logits.py) |
| Triton Attention Helpers | [vllm/v1/attention/ops/triton_attention_helpers.py](vllm/v1/attention/ops/triton_attention_helpers.py) |

**MLA 相关：**

| 算子 | 代码位置 |
|------|----------|
| Triton MLA Backend | [vllm/v1/attention/backends/mla/triton_mla.py](vllm/v1/attention/backends/mla/triton_mla.py) |
| Aiter Triton MLA | [vllm/v1/attention/backends/mla/aiter_triton_mla.py](vllm/v1/attention/backends/mla/aiter_triton_mla.py) |
| TokenSpeed MLA | [vllm/v1/attention/backends/mla/tokenspeed_mla.py](vllm/v1/attention/backends/mla/tokenspeed_mla.py) |

**量化相关：**

| 算子 | 代码位置 |
|------|----------|
| Triton AWQ GEMM | [vllm/model_executor/layers/quantization/awq_triton.py](vllm/model_executor/layers/quantization/awq_triton.py) |
| Triton Scaled MM (Compressed-Tensors 备选) | [vllm/model_executor/layers/quantization/compressed_tensors/triton_scaled_mm.py](vllm/model_executor/layers/quantization/compressed_tensors/triton_scaled_mm.py) |
| Triton W4A16 | [vllm/model_executor/kernels/linear/mixed_precision/triton_w4a16.py](vllm/model_executor/kernels/linear/mixed_precision/triton_w4a16.py) |
| Triton Scaled MM (通用) | [vllm/model_executor/kernels/linear/scaled_mm/triton.py](vllm/model_executor/kernels/linear/scaled_mm/triton.py) |

**MoE 相关：**

| 算子 | 代码位置 |
|------|----------|
| Triton MoE Kernel (主入口) | [vllm/model_executor/layers/fused_moe/fused_moe.py](vllm/model_executor/layers/fused_moe/fused_moe.py) |
| Triton MoE Expert Wrapper | [vllm/model_executor/layers/fused_moe/experts/triton_moe.py](vllm/model_executor/layers/fused_moe/experts/triton_moe.py) |
| Triton + CUTLASS 混合 MoE | [vllm/model_executor/layers/fused_moe/experts/triton_cutlass_moe.py](vllm/model_executor/layers/fused_moe/experts/triton_cutlass_moe.py) |
| Triton + DeepGemm 混合 MoE | [vllm/model_executor/layers/fused_moe/experts/triton_deep_gemm_moe.py](vllm/model_executor/layers/fused_moe/experts/triton_deep_gemm_moe.py) |
| GPT OSS Triton MoE (GPU-poor) | [vllm/model_executor/layers/fused_moe/experts/gpt_oss_triton_kernels_moe.py](vllm/model_executor/layers/fused_moe/experts/gpt_oss_triton_kernels_moe.py) |
| Fused Batched Triton MoE | [vllm/model_executor/layers/fused_moe/experts/fused_batched_moe.py](vllm/model_executor/layers/fused_moe/experts/fused_batched_moe.py) |

**采样相关：**

| 算子 | 代码位置 |
|------|----------|
| Triton Top-K/Top-P 采样 | [vllm/v1/sample/ops/topk_topp_triton.py](vllm/v1/sample/ops/topk_topp_triton.py) |

### custom C++/CUDA 内核

**核心库入口：**

| 模块 | 代码位置 |
|------|----------|
| Python 端自定义 op 注册 | [vllm/_custom_ops.py](vllm/_custom_ops.py) |
| C++/CUDA 源码目录 | [csrc/](csrc/) — 所有手写 C++/CUDA 内核 |
| libtorch 稳定版内核 | [csrc/libtorch_stable/](csrc/libtorch_stable/) — 通过 `torch.ops._C.*` 调用 |

**KV Cache 操作：**

| 算子 | 代码位置 |
|------|----------|
| reshape_and_cache | [csrc/libtorch_stable/cache_kernels.cu](csrc/libtorch_stable/cache_kernels.cu) |
| reshape_and_cache_flash | [csrc/libtorch_stable/cache_kernels.cu](csrc/libtorch_stable/cache_kernels.cu) |
| concat_and_cache_mla | [csrc/libtorch_stable/cache_kernels.cu](csrc/libtorch_stable/cache_kernels.cu) |
| concat_and_cache_mla_rope_fused | [csrc/libtorch_stable/cache_kernels.cu](csrc/libtorch_stable/cache_kernels.cu) |
| swap_blocks | [csrc/libtorch_stable/cache_kernels.cu](csrc/libtorch_stable/cache_kernels.cu) |
| swap_blocks_batch | [csrc/libtorch_stable/cache_kernels.cu](csrc/libtorch_stable/cache_kernels.cu) |
| convert_fp8 | [csrc/libtorch_stable/cache_kernels.cu](csrc/libtorch_stable/cache_kernels.cu) |
| gather_and_maybe_dequant_cache | [csrc/libtorch_stable/cache_kernels.cu](csrc/libtorch_stable/cache_kernels.cu) |
| cp_gather_cache | [csrc/libtorch_stable/cache_kernels.cu](csrc/libtorch_stable/cache_kernels.cu) |
| indexer_k_quant_and_cache | [csrc/libtorch_stable/cache_kernels.cu](csrc/libtorch_stable/cache_kernels.cu) |
| Triton CPU KV Cache Swap | [vllm/v1/kv_offload/cpu/swap_blocks_triton.py](vllm/v1/kv_offload/cpu/swap_blocks_triton.py) |

**归一化操作：**

| 算子 | 代码位置 |
|------|----------|
| rms_norm | [csrc/libtorch_stable/layernorm_kernels.cu](csrc/libtorch_stable/layernorm_kernels.cu) |
| fused_add_rms_norm | [csrc/libtorch_stable/layernorm_kernels.cu](csrc/libtorch_stable/layernorm_kernels.cu) |
| rms_norm_dynamic_per_token_quant | [csrc/libtorch_stable/layernorm_kernels.cu](csrc/libtorch_stable/layernorm_kernels.cu) |
| rms_norm_per_block_quant | [csrc/libtorch_stable/layernorm_kernels.cu](csrc/libtorch_stable/layernorm_kernels.cu) |

**位置编码：**

| 算子 | 代码位置 |
|------|----------|
| rotary_embedding (RoPE) | [csrc/libtorch_stable/pos_encoding_kernels.cu](csrc/libtorch_stable/pos_encoding_kernels.cu) |

**融合算子：**

| 算子 | 代码位置 |
|------|----------|
| fused_qknorm_rope | [csrc/libtorch_stable/fused_qknorm_rope_kernel.cu](csrc/libtorch_stable/fused_qknorm_rope_kernel.cu) |
| fused_minimax_m3_qknorm_rope_kv_insert | [csrc/libtorch_stable/fused_qknorm_rope_kernel.cu](csrc/libtorch_stable/fused_qknorm_rope_kernel.cu) |
| dsv3_fused_a_gemm | [csrc/](csrc/) (quantization) |
| merge_attn_states | [csrc/](csrc/) (attention) |
| silu_and_mul_per_block_quant | [csrc/](csrc/) (activation quantization) |
| hadacore_transform | [csrc/](csrc/) (hadamard) |
| minimax_allreduce_rms | [csrc/libtorch_stable/custom_all_reduce.cu](csrc/libtorch_stable/custom_all_reduce.cu) |

**量化 GEMM：**

| 算子 | 代码位置 |
|------|----------|
| FP8 CUTLASS scaled_mm | [csrc/quantization/cutlass_wrapper/](csrc/quantization/cutlass_wrapper/) — CUTLASS 封装 |
| AWQ gemm | [csrc/quantization/awq/](csrc/quantization/awq/) |
| GPTQ gemm | [csrc/quantization/gptq/](csrc/quantization/gptq/) |
| Marlin gemm (INT4/FP8) | [csrc/quantization/marlin/](csrc/quantization/marlin/) |
| Machete mm | [csrc/quantization/machete/](csrc/quantization/machete/) |
| CUTLASS W4A8 mm | [csrc/quantization/cutlass_w4a8/](csrc/quantization/cutlass_w4a8/) |
| CUTLASS FP4 scaled_mm | [csrc/quantization/fp4/](csrc/quantization/fp4/) |
| Qutlass MXFP4 matmul | [csrc/quantization/qutlass/xp_utils.cu](csrc/quantization/qutlass/xp_utils.cu) |
| FP8 量化 (static/dynamic) | [csrc/quantization/fp8/](csrc/quantization/fp8/) |
| Int8 量化 | [csrc/quantization/int8/](csrc/quantization/int8/) |
| CPU OneDNN 量化 | [csrc/cpu/](csrc/cpu/) |
| CPU FP8 GEMM | [csrc/cpu/fp8/](csrc/cpu/fp8/) |
| CPU INT4 GEMM | [csrc/cpu/int4/](csrc/cpu/int4/) |

**MoE 操作：**

| 算子 | 代码位置 |
|------|----------|
| CUTLASS MoE GEMM | [csrc/quantization/moe/cutlass_moe.cu](csrc/quantization/moe/cutlass_moe.cu) |
| Marlin MoE GEMM | [csrc/quantization/moe/marlin_moe.cu](csrc/quantization/moe/marlin_moe.cu) |
| WNA16 MoE GEMM | [csrc/quantization/moe/wna16_moe.cu](csrc/quantization/moe/wna16_moe.cu) |
| MoE Router (align/softmax/sum) | [csrc/quantization/moe/moe_ops.cu](csrc/quantization/moe/moe_ops.cu) |
| DeepSeek V3 Router GEMM | [csrc/quantization/moe/dsv3_router.cu](csrc/quantization/moe/dsv3_router.cu) |
| CPU MoE | [csrc/cpu/moe/](csrc/cpu/moe/) |

**Mamba / Selective Scan：**

| 算子 | 代码位置 |
|------|----------|
| selective_scan_fwd | [csrc/libtorch_stable/mamba/selective_scan_fwd.cu](csrc/libtorch_stable/mamba/selective_scan_fwd.cu) |
| causal_conv1d (CPU) | [csrc/cpu/mamba/](csrc/cpu/mamba/) |
| chunk_gated_delta_rule (CPU) | [csrc/cpu/linear_attention/](csrc/cpu/linear_attention/) |

**分布式通信：**

| 算子 | 代码位置 |
|------|----------|
| Custom AllReduce | [csrc/libtorch_stable/custom_all_reduce.cu](csrc/libtorch_stable/custom_all_reduce.cu) + [csrc/custom_all_reduce.cuh](csrc/custom_all_reduce.cuh) |
| QuickReduce | [csrc/custom_quickreduce.cu](csrc/custom_quickreduce.cu) + [csrc/quickreduce/](csrc/quickreduce/) |

**采样：**

| 算子 | 代码位置 |
|------|----------|
| Repetition Penalty | [csrc/libtorch_stable/sampler.cu](csrc/libtorch_stable/sampler.cu) |
| Cooperative Top-K | [csrc/libtorch_stable/cooperative_topk.cu](csrc/libtorch_stable/cooperative_topk.cu) |

---

> **参考**
> - Attention 后端注册与选择: [vllm/v1/attention/backends/registry.py](vllm/v1/attention/backends/registry.py)
> - 量化方法接口: [vllm/model_executor/layers/quantization/](vllm/model_executor/layers/quantization/)
> - 线性层分发逻辑: [vllm/model_executor/layers/utils.py](vllm/model_executor/layers/utils.py)
> - 插件体系与算子注册关系: [tutorials/plugin_mechanism.md](tutorials/plugin_mechanism.md)
