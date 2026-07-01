# vLLM 厂商适配指南

> 本文档系统梳理了将 vLLM 移植到不同 GPU 厂商（AMD ROCm、Intel XPU、CPU 等）时，**需要修改/适配的所有模块**，以及各模块的工作量和对性能的影响程度。

---

## 目录

1. [总览：适配全景图](#1-总览适配全景图)
2. [1. Platform 抽象层](#2-platform-抽象层)
3. [2. C++/CUDA 扩展 (csrc/)](#3-ccuda-扩展-csrc)
4. [3. Custom Ops](#4-custom-ops)
5. [4. Attention Backends](#5-attention-backends)
6. [5. Device Allocator](#6-device-allocator)
7. [6. 分布式通信](#7-分布式通信)
8. [7. Model Runner](#8-model-runner)
9. [8. 量化方案](#9-量化方案)
10. [9. Fused MoE Kernel](#10-fused-moe-kernel)
11. [10. IR Kernels](#11-ir-kernels)
12. [适配工作量评估](#12-适配工作量评估)
13. [最精简移植路径](#13-最精简移植路径)

---

## 1. 总览：适配全景图

```
┌─────────────────────────────────────────────────────────────────┐
│                      vLLM 厂商适配全景                           │
│                                                                  │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐          │
│  │   NVIDIA     │  │   AMD ROCm   │  │  Intel XPU   │   ...    │
│  │   (基线)      │  │   (HIP)      │  │   (SYCL)     │          │
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘          │
│         │                 │                 │                   │
│  ┌──────┴─────────────────┴─────────────────┴───────────────┐  │
│  │                   Platform 抽象层                         │  │
│  │   platforms/cuda.py  platforms/rocm.py  platforms/xpu.py │  │
│  └──────────────────────────────────────────────────────────┘  │
│         │                 │                 │                   │
│  ┌──────┴─────────────────┴─────────────────┴───────────────┐  │
│  │                      适配模块                             │  │
│  │                                                          │  │
│  │  ┌─────────┐ ┌──────────┐ ┌───────────┐ ┌────────────┐  │  │
│  │  │  C++    │ │ Custom   │ │ Attention │ │ Distributed│  │  │
│  │  │扩展(csrc)│ │   Ops    │ │ Backends  │ │   Comm     │  │  │
│  │  └─────────┘ └──────────┘ └───────────┘ └────────────┘  │  │
│  │                                                          │  │
│  │  ┌─────────┐ ┌──────────┐ ┌───────────┐ ┌────────────┐  │  │
│  │  │ Device  │ │  Model   │ │Quantization│ │ Fused MoE  │  │  │
│  │  │Allocator│ │  Runner  │ │            │ │            │  │  │
│  │  └─────────┘ └──────────┘ └───────────┘ └────────────┘  │  │
│  └──────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
```

vLLM 当前已支持的平台及对应的 `PlatformEnum`：

| 平台 | Platform 类 | 代码位置 |
|------|------------|---------|
| NVIDIA CUDA | `CudaPlatform` | [platforms/cuda.py](vllm/platforms/cuda.py) |
| AMD ROCm | `RocmPlatform` | [platforms/rocm.py](vllm/platforms/rocm.py) |
| Intel XPU | `XPUPlatform` | [platforms/xpu.py](vllm/platforms/xpu.py) |
| Google TPU | `TpuPlatform` | [platforms/tpu.py](vllm/platforms/tpu.py) |
| CPU | `CpuPlatform` | [platforms/cpu.py](vllm/platforms/cpu.py) |
| AMD Zen CPU | `ZenCpuPlatform` | [platforms/zen_cpu.py](vllm/platforms/zen_cpu.py) |

---

## 2. Platform 抽象层

> 文件: [vllm/platforms/](vllm/platforms/) — 核心接口在 [interface.py](vllm/platforms/interface.py)
>
> 📖 **通过插件机制注册 OOT 平台**，详见 [plugin_mechanism.md §3.1](plugin_mechanism.md#31-platform-plugins--平台插件)

### 2.1 职责

Platform 类是**适配的总入口**。每个厂商需要实现 `Platform` 子类，提供以下关键属性：

```python
# interface.py:134-260
class Platform:
    _enum: PlatformEnum           # 平台枚举值
    device_name: str               # 设备名，如 "cuda", "rocm", "xpu"
    device_type: str               # PyTorch device type
    dispatch_key: str              # PyTorch dispatch key (kernel 分发用)
    dist_backend: str              # 分布式通信后端，如 "nccl", "ccl", "gloo"
    ray_device_key: str            # Ray 设备标识
    device_control_env_var: str    # 可见设备环境变量，如 "CUDA_VISIBLE_DEVICES"
    simple_compile_backend: str    # torch.compile 后端，默认 "inductor"

    supported_quantization: list[str]     # 支持的量化方案列表
    supported_dtypes: list[torch.dtype]   # 支持的 dtype (第一个为默认)
```

### 2.2 需实现的关键方法

```python
# 平台身份判断
def is_cuda(self) -> bool     # 是否为 NVIDIA CUDA
def is_rocm(self) -> bool     # 是否为 AMD ROCm
def is_xpu(self) -> bool      # 是否为 Intel XPU
def is_cuda_alike(self) -> bool  # CUDA 或 ROCm → True
def is_sleep_mode_available(self) -> bool  # 是否支持 sleep mode (显存休眠)

# 设备管理
def device_id_to_physical_device_id(cls, device_id: int)  # 逻辑设备 → 物理设备映射
def device_control_id_to_physical_device_id(cls, device_id: str)  # 环境变量设备ID解析

# IR Kernels (新架构)
def import_ir_kernels(cls) -> None  # 导入平台专用 IR kernel 注册
```

### 2.3 工作量

- **难度**: ⭐⭐ (中等)
- **工作量**: 1-2 天
- **性能影响**: ⭐ (小) — 主要是配置正确性，不直接影响计算性能

### 2.4 示例：ROCm 平台

```python
# platforms/rocm.py
class RocmPlatform(Platform):
    _enum = PlatformEnum.ROCM
    device_name = "rocm"
    device_type = "cuda"          # ROCm 复用 CUDA 的 PyTorch device type
    dispatch_key = "CUDA"         # 同样复用 CUDA dispatch key
    dist_backend = "nccl"         # ROCm 使用 RCCL (兼容 NCCL API)
    device_control_env_var = "ROCR_VISIBLE_DEVICES"
    supported_quantization = [
        "awq", "gptq", "fp8", "compressed_tensors", ...
    ]
```

---

## 3. C++/CUDA 扩展 (csrc/)

> 目录: [csrc/](csrc/)

### 3.1 职责

包含所有 **C++/CUDA kernel** 的源码，通过 PyTorch C++ 扩展机制编译为 `vllm._C` 模块。这是**工作量最大、对性能影响最大**的适配区。

### 3.2 目录结构

```
csrc/
├── attention/              ← PagedAttention CUDA kernel 实现
│   └── paged_attention.cu  ← ★ vLLM 最核心的 kernel
│
├── quantization/           ← 量化相关 kernel
│   ├── awq/                ← AWQ 量化 kernel
│   ├── gptq/               ← GPTQ 量化 kernel
│   ├── fp8/                ← FP8 量化 kernel
│   └── mxfp4/              ← MXFP4 量化 kernel
│
├── moe/                    ← MoE kernel
│   ├── moe_align_kernel.cu ← ★ MoE token 对齐 kernel
│   └── fused_moe/          ← Fused MoE kernel
│
├── core/                   ← 核心辅助 kernel
├── cache.h                 ← KV Cache 内存管理
├── custom_all_reduce.cuh   ← ★ 自定义 AllReduce kernel
│
├── rocm/                   ← ★★★ ROCm 专用 HIP 代码
│   ├── attention/          ← ROCm attention kernel 移植
│   └── ...
│
├── cpu/                    ← ★★★ CPU 专用实现
│
├── torch_bindings.cpp      ← PyTorch Python 绑定注册
├── ops.h                   ← 所有 kernel 的函数声明
└── cumem_allocator.cpp     ← NVIDIA CuMem 内存分配器
```

### 3.3 厂商需要做的事

| 迁移路径 | 具体工作 |
|---------|---------|
| **NVIDIA → AMD (ROCm)** | 将 CUDA kernel 移植为 HIP（AMD 的 CUDA 等价物）。vLLM 已完成大部分移植在 `csrc/rocm/` 下 |
| **NVIDIA → Intel (XPU)** | 将 CUDA kernel 移植为 SYCL |
| **NVIDIA → CPU** | 用纯 C++ 实现等价逻辑（无 GPU 并行） |

### 3.4 编译产物

不同厂商加载不同的编译扩展：
```python
import vllm._C                # NVIDIA CUDA 扩展
import vllm._rocm_C           # AMD ROCm 扩展
import vllm._C_stable_libtorch  # 稳定 libtorch 版本
```

### 3.5 工作量

- **难度**: ⭐⭐⭐⭐⭐ (最高)
- **工作量**: 数周到数月
- **性能影响**: ⭐⭐⭐⭐⭐ (最高)

---

## 4. Custom Ops

> 文件: [vllm/_custom_ops.py](vllm/_custom_ops.py)

### 4.1 职责

定义所有 vLLM 依赖的 **底层 kernel ops** 的 Python 接口。内部按平台分发实现。

### 4.2 核心 Kernel 列表

#### PagedAttention（★ 最核心）

```python
# _custom_ops.py:114-252
def paged_attention_v1(
    out: torch.Tensor,
    query: torch.Tensor,
    key_cache: torch.Tensor,         # KV Cache 中的 K
    value_cache: torch.Tensor,       # KV Cache 中的 V
    num_kv_heads: int,
    scale: float,
    block_tables: torch.Tensor,      # ★ PagedAttention 核心：block table
    seq_lens: torch.Tensor,
    block_size: int,                 # block 大小
    max_seq_len: int,
    alibi_slopes: torch.Tensor | None,
    kv_cache_dtype: str,
    k_scale: torch.Tensor | None,
    v_scale: torch.Tensor | None,
    ...
) -> None:
    """PagedAttention V1 — vLLM 最核心的 attention kernel"""

def paged_attention_v2(...) -> None:
    """PagedAttention V2 — 支持 ALiBi、多 query 等"""

def paged_attention_rocm(...) -> None:
    """ROCm 专用 PagedAttention — 使用 HIP kernel"""
```

#### 位置编码

```python
# _custom_ops.py:289-336
def rotary_embedding(
    positions: torch.Tensor,          # 位置索引
    query: torch.Tensor,              # Q 张量
    key: torch.Tensor,                # K 张量
    head_size: int,
    cos_sin_cache: torch.Tensor,      # 预计算的 cos/sin 缓存
    is_neox: bool,                    # NeoX 风格的 RoPE
) -> None:
    """RoPE 位置编码 — 必须支持 GPU kernel 实现"""
```

#### Normalization

```python
# _custom_ops.py:317-336
def rms_norm(out: torch.Tensor, input: torch.Tensor, weight: torch.Tensor, epsilon: float) -> None:
    """RMS Normalization"""

def fused_add_rms_norm(input: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, epsilon: float) -> None:
    """融合 Add + RMS Norm — 减少显存带宽"""
```

#### 量化 kernel

```python
# _custom_ops.py:418-548
def rms_norm_dynamic_per_token_quant(...) -> None:
    """RMS Norm + 动态 per-token 量化 (用于 FP8 推理)"""

def rms_norm_per_block_quant(...) -> None:
    """RMS Norm + per-block 量化"""

def awq_dequantize(qweight, scales, qzeros, ...) -> torch.Tensor:
    """AWQ 反量化"""

def awq_gemm(a, qweight, scales, qzeros, ...) -> torch.Tensor:
    """AWQ GEMM — FP16/INT4 混合精度矩阵乘"""

def gptq_gemm(a, qweight, qzeros, ...) -> torch.Tensor:
    """GPTQ GEMM"""

def gptq_gemm_rdna3(...) -> torch.Tensor:
    """★ AMD RDNA3 专用 GPTQ kernel"""
```

#### 惩罚 kernel

```python
# _custom_ops.py:366-393
def apply_repetition_penalties_cuda(logits, prompt_mask, output_mask, penalty) -> None:
    """CUDA 实现的重复惩罚 — GPU kernel 版本"""

def apply_repetition_penalties_torch(logits, prompt_mask, output_mask, penalty) -> None:
    """★ 纯 PyTorch 回退 — 任何厂商可以直接用这个（性能较差但功能正确）"""
```

### 4.3 厂商需要做的事

- **最优路径**: 每个厂商为上述 kernel 实现自己的 GPU kernel
- **回退路径**: vLLM 提供了部分 kernel 的纯 PyTorch 回退（名称带 `_torch` 后缀），功能正确但比 GPU kernel 慢数倍
- **分发机制**: 在 op 内部通过 `current_platform.is_cuda()` / `is_rocm()` 等判断选择实现

### 4.4 工作量

- **难度**: ⭐⭐⭐⭐⭐ (最高)
- **工作量**: 数周到数月（取决于需要支持多少 kernel）
- **性能影响**: ⭐⭐⭐⭐⭐ (最高) — PagedAttention kernel 的性能直接决定推理速度

---

## 5. Attention Backends

> 目录: [vllm/v1/attention/backends/](vllm/v1/attention/backends/) — 注册表在 [registry.py](vllm/v1/attention/backends/registry.py)

### 5.1 职责

Attention Backend 封装了**实际执行 attention 计算的逻辑**。每个 backend 需要实现：
- `AttentionBackend` — 返回 attention 计算函数和 metadata builder
- `AttentionMetadata` — 传递给 kernel 的运行时参数
- `AttentionMetadataBuilder` — 从输入构建 metadata

### 5.2 现有 Backend 分类

#### 通用/NVIDIA Backend

```python
# registry.py:44-51
FLASH_ATTN         ← ★ FlashAttention-2/3 (NVIDIA 默认)
FLASH_ATTN_DIFFKV  ← FlashAttention + differential KV cache
FLASHINFER         ← ★ FlashInfer (更好的可变长度支持)
TRITON_ATTN        ← Triton 实现 (★ 跨平台，性能因平台而异)
TRITON_ATTN_DIFFKV ← Triton + differential KV
FLEX_ATTENTION     ← PyTorch FlexAttention (实验性，★ 跨平台)
TORCH_SDPA         ← PyTorch 原生 SDPA (仅 ViT encoder 用)
```

#### ROCm (AMD) 专用

```python
# registry.py:52-62
ROCM_ATTN              ← ★ AMD 原生 attention (composable_kernel)
ROCM_AITER_FA          ← ★ AMD AITER FlashAttention
ROCM_AITER_MLA         ← AMD DeepSeek MLA 实现
ROCM_AITER_TRITON_MLA  ← AMD Triton MLA
ROCM_AITER_MLA_SPARSE  ← AMD DeepSeek V3 稀疏 MLA
```

#### XPU (Intel) 专用

```python
# registry.py:63
XPU_MLA_SPARSE  ← Intel DeepSeek V3 稀疏 MLA
```

#### MLA Backend（DeepSeek V2/V3 低秩 attention）

```python
# registry.py:80-100
TRITON_MLA / CUTLASS_MLA / FLASHMLA / FLASHMLA_SPARSE
FLASHINFER_MLA / TOKENSPEED_MLA
FLASH_ATTN_MLA / FLASH_ATTN_MLA_SPARSE
```

### 5.3 Backend 选择机制

```python
# vllm/v1/attention/selector.py 根据以下因素选择 backend:
# 1. current_platform (CUDA/ROCM/XPU/CPU...)
# 2. 模型 attention 类型 (full attention, sliding window, MLA...)
# 3. 用户指定 (VLLM_ATTENTION_BACKEND 环境变量)
```

### 5.4 厂商需要做的事

- **最优路径**: 基于厂商 SDK 实现高性能 attention kernel（如 AMD 的 composable_kernel / AITER）
- **次优路径**: 使用 Triton 实现 — 跨平台但需要调优
- **回退路径**: 使用 PyTorch FlexAttention 或 SDPA — 功能完整但性能差

### 5.5 工作量

- **难度**: ⭐⭐⭐⭐ (高)
- **工作量**: 2-4 周
- **性能影响**: ⭐⭐⭐⭐⭐ (最高) — attention 是 transformer 的瓶颈

---

## 6. Device Allocator

> 目录: [vllm/device_allocator/](vllm/device_allocator/)

### 6.1 职责

GPU 内存分配器，用于管理 GPU 显存池（特别是 KV Cache + 模型权重）。

### 6.2 现有实现

| 文件 | 平台 | 说明 |
|------|------|------|
| [cumem.py](vllm/device_allocator/cumem.py) | NVIDIA | 基于 CUDA Virtual Memory Management API |
| [xpumem.py](vllm/device_allocator/xpumem.py) | Intel XPU | Intel XPU 内存分配 |

### 6.3 厂商需要做的事

- 如果厂商有类似 `cuMem` 的虚拟内存管理 API → 实现专用 allocator
- 如果只有标准 PyTorch allocator → 直接使用默认（无额外工作，但 sleep mode 等高级特性不可用）

### 6.4 工作量

- **难度**: ⭐⭐⭐ (中)
- **工作量**: 1-2 周（如果有对应的内存管理 API）
- **性能影响**: ⭐⭐⭐ (中) — 主要影响内存碎片和 sleep/wake mode

---

## 7. 分布式通信

> 目录: [vllm/distributed/device_communicators/](vllm/distributed/device_communicators/)

### 7.1 职责

多 GPU 之间的通信（Tensor Parallel、Pipeline Parallel、Data Parallel）。

### 7.2 现有实现

#### 厂商通信后端

```python
# device_communicators/
cuda_communicator.py        ← NVIDIA: NCCL
xpu_communicator.py         ← Intel: oneCCL
cpu_communicator.py         ← CPU: gloo
pynccl.py / pynccl_wrapper.py  ← NCCL 的 Python 封装层
ray_communicator.py         ← Ray 分布式通信
```

#### Custom AllReduce（★ 性能关键）

```python
# ★ vLLM 在单机多卡时不使用 NCCL AllReduce，
# 而是通过 GPU P2P + 共享内存实现更快的 AllReduce
custom_all_reduce.py         ← CUDA 实现
quick_all_reduce.py          ← QuickReduce 变体
flashinfer_all_reduce.py     ← FlashInfer 实现
custom_quickreduce.cu        ← CUDA kernel
all2all.py                   ← All-to-All (MoE 专家并行)
```

### 7.3 厂商需要做的事

| 具体项 | 工作量 |
|--------|--------|
| 标准化通信后端 | 直接用厂商的 NCCL 等价物（RCCL/CCL）→ 基本免费 |
| **Custom AllReduce** | ★ 必须为每种 GPU 架构重新实现 — 这是关键性能优化 |
| All-to-All (MoE) | 按需实现 |

### 7.4 分布式初始化

```python
# distributed/parallel_state.py — 初始化 TP/PP/DP 通信组
def init_distributed_environment(...):
    world_size = parallel_config.world_size
    torch.distributed.init_process_group(
        backend=current_platform.dist_backend,  # "nccl", "ccl", "gloo"
        ...
    )
```

### 7.5 工作量

- **难度**: ⭐⭐⭐⭐ (高)
- **工作量**: 2-4 周（重点在 custom_all_reduce）
- **性能影响**: ⭐⭐⭐⭐ (高) — TP 场景下 all_reduce 严重制约性能

---

## 8. Model Runner

> 目录: [vllm/v1/worker/](vllm/v1/worker/)

### 8.1 职责

模型运行器 — 准备输入、执行模型前向、管理 CUDA Graph。

### 8.2 现有文件

```
gpu_model_runner.py    ← GPU 通用（包含 NVIDIA + ROCm 分支）
gpu_worker.py          ← GPU Worker
cpu_model_runner.py    ← ★ CPU 专用 (独立实现)
cpu_worker.py          ← ★ CPU Worker
xpu_model_runner.py    ← ★ Intel XPU 专用
xpu_worker.py          ← ★ Intel XPU Worker
```

### 8.3 GPU Model Runner 中的厂商分支

GPU Model Runner 虽名为通用，但通过 `current_platform.is_rocm()` 做分支：

```python
# gpu_model_runner.py (简化逻辑)
if current_platform.is_rocm():
    # ROCm HIP Graph 不同于 CUDA Graph
    ...
elif current_platform.is_cuda():
    # 标准 CUDA Graph
    ...
```

### 8.4 关键差异点

| 差异项 | NVIDIA | AMD ROCm | Intel XPU |
|--------|--------|---------|-----------|
| **Graph Capture** | CUDA Graph | HIP Graph | 需独立开发 |
| **Graph Pool** | `torch.cuda.graph_pool_handle()` | `current_platform.graph_pool_handle()` | 厂商 API |
| **Memory Profiling** | `torch.cuda.mem_get_info()` | `amdsmi_*` 系列 API | 厂商 API |
| **Device API** | `torch.cuda.*` | `torch.cuda.*` (兼容层) | `torch.xpu.*` |
| **Async Stream** | `torch.cuda.Stream()` | `torch.cuda.Stream()` | `torch.xpu.Stream()` |

### 8.5 CPU Model Runner 的特殊性

CPU Model Runner ([cpu_model_runner.py](vllm/v1/worker/cpu_model_runner.py)) 是**完全独立的实现**，因为：
- 没有 CUDA/HIP Graph
- 没有 kernel launch
- KV Cache 在 CPU 内存上（`pin_memory` 等优化不同）
- 不需要 GPU 内存 profiling

### 8.6 工作量

- **难度**: ⭐⭐⭐ (中)
- **工作量**: 3-5 天（如果基于已有 GPU runner 修改）
- **性能影响**: ⭐⭐ (小) — 主要影响 Graph Capture 的正确性，而非计算本身

---

## 9. 量化方案

> 目录: [vllm/model_executor/layers/quantization/](vllm/model_executor/layers/quantization/)

### 9.1 职责

支持的量化推理方案（AWQ、GPTQ、FP8 等），每种方案可能有厂商专用的 kernel 实现。

### 9.2 现有量化方案分类

#### NVIDIA 专用（依赖 CUDA kernel）

```
fp8.py                  ← FP8 量化 (CUTLASS)
fbgemm_fp8.py           ← FBGEMM FP8 (Meta 的量化库)
modelopt.py             ← NVIDIA ModelOpt (TensorRT 生态)
```

#### AMD 专用

```
quark/                  ← AMD Quark 量化工具链
turboquant/             ← AMD TurboQuant
quik/                   ← AMD Quik
```

#### 跨平台（纯 PyTorch/Triton 实现）

```
awq_triton.py           ← Triton AWQ — 任何支持 Triton 的平台都能用
compressed_tensors/     ← 压缩张量框架 (支持多种压缩格式)
bitsandbytes.py         ← bitsandbytes (支持 CUDA 和部分其他平台)
```

### 9.3 厂商需要做的事

- 如果量化方案使用纯 PyTorch → 基本免费
- 如果量化方案需要 GPU kernel（AWQ GPTQ FP8 MoE 等）→ 需要移植或提供替代
- `Platform.supported_quantization` 列表决定哪些量化方案可被选择

### 9.4 工作量

- **难度**: ⭐⭐⭐ (中)
- **工作量**: 按需实现（每个量化方案 1-2 周）
- **性能影响**: ⭐⭐⭐ (中) — 量化是部署刚需

---

## 10. Fused MoE Kernel

> 目录: [vllm/model_executor/layers/fused_moe/](vllm/model_executor/layers/fused_moe/)

### 10.1 职责

MoE (Mixture of Experts) 模型的融合 kernel：

```
fused_moe.py                    ← ★ 通用 Fused MoE
cpu_fused_moe.py                ← CPU 专用
moe_align_block_size.py         ← ★ CUDA kernel (token 对齐)
deep_gemm_utils.py              ← DeepSeek FP8 GEMM (NVIDIA 专用)
moe_permute_unpermute.py        ← Token dispatch/combine
topk_weight_and_reduce.py       ← TopK + weight 规约
```

### 10.2 厂商需要做的事

- 通用模型（LLaMA、Qwen）：**不需要**
- MoE 模型（Mixtral、DeepSeek）：需要移植 `moe_align_block_size` kernel 和 `fused_moe` kernel

### 10.3 工作量

- **难度**: ⭐⭐⭐⭐ (高，如果有 MoE kernel)
- **工作量**: 2-4 周（仅 MoE 模型需要）
- **性能影响**: ⭐⭐⭐⭐ (MoE 场景下高)

---

## 11. IR Kernels

> 目录: [vllm/kernels/](vllm/kernels/)

### 11.1 职责

vLLM 的新 IR（中间表示）kernel 系统。`Platform.import_ir_kernels()` 用于加载平台专用的 IR kernel 注册：

```python
# interface.py:255-261
class Platform:
    def import_ir_kernels(cls) -> None:
        """OOT 平台应覆写此方法导入自己的 kernel 模块"""
        import vllm.kernels  # 默认导入 NVIDIA kernel
```

### 11.2 厂商需要做的事

如果平台有定制 kernel → 覆写 `import_ir_kernels()` 导入自己的注册模块。

### 11.3 工作量

- **难度**: ⭐⭐⭐ (中)
- **工作量**: 按需实现
- **性能影响**: ⭐⭐⭐ (中)

---

## 12. 适配工作量评估

```
                    难度      工作量      性能影响    必选/可选
                    ────      ────       ───────    ────────
CSRC 扩展           ★★★★★    数周-数月    ★★★★★      必选
Custom Ops          ★★★★★    数周-数月    ★★★★★      必选
Attention Backend   ★★★★      2-4周       ★★★★★      必选
Distributed Comm    ★★★★      2-4周       ★★★★        必选(多卡)
Fused MoE           ★★★★      2-4周       ★★★★        按需(MoE)
Quantization        ★★★       按需        ★★★         按需
Device Allocator    ★★★       1-2周       ★★★         可选
Platform 类         ★★        1-2天       ★           必选
Model Runner 分支   ★★★       3-5天       ★★          可选
IR Kernels          ★★★       按需        ★★★         可选
```

## 13. 最精简移植路径

如果厂商的 PyTorch 已经适配好（即 `torch.<vendor>.` API 可用），最小移植步骤：

### 第一阶段：跑通功能（2-4 周）

```
1. 实现 Platform 子类
   └─ 文件: vllm/platforms/<vendor>.py
   └─ 设置 device_name, device_type, dist_backend, supported_quantization...

2. 提供 Attention Backend
   └─ 优先用 TRITON_ATTN (跨平台)
   └─ 或 FLEX_ATTENTION (PyTorch 2.0+)
   └─ 文件: vllm/v1/attention/backends/<vendor>_attn.py

3. Custom Ops 使用 PyTorch 回退
   └─ paged_attention → 先用纯 PyTorch 实现 (正确但慢)
   └─ rms_norm → 用 torch 原生操作
   └─ 量化 kernel → 用 awq_triton.py (Triton 实现)

4. 分布式通信
   └─ 单卡: 不需要
   └─ 多卡: 使用标准 NCCL 等价物 (RCCL/CCL/gloo)
   └─ custom_all_reduce: 先回退到标准 all_reduce
```

### 第二阶段：性能优化（2-4 月）

```
5. 移植 PagedAttention kernel
   └─ NVIDIA CUDA → Vendor GPU kernel language
   └─ 这是性能差距最大的单一 kernel

6. 移植 quantization kernel
   └─ AWQ/GPTQ/FP8 等常用量化方案的 GPU kernel

7. 实现 custom_all_reduce
   └─ 基于厂商的 GPU P2P + 共享内存机制

8. Attention backend 专用优化
   └─ 如果 FlashAttention 有厂商版本 → 使用
   └─ 调优 Triton 实现的 block size 和并行策略
```

### 参考实现

| 厂商 | Platform 文件 | 参考价值 |
|------|-------------|---------|
| **AMD ROCm** | [platforms/rocm.py](vllm/platforms/rocm.py) | ★★★ 最佳参考（最完整） |
| **Intel XPU** | [platforms/xpu.py](vllm/platforms/xpu.py) | ★★ 较完整 |
| **CPU** | [platforms/cpu.py](vllm/platforms/cpu.py) | ★ 特殊（无 GPU） |
