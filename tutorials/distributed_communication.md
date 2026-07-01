# vLLM 分布式通信机制详解

> 本文档深入解析 vLLM 在一次前向推理过程中涉及的多卡 / 多节点通信，以及不同芯片厂商如何适配通信后端。

---

## 目录

1. [通信全景图](#1-通信全景图)
2. [一次 Forward Pass 的通信时序](#2-一次-forward-pass-的通信时序)
3. [通信架构三层抽象](#3-通信架构三层抽象)
4. [各通信点详解](#4-各通信点详解)
   - [4.1 Embedding All-Reduce](#41-embedding-all-reduce)
   - [4.2 Attention O 投影 All-Reduce](#42-attention-o-投影-all-reduce)
   - [4.3 FFN Down 投影 All-Reduce](#43-ffn-down-投影-all-reduce)
   - [4.4 LM Head All-Gather](#44-lm-head-all-gather)
   - [4.5 MoE 通信](#45-moe-通信)
5. [DeviceCommunicator：通信的硬件适配层](#5-devicecommunicator通信的硬件适配层)
   - [5.1 CudaCommunicator 的优先级链](#51-cudacommunicator-的优先级链)
   - [5.2 Custom AllReduce 原理](#52-custom-allreduce-原理)
   - [5.3 各平台通信器对比](#53-各平台通信器对比)
6. [厂商适配指南](#6-厂商适配指南)
   - [6.1 必须实现的 Platform 方法](#61-必须实现的-platform-方法)
   - [6.2 必须实现的 DeviceCommunicator 子类](#62-必须实现的-devicecommunicator-子类)
   - [6.3 适配清单](#63-适配清单)
7. [代码位置总表](#7-代码位置总表)

---

## 1. 通信全景图

开启了 TP（Tensor Parallelism，张量并行）后，每一层的权重被切分到多张 GPU 上。要让最终计算结果正确，必须在特定位置插入**集体通信**（collective communication）。

```
┌──────────────────────────────────────────────────────────────┐
│                      一次 Forward Pass                        │
│                                                               │
│   Embedding ─── [all-reduce] ──────────────────────────────  │
│                                                               │
│   ┌─ Transformer Block × N ───────────────────────────────┐  │
│   │                                                        │  │
│   │  RMSNorm                                               │  │
│   │    └── [all-reduce]  (部分模型，计算全局方差)             │  │
│   │                                                        │  │
│   │  QKV 投影 (ColumnParallel)                              │  │
│   │    └── 无通信 (输出保持分片)                             │  │
│   │                                                        │  │
│   │  Attention                                              │  │
│   │    └── 无通信 (每个 rank 独立算自己那份 head)            │  │
│   │                                                        │  │
│   │  O 投影 (RowParallel)                                   │  │
│   │    └── [all-reduce] ◀── 每层必有的通信                   │  │
│   │                                                        │  │
│   │  Gate/Up 投影 (ColumnParallel)                          │  │
│   │    └── 无通信 (输出保持分片)                             │  │
│   │                                                        │  │
│   │  Activation (SiLU, GeLU...)                             │  │
│   │    └── 无通信                                            │  │
│   │                                                        │  │
│   │  Down 投影 (RowParallel)                                │  │
│   │    └── [all-reduce] ◀── 每层必有的通信                   │  │
│   │                                                        │  │
│   │  ┌─ MoE (如适用) ──────────────────────────────────┐   │  │
│   │  │  [all-reduce]  shared expert                    │   │  │
│   │  │  [all-to-all]   Expert Parallelism token 分发    │   │  │
│   │  └────────────────────────────────────────────────┘   │  │
│   └──────────────────────────────────────────────────────┘  │
│                                                               │
│   LM Head ─── [all-gather] ────────────────────────────────  │
└──────────────────────────────────────────────────────────────┘
```

**每层 Transformer Block 至少 2 次集体通信**。这就是为什么通信效率对端到端延迟影响巨大。

---

## 2. 一次 Forward Pass 的通信时序

假定模型有 N 层 Transformer，TP = 4：

```
时间 →

Rank 0:  [Embed]─[all-reduce]─[Block0]─[all-reduce]─[all-reduce]─ ... ─[LM Head]─[all-gather]
Rank 1:  [Embed]─[all-reduce]─[Block0]─[all-reduce]─[all-reduce]─ ... ─[LM Head]─[all-gather]
Rank 2:  [Embed]─[all-reduce]─[Block0]─[all-reduce]─[all-reduce]─ ... ─[LM Head]─[all-gather]
Rank 3:  [Embed]─[all-reduce]─[Block0]─[all-reduce]─[all-reduce]─ ... ─[LM Head]─[all-gather]
                ↑                         ↑            ↑                          ↑
             同步点 1                 同步点 2,3   同步点 4,5  ...              同步点 2N+2
```

| 通信点 | 操作 | 次数 | 单次数据量 | 通信量占比 |
|--------|------|------|-----------|-----------|
| Embedding | all-reduce | 1 | batch × hidden | ~1/(2N+2) |
| Attention O 投影 | all-reduce | N | batch × hidden | ~N/(2N+2) |
| FFN Down 投影 | all-reduce | N | batch × hidden | ~N/(2N+2) |
| LM Head | all-gather | 1 | batch × vocab | 取决于 vocab 大小 |
| **合计** | | **2N + 2** | | |

> 以 Llama-70B (N=80) 为例：**162 次集体通信**在一次 forward pass 中。

---

## 3. 通信架构三层抽象

vLLM 的通信设计遵循严格的分层原则：**模型代码不感知底层通信实现，硬件差异全部封装在下层**。

```
┌─────────────────────────────────────────────────────────┐
│  第一层: 模型层 (Model Layer)                              │
│                                                          │
│  tensor_model_parallel_all_reduce(tensor)                │
│  tensor_model_parallel_all_gather(tensor, dim)           │
│  tensor_model_parallel_reduce_scatter(tensor, dim)       │
│                                                          │
│  这三个薄封装是模型代码唯一调用的通信接口。                   │
│  它们在 communication_op.py 中定义，                      │
│  直接委托给 GroupCoordinator。                            │
│                                                          │
│  ★ 模型代码中零硬件判断，零 if-cuda 分支。                  │
└──────────────────────┬──────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────┐
│  第二层: 协调层 (GroupCoordinator)                         │
│                                                          │
│  通过 Platform 查询用哪个通信器：                           │
│                                                          │
│  cls = current_platform.get_device_communicator_cls()    │
│  self.device_communicator = resolve_obj_by_qualname(cls) │
│                                                          │
│  def all_reduce(self, input_):                           │
│      return self.device_communicator.all_reduce(input_)  │
│                                                          │
│  还负责：                                                 │
│  - torch.device 构造 (用 platform.device_name)            │
│  - CPU group 创建 (用于同步 barrier)                      │
│  - 通信超时 / abort 处理                                  │
└──────────────────────┬──────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────┐
│  第三层: 设备通信器 (DeviceCommunicator)                    │
│                                                          │
│  ┌──────────────┐ ┌──────────────┐ ┌──────────────┐     │
│  │ CudaCommunic │ │ CpuCommunic  │ │ XpuCommunic  │     │
│  │ ator         │ │ ator         │ │ ator         │     │
│  │              │ │              │ │              │     │
│  │-CustomAllRed │ │-SHM 通信     │ │-Intel 通信库  │     │
│  │ uce          │ │-torch.dist   │ │-torch.dist   │     │
│  │-PyNCCL       │ │              │ │              │     │
│  │-QuickReduce  │ │              │ │              │     │
│  │-FlashInfer   │ │              │ │              │     │
│  │-SymmMem      │ │              │ │              │     │
│  │-torch.dist   │ │              │ │              │     │
│  └──────────────┘ └──────────────┘ └──────────────┘     │
│                                                          │
│  ★ 厂商只需实现一个新的 DeviceCommunicator 子类，          │
│    提供 all_reduce / all_gather / reduce_scatter 等方法。  │
└─────────────────────────────────────────────────────────┘
```

**定义在** [vllm/distributed/communication_op.py](vllm/distributed/communication_op.py) 的三个入口函数：

```python
def tensor_model_parallel_all_reduce(input_: torch.Tensor) -> torch.Tensor:
    return get_tp_group().all_reduce(input_)

def tensor_model_parallel_all_gather(input_: torch.Tensor, dim: int = -1) -> torch.Tensor:
    return get_tp_group().all_gather(input_, dim)

def tensor_model_parallel_reduce_scatter(input_: torch.Tensor, dim: int = -1) -> torch.Tensor:
    return get_tp_group().reduce_scatter(input_, dim)
```

---

## 4. 各通信点详解

### 4.1 Embedding All-Reduce

**位置**: [vllm/model_executor/layers/vocab_parallel_embedding.py:491](vllm/model_executor/layers/vocab_parallel_embedding.py#L491)

**为什么需要通信**：词嵌入表的 vocab 维度被切分到各个 TP rank。一个输入 token 可能落在任何 rank 的分片上——只有拥有该 token 的 rank 返回有效 embedding，其他 rank 返回零向量。all-reduce 求和后得到完整的 embedding。

```python
def forward(self, input_):
    if self.tp_size > 1:
        # 将不在本 rank 分片内的 token 置零
        masked_input, input_mask = get_masked_input_and_mask(...)
    else:
        masked_input = input_

    output_parallel = self.quant_method.embedding(self, masked_input.long())

    if self.tp_size > 1:
        output_parallel.masked_fill_(input_mask.unsqueeze(-1), 0)

    # ★ 通信点: 求和得到完整 embedding
    output = tensor_model_parallel_all_reduce(output_parallel)
    return output
```

```
TP Rank 0:   [0, e2, 0, 0, e5, ...]  (拥有 token 2, 5)
TP Rank 1:   [e1, 0, e3, 0, 0, ...]  (拥有 token 1, 3)
TP Rank 2:   [0, 0, 0, e4, 0, ...]   (拥有 token 4)
TP Rank 3:   [e0, 0, 0, 0, 0, ...]   (拥有 token 0)
                │
                ▼  all-reduce (sum)
           [e0, e1, e2, e3, e4, ...] ← 完整 embedding
```

### 4.2 Attention O 投影 All-Reduce

**位置**: [vllm/model_executor/layers/linear.py:1647](vllm/model_executor/layers/linear.py#L1647)

**为什么需要通信**：O 投影是 `RowParallelLinear`，权重按行切分，每个 rank 只做自己那部分矩阵乘法。all-reduce 后得到完整的 attention 输出。

```
QKV 投影 (ColumnParallel):
  无通信 — 每个 rank 的 Q/K/V 输出天然保持分片状态
  各 rank 独立执行 attention

O 投影 (RowParallel):
  Rank 0: input[:, hidden/tp] × W_O[hidden/tp, :]  → partial_o0
  Rank 1: input[:, hidden/tp] × W_O[hidden/tp, :]  → partial_o1
  ...
        │
        ▼  all-reduce (sum)
  完整 attention 输出
```

### 4.3 FFN Down 投影 All-Reduce

**位置**: [vllm/model_executor/layers/linear.py:1647](vllm/model_executor/layers/linear.py#L1647)

与 O 投影的逻辑完全相同——`RowParallelLinear` 的 `reduce_results=True` 触发 all-reduce。

```
Gate/Up 投影 (ColumnParallel):
  无通信 — 激活值保持分片

SiLU(Gate) × Up → 每个 rank 独立做激活

Down 投影 (RowParallel):
  各 rank 独立做部分矩阵乘法
        │
        ▼  all-reduce (sum)
  完整 FFN 输出
```

### 4.4 LM Head All-Gather

**位置**: [vllm/model_executor/layers/logits_processor.py:83](vllm/model_executor/layers/logits_processor.py#L83)

```python
def _gather_logits(self, logits: torch.Tensor) -> torch.Tensor:
    if self.use_all_gather:
        logits = tensor_model_parallel_all_gather(logits)
    else:
        logits = tensor_model_parallel_gather(logits)
    return logits
```

`use_all_gather` 由 `current_platform.use_all_gather()` 控制（默认 `True`）。all-gather 将每个 rank 负责的 vocab 分片拼接成完整 logits；gather 只收集到 rank 0。

### 4.5 MoE 通信

**位置**: [vllm/model_executor/layers/fused_moe/runner/moe_runner.py](vllm/model_executor/layers/fused_moe/runner/moe_runner.py)

MoE 有两类通信：

| 通信 | 操作 | 说明 |
|------|------|------|
| Shared Expert | all-reduce | 共享 expert 的输出需要求和 |
| Expert Parallelism (EP) | all-to-all | 将 token 按 expert 路由分发到不同 GPU，计算完再传回 |

---

## 5. DeviceCommunicator：通信的硬件适配层

### 5.1 CudaCommunicator 的优先级链

`CudaCommunicator.all_reduce()` 尝试多种后端，**性能从高到低**，直到找到可用的：

```
all_reduce(input)
    │
    ├── 1. SymmMem (symmetric memory)
    │       PyTorch 对称内存，适用于特定硬件拓扑
    │       仅 CUDA
    │
    ├── 2. QuickAllReduce
    │       ROCm MI300 专用手写内核
    │       仅 ROCm (gfx94/gfx95)
    │
    ├── 3. FlashInfer AllReduce
    │       FlashInfer 提供的备选 allreduce
    │
    ├── 4. CustomAllreduce
    │       vLLM 手写 CUDA 内核，通过 NVLink/NVSwitch P2P 直接访问
    │       仅 CUDA/ROCm，需 P2P 访问能力
    │
    ├── 5. SymmMem (标准)
    │       PyTorch 对称内存的标准路径
    │
    ├── 6. PyNCCL
    │       NCCL 库调用 (ncclAllReduce 等)
    │       CUDA / ROCm 均可
    │
    └── 7. torch.distributed
            PyTorch 原生分布式通信 (最终兜底)
            所有平台可用
```

**关键代码** ([cuda_communicator.py](vllm/distributed/device_communicators/cuda_communicator.py)):

```python
class CudaCommunicator(DeviceCommunicatorBase):
    def __init__(self, ...):
        # 根据平台和硬件能力初始化不同通信后端
        if current_platform.is_cuda() and use_torch_symm_mem:
            self.symm_mem_comm = SymmMemCommunicator(...)

        if current_platform.is_rocm():
            self.qr_comm = QuickAllReduce(...)

        if not disable_custom_allreduce:
            self.ca_comm = CustomAllreduce(...)

        self.pynccl_comm = PyNCCL(...)
```

### 5.2 Custom AllReduce 原理

Custom AllReduce 是 vLLM 对 TP 通信最重要的性能优化。它**绕过 NCCL**，通过 GPU P2P 直接内存访问实现 all-reduce。

```
传统 NCCL AllReduce (Ring):
  Rank0 → Rank1 → Rank2 → Rank3 → Rank0
  需要多次数据传输，延迟随 rank 数线性增长

vLLM Custom AllReduce (P2P):
  Rank0 ←→ Rank1
    ↕        ↕
  Rank2 ←→ Rank3
  每个 rank 直接读取所有其他 rank 的显存，一步完成
  要求：所有 rank 在同一节点，NVLink/NVSwitch 全互联
```

**检查逻辑** ([custom_all_reduce.py](vllm/distributed/device_communicators/custom_all_reduce.py)):

```python
class CustomAllreduce:
    def __init__(self, ...):
        # 前提条件检查
        assert current_platform.is_cuda_alike()  # 仅 CUDA/ROCm

        # CPU group 用于同步
        self.cpu_group = ...

        # P2P 访问检查
        if not current_platform.is_rocm():
            # NVIDIA 需要验证 P2P 可达性
            for r in range(world_size):
                if not _can_p2p(r, world_size):
                    raise RuntimeError("Custom allreduce requires P2P access")
```

### 5.3 各平台通信器对比

| 平台 | 通信器类 | all_reduce 后端 | 特点 |
|------|---------|-----------------|------|
| **CUDA** | `CudaCommunicator` | 7 层优先级链 | CustomAllreduce 是性能关键 |
| **ROCm** | `CudaCommunicator` | 同样 7 层优先级链 | QuickReduce 替代 CustomAllreduce (仅 MI300) |
| **CPU** | `CpuCommunicator` | SHM + torch.distributed | 无 GPU P2P，共享内存通信 |
| **XPU** | `XpuCommunicator` | Intel 通信库 + torch.distributed | Intel GPU 专属通信 |

---

## 6. 厂商适配指南

### 6.1 必须实现的 Platform 方法

**① `get_device_communicator_cls()`**

返回厂商通信器的完整类路径。

```python
# interface.py:907 — 基类默认
@classmethod
def get_device_communicator_cls(cls) -> str:
    return "vllm.distributed.device_communicators.base_device_communicator.DeviceCommunicatorBase"

# cuda.py — CUDA 覆写
@classmethod
def get_device_communicator_cls(cls) -> str:
    return "vllm.distributed.device_communicators.cuda_communicator.CudaCommunicator"
```

**② `stateless_init_device_torch_dist_pg()`**

创建平台特定的 torch 分布式进程组（用于 Ray 部署模式）。

```python
# interface.py:1030 — 基类抛 NotImplementedError
@classmethod
def stateless_init_device_torch_dist_pg(cls, backend, prefix_store,
                                         group_rank, group_size,
                                         timeout) -> ProcessGroup:
    raise NotImplementedError

# cuda.py — CUDA 覆写
@classmethod
def stateless_init_device_torch_dist_pg(cls, backend, prefix_store,
                                         group_rank, group_size,
                                         timeout):
    pg = torch.distributed.init_process_group(
        backend="nccl", store=prefix_store,
        rank=group_rank, world_size=group_size, timeout=timeout)
    return pg
```

厂商需将自己的通信后端名（如 `"my_ccl"`）替换 `"nccl"`。

**③ `use_custom_allreduce()`**

```python
# interface.py:970 — 基类默认 False
@classmethod
def use_custom_allreduce(cls) -> bool:
    return False

# CUDA: True
# ROCm: True (仅 gfx94/gfx95)
```

返回 `True` 表示你有像 CustomAllreduce 这样的手写优化内核；返回 `False` 则直接走 `torch.distributed` 标准路径。

**④ `use_all_gather()`**

```python
# interface.py:963 — 基类默认 True
@classmethod
def use_all_gather(cls) -> bool:
    return True
```

控制 LM Head 输出 logits 的收集方式：`True` 用 all-gather（所有 rank 都有完整 logits），`False` 用 gather（只有 rank 0 有）。

**⑤ 类属性**

```python
class MyVendorPlatform(Platform):
    device_name = "my_chip"          # 用于构造 torch.device("my_chip:0")
    device_type = "my_chip"          # torch.my_chip 属性
    dist_backend = "my_ccl"          # torch.distributed.init_process_group(backend="my_ccl")
    device_control_env_var = "MY_VISIBLE_DEVICES"
```

### 6.2 必须实现的 DeviceCommunicator 子类

厂商需要实现一个继承自 `DeviceCommunicatorBase` 的通信器，提供以下方法：

```python
class MyVendorCommunicator(DeviceCommunicatorBase):
    def all_reduce(self, input_: torch.Tensor) -> torch.Tensor:
        """All-reduce: 所有 rank 求和相同的结果"""
        # 方案 A: 使用厂商通信库
        # return my_ccl.all_reduce(input_)

        # 方案 B: 使用 PyTorch 分布式 (兜底)
        torch.distributed.all_reduce(input_, group=self.tp_group)
        return input_

    def all_gather(self, input_: torch.Tensor, dim: int = -1) -> torch.Tensor:
        """All-gather: 沿 dim 拼接所有 rank 的张量"""
        ...

    def reduce_scatter(self, input_: torch.Tensor, dim: int = -1) -> torch.Tensor:
        """Reduce-scatter: 先求和再按 rank 切分"""
        ...

    def gather(self, input_: torch.Tensor, dim: int = -1, dst: int = 0) -> torch.Tensor:
        """Gather: 收集所有 rank 的张量到 dst"""
        ...

    def broadcast(self, input_: torch.Tensor, src: int = 0) -> torch.Tensor:
        """Broadcast: 将 src 的张量复制到所有 rank"""
        ...

    def send(self, tensor: torch.Tensor, dst: int) -> None:
        """点对点发送"""
        ...

    def recv(self, size: torch.Size, dtype: torch.dtype, src: int) -> torch.Tensor:
        """点对点接收"""
        ...
```

**最简实现**——所有方法委托给 `torch.distributed`：

```python
class MyVendorCommunicator(DeviceCommunicatorBase):
    def all_reduce(self, input_):
        torch.distributed.all_reduce(input_, group=self.tp_group)
        return input_

    def all_gather(self, input_, dim=-1):
        tensor_list = [torch.empty_like(input_) for _ in range(self.world_size)]
        torch.distributed.all_gather(tensor_list, input_, group=self.tp_group)
        return torch.cat(tensor_list, dim=dim)

    def reduce_scatter(self, input_, dim=-1):
        output = torch.empty(...)
        torch.distributed.reduce_scatter(output, input_, group=self.tp_group)
        return output

    # ... gather, broadcast, send, recv 类似
```

这个最简实现**不需要手写任何 CUDA 内核**，只要 `torch.distributed` 支持你的通信后端即可。后续可以逐步用厂商通信库替换 hot path，提升性能。

### 6.3 适配清单

| 层次 | 需要做什么 | 难度 | 关键文件 |
|------|-----------|------|----------|
| **Platform 类属性** | 设置 `device_name`, `device_type`, `dist_backend` | 低 | Platform 子类 |
| **Platform 方法** | 覆写 `get_device_communicator_cls()`, `stateless_init_device_torch_dist_pg()`, `use_custom_allreduce()` | 低 | Platform 子类 |
| **DeviceCommunicator 最简版** | 所有方法委托给 `torch.distributed` | 低 | `device_communicators/` 新文件 |
| **DeviceCommunicator 优化版** | all_reduce 等 hot path 替换为厂商通信库 | 中 | `device_communicators/` 新文件 |
| **Custom AllReduce (可选)** | 手写 P2P 直接内存访问内核 | 高 | 参考 `custom_all_reduce.py` |
| **模型代码** | **零改动** | — | — |

---

## 7. 代码位置总表

### 通信入口（模型层调用）

| 函数 | 代码位置 |
|------|----------|
| `tensor_model_parallel_all_reduce()` | [vllm/distributed/communication_op.py:12](vllm/distributed/communication_op.py#L12) |
| `tensor_model_parallel_all_gather()` | [vllm/distributed/communication_op.py:20](vllm/distributed/communication_op.py#L20) |
| `tensor_model_parallel_reduce_scatter()` | [vllm/distributed/communication_op.py:28](vllm/distributed/communication_op.py#L28) |

### 通信发生点

| 通信点 | 操作 | 代码位置 |
|--------|------|----------|
| Embedding | all-reduce | [vllm/model_executor/layers/vocab_parallel_embedding.py:491](vllm/model_executor/layers/vocab_parallel_embedding.py#L491) |
| Attention O 投影 | all-reduce | [vllm/model_executor/layers/linear.py:1647](vllm/model_executor/layers/linear.py#L1647) |
| FFN Down 投影 | all-reduce | [vllm/model_executor/layers/linear.py:1647](vllm/model_executor/layers/linear.py#L1647) |
| LM Head logits | all-gather | [vllm/model_executor/layers/logits_processor.py:83](vllm/model_executor/layers/logits_processor.py#L83) |
| Fused RMS Norm + AllReduce | all-reduce | [vllm/model_executor/layers/fused_allreduce_gemma_rms_norm.py:142](vllm/model_executor/layers/fused_allreduce_gemma_rms_norm.py#L142) |
| MiniMax TP RMS Norm | all-reduce | [vllm/model_executor/layers/minimax_rms_norm/rms_norm_tp.py:40](vllm/model_executor/layers/minimax_rms_norm/rms_norm_tp.py#L40) |
| MoE Shared Expert | all-reduce | [vllm/model_executor/layers/fused_moe/runner/moe_runner.py:429](vllm/model_executor/layers/fused_moe/runner/moe_runner.py#L429) |
| MoE Final | all-reduce | [vllm/model_executor/layers/fused_moe/runner/moe_runner.py:453](vllm/model_executor/layers/fused_moe/runner/moe_runner.py#L453) |
| DeepSeek V2 MLA | all-gather / reduce-scatter | [vllm/model_executor/models/deepseek_v2.py:402](vllm/model_executor/models/deepseek_v2.py#L402) + 多处 |
| Mamba Mixer | all-reduce / all-gather | [vllm/model_executor/layers/mamba/mamba_mixer2.py:120](vllm/model_executor/layers/mamba/mamba_mixer2.py#L120) |

### 协调层

| 模块 | 代码位置 |
|------|----------|
| `GroupCoordinator` (TP 组管理) | [vllm/distributed/parallel_state.py](vllm/distributed/parallel_state.py) |
| `GroupCoordinator.all_reduce()` | [vllm/distributed/parallel_state.py:622](vllm/distributed/parallel_state.py#L622) |
| `GroupCoordinator.all_gather()` | [vllm/distributed/parallel_state.py:651](vllm/distributed/parallel_state.py#L651) |
| `GroupCoordinator.reduce_scatter()` | [vllm/distributed/parallel_state.py:693](vllm/distributed/parallel_state.py#L693) |
| TP group 获取 | [vllm/distributed/parallel_state.py:1043](vllm/distributed/parallel_state.py#L1043) — `get_tp_group()` |

### Platform 通信方法

| 方法 | 代码位置 |
|------|----------|
| `get_device_communicator_cls()` (基类) | [vllm/platforms/interface.py:907](vllm/platforms/interface.py#L907) |
| `get_device_communicator_cls()` (CUDA) | [vllm/platforms/cuda.py:558](vllm/platforms/cuda.py#L558) |
| `get_device_communicator_cls()` (ROCm) | [vllm/platforms/rocm.py:862](vllm/platforms/rocm.py#L862) |
| `get_device_communicator_cls()` (CPU) | [vllm/platforms/cpu.py:388](vllm/platforms/cpu.py#L388) |
| `get_device_communicator_cls()` (XPU) | [vllm/platforms/xpu.py:334](vllm/platforms/xpu.py#L334) |
| `use_custom_allreduce()` (基类) | [vllm/platforms/interface.py:970](vllm/platforms/interface.py#L970) |
| `use_all_gather()` (基类) | [vllm/platforms/interface.py:963](vllm/platforms/interface.py#L963) |
| `stateless_init_device_torch_dist_pg()` (基类) | [vllm/platforms/interface.py:1030](vllm/platforms/interface.py#L1030) |
| `stateless_init_device_torch_dist_pg()` (CUDA) | [vllm/platforms/cuda.py:578](vllm/platforms/cuda.py#L578) |
| `stateless_init_device_torch_dist_pg()` (ROCm) | [vllm/platforms/rocm.py:903](vllm/platforms/rocm.py#L903) |

### 设备通信器实现

| 模块 | 代码位置 |
|------|----------|
| `DeviceCommunicatorBase` (基类) | [vllm/distributed/device_communicators/base_device_communicator.py](vllm/distributed/device_communicators/base_device_communicator.py) |
| `CudaCommunicator` | [vllm/distributed/device_communicators/cuda_communicator.py](vllm/distributed/device_communicators/cuda_communicator.py) |
| `CpuCommunicator` | [vllm/distributed/device_communicators/cpu_communicator.py](vllm/distributed/device_communicators/cpu_communicator.py) |
| `XpuCommunicator` | [vllm/distributed/device_communicators/xpu_communicator.py](vllm/distributed/device_communicators/xpu_communicator.py) |

### Custom AllReduce 及相关优化

| 模块 | 代码位置 |
|------|----------|
| `CustomAllreduce` | [vllm/distributed/device_communicators/custom_all_reduce.py](vllm/distributed/device_communicators/custom_all_reduce.py) |
| Custom AllReduce CUDA 内核 | [csrc/libtorch_stable/custom_all_reduce.cu](csrc/libtorch_stable/custom_all_reduce.cu) |
| Custom AllReduce CUDA 头文件 | [csrc/custom_all_reduce.cuh](csrc/custom_all_reduce.cuh) |
| `QuickAllReduce` (ROCm) | [vllm/distributed/device_communicators/quick_all_reduce.py](vllm/distributed/device_communicators/quick_all_reduce.py) |
| QuickReduce CUDA 内核 | [csrc/custom_quickreduce.cu](csrc/custom_quickreduce.cu) |
| `FlashInferAllReduce` | [vllm/distributed/device_communicators/flashinfer_all_reduce.py](vllm/distributed/device_communicators/flashinfer_all_reduce.py) |
| `SymmMemCommunicator` | [vllm/distributed/device_communicators/symm_mem.py](vllm/distributed/device_communicators/symm_mem.py) |
| `PyNCCL` | [vllm/distributed/device_communicators/pynccl.py](vllm/distributed/device_communicators/pynccl.py) |
| `PyNCCL` C++ 封装 | [csrc/libtorch_stable/pynccl.cu](csrc/libtorch_stable/pynccl.cu) |

### P2P 检测与拓扑

| 模块 | 代码位置 |
|------|----------|
| GPU P2P 访问检测 | [vllm/distributed/device_communicators/custom_all_reduce.py:31-45](vllm/distributed/device_communicators/custom_all_reduce.py#L31) — `_can_p2p()` |
| PCI Bus ID 获取 | [vllm/platforms/interface.py:496](vllm/platforms/interface.py#L496) — `get_all_gpu_pci_bus_ids()` |
| NIC-PCIe 映射 | [vllm/platforms/cuda.py](vllm/platforms/cuda.py) — GPU NIC PCIe 拓扑发现 |
| NIXL 跨节点 KV Cache | [vllm/platforms/interface.py:1104](vllm/platforms/interface.py#L1104) — `get_nixl_supported_devices()` |

### 配置与入口

| 模块 | 代码位置 |
|------|----------|
| `ParallelConfig` (TP/PP 配置) | [vllm/config/parallel.py](vllm/config/parallel.py) |
| disable_custom_allreduce 自动判断 | [vllm/config/parallel.py:985](vllm/config/parallel.py#L985) |
| Worker 初始化通信 | [vllm/v1/worker/worker_base.py](vllm/v1/worker/worker_base.py) |

---

> **参考**
> - Platform 插件体系: [tutorials/plugin_mechanism.md](tutorials/plugin_mechanism.md)
> - 推理算子分类: [tutorials/operators_in_vllm.md](tutorials/operators_in_vllm.md)
