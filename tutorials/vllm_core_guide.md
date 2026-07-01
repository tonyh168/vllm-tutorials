# vLLM 核心组件与机制快速入门

> 基于 vLLM V1 引擎，帮助你在 30 分钟内建立起对 vLLM 整体架构的认知。

---

## 目录

1. [整体架构概览](#1-整体架构概览)
2. [请求的一生](#2-请求的一生)
3. [核心组件详解](#3-核心组件详解)
   - [3.1 入口层 (Entrypoints)](#31-入口层-entrypoints)
   - [3.2 EngineCore —— 引擎心脏](#32-enginecore--引擎心脏)
   - [3.3 Scheduler —— 调度器](#33-scheduler--调度器)
   - [3.4 KV Cache 管理](#34-kv-cache-管理)
   - [3.5 Executor —— 执行器](#35-executor--执行器)
   - [3.6 GPUModelRunner —— 模型运行器](#36-gpumodelrunner--模型运行器)
   - [3.7 Attention Backends —— 注意力后端](#37-attention-backends--注意力后端)
   - [3.8 Sampler —— 采样器](#38-sampler--采样器)
   - [3.9 配置系统](#39-配置系统)
   - [3.10 Speculative Decoding（投机解码）](#310-speculative-decoding投机解码)
4. [关键机制深入](#4-关键机制深入)
   - [4.1 Chunked Prefill（分块预填充）](#41-chunked-prefill分块预填充)
   - [4.2 Prefix Caching（前缀缓存）](#42-prefix-caching前缀缓存)
   - [4.3 Continuous Batching（连续批处理）](#43-continuous-batching连续批处理)
   - [4.4 PagedAttention](#44-pagedattention)
5. [代码阅读路径建议](#5-代码阅读路径建议)

---

## 1. 整体架构概览

```
┌─────────────────────────────────────────────────────────────────┐
│                        Entrypoints                              │
│   ┌──────────┐  ┌──────────────────┐  ┌────────────────────┐   │
│   │  LLM     │  │  OpenAI Server   │  │  gRPC / External   │   │
│   │ (离线)    │  │  (API 服务)       │  │  (自定义接入)       │   │
│   └────┬─────┘  └────────┬─────────┘  └────────┬───────────┘   │
│        │                 │                     │               │
├────────┼─────────────────┼─────────────────────┼───────────────┤
│        │          Engine Layer (vllm/v1/engine/)               │
│        ▼                 ▼                     ▼               │
│   ┌──────────────────────────────────────────────────────────┐ │
│   │                      AsyncLLM / LLMEngine                │ │
│   │  ┌──────────────┐  ┌──────────────┐  ┌────────────────┐  │ │
│   │  │InputProcessor│  │ EngineCore   │  │OutputProcessor │  │ │
│   │  │ (tokenize)   │  │ (调度+执行)   │  │ (detokenize)   │  │ │
│   │  └──────────────┘  └──────┬───────┘  └────────────────┘  │ │
│   └────────────────────────────┼──────────────────────────────┘ │
├────────────────────────────────┼────────────────────────────────┤
│                                ▼                                 │
│   ┌──────────────────────────────────────────────────────────┐ │
│   │                     EngineCore                           │ │
│   │                                                          │ │
│   │   while True:                                            │ │
│   │       scheduler_output = scheduler.schedule()   ◄──┐    │ │
│   │       model_output = executor.execute_model(...)    │    │ │
│   │       outputs = scheduler.update_from_output(...) ──┘    │ │
│   └──────────────────────┬───────────────────────────────────┘ │
│                          │                                      │
│         ┌────────────────┼────────────────┐                    │
│         ▼                ▼                ▼                    │
│   ┌──────────┐   ┌──────────────┐  ┌──────────────┐           │
│   │Scheduler │   │  KV Cache    │  │  Executor    │           │
│   │ (调度器)  │   │  Manager     │  │  (执行器)     │           │
│   └──────────┘   └──────────────┘  └──────┬───────┘           │
│                                           │                    │
│                              ┌────────────┼────────────┐      │
│                              ▼            ▼            ▼      │
│                        ┌─────────┐ ┌──────────┐ ┌──────────┐  │
│                        │  GPU    │ │  GPU     │ │  GPU     │  │
│                        │ Worker 0│ │ Worker 1 │ │ Worker N │  │
│                        └─────────┘ └──────────┘ └──────────┘  │
│                                                                 │
├─────────────────────────────────────────────────────────────────┤
│                    Model & Kernels                              │
│   ┌──────────────┐  ┌──────────────────┐  ┌─────────────────┐  │
│   │ Attention    │  │  Model Executor  │  │  Quantization   │  │
│   │ Backends     │  │  (模型加载+执行)   │  │  (量化方案)      │  │
│   └──────────────┘  └──────────────────┘  └─────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
```

vLLM 的设计哲学是**分层解耦**：每一层有清晰的职责，通过抽象接口连接。从上到下，越往下越底层。

---

## 2. 请求的一生

理解一个请求从进入到产出的完整生命周期，是理解整个系统的最佳切入点。

```
用户请求 "Hello, how are you?"
        │
        ▼
┌─ Step 1: 入口 ─────────────────────────────────────────────┐
│  InputProcessor.tokenize("Hello, how are you?")             │
│  → [15496, 11, 1268, 527, 498]  (token ids)                │
│  创建 Request 对象，状态 = WAITING                             │
└─────────────────────────────────────────────────────────────┘
        │
        ▼
┌─ Step 2: 调度 (Scheduler.schedule) ─────────────────────────┐
│  - 检查 KV Cache 是否有空闲 block                            │
│  - 分配 KV Cache blocks 给该请求                              │
│  - 决定本步处理多少 tokens（新请求 → 全部 prompt tokens）      │
│  - Request 状态: WAITING → RUNNING                           │
│  - 输出 SchedulerOutput: {req_id: num_tokens, block_table}   │
└─────────────────────────────────────────────────────────────┘
        │
        ▼
┌─ Step 3: 执行 (Executor.execute_model) ────────────────────┐
│  每个 Worker (GPU) 上:                                       │
│  a) GPUModelRunner.prepare_input()                          │
│     - 从 block_table 查找 KV cache 地址                      │
│     - 构造 attention metadata                               │
│  b) GPUModelRunner.execute_model()                          │
│     - Model.forward(input_ids, positions, kv_cache, ...)    │
│     - 输出 logits [1, vocab_size]                           │
│  c) Sampler.forward(logits, sampling_metadata)              │
│     - 施加 penalties, temperature, top-k/top-p              │
│     - 采样出 next_token                                     │
│  → ModelRunnerOutput(next_token_ids, ...)                    │
└─────────────────────────────────────────────────────────────┘
        │
        ▼
┌─ Step 4: 更新 (Scheduler.update_from_output) ──────────────┐
│  - 将新 token 写入对应 KV Cache block                        │
│  - 更新 Request 的内部状态                                    │
│  - 检查是否满足停止条件 (EOS, max_tokens, stop_strings...)    │
│  - 如未完成，Request 留在 RUNNING，下轮继续                    │
│  - 如完成，Request → FINISHED，释放 KV Cache blocks           │
└─────────────────────────────────────────────────────────────┘
        │
        ▼
┌─ Step 5: 输出 ──────────────────────────────────────────────┐
│  OutputProcessor.detokenize(token_ids)                       │
│  → 通过 callback / streaming 返回给用户                        │
└─────────────────────────────────────────────────────────────┘
```

**关键认知**: 这不是一次性处理完整个请求，而是每个 **iteration**（迭代）处理一部分 tokens。对 decode 阶段来说，每次迭代只生成 **1 个 token**。这就是 auto-regressive generation 的本质。

---

## 3. 核心组件详解

### 3.1 入口层 (Entrypoints)

```python
# 离线推理
from vllm import LLM, SamplingParams
llm = LLM(model="meta-llama/Llama-3-8B")
outputs = llm.generate(["Hello world!"], SamplingParams(temperature=0.8))

# 在线服务
# python -m vllm.entrypoints.openai.api_server --model meta-llama/Llama-3-8B
```

| 文件 | 类/功能 | 职责 |
|------|---------|------|
| [entrypoints/llm.py](vllm/entrypoints/llm.py) | `LLM` | 离线推理 API，封装 Engine 创建和 generate 流程 |
| [entrypoints/openai/api_server.py](vllm/entrypoints/openai/api_server.py) | OpenAI Server | 兼容 OpenAI API 的 HTTP 服务 (`/v1/chat/completions`) |
| [v1/engine/async_llm.py](vllm/v1/engine/async_llm.py) | `AsyncLLM` | 异步引擎客户端，供 Server 使用，支持 streaming |

入口层的核心职责：
- **输入处理**：tokenization, chat template 渲染, 多模态数据加载
- **输出处理**：detokenization, streaming response, stop 条件检查

### 3.2 EngineCore —— 引擎心脏

> 文件: [vllm/v1/engine/core.py](vllm/v1/engine/core.py)

`EngineCore` 是 vLLM 的**核心循环**。它的 `step()` 方法是整个系统的心跳：

```python
def step(self):
    # 1. 调度: 决定本轮处理哪些请求、每个请求多少 tokens
    scheduler_output = self.scheduler.schedule()

    # 2. 执行: 将调度结果送入 GPU 执行模型前向
    model_output = self.model_executor.execute_model(scheduler_output)

    # 3. 更新: 用模型输出更新调度器状态
    engine_core_outputs = self.scheduler.update_from_output(
        scheduler_output, model_output
    )
    return engine_core_outputs
```

**初始化流程**:
1. 创建 `Executor` (决定单卡/多卡/多机)
2. **Memory Profiling**: 运行一次模型前向，测量峰值显存占用，确定 KV Cache 可用空间
3. 初始化 KV Cache (分配 `BlockPool`)
4. 创建 `Scheduler`
5. 编译优化 (CUDA Graphs, torch.compile 等)

### 3.3 Scheduler —— 调度器

> 文件: [vllm/v1/core/sched/](vllm/v1/core/sched/)  (interface 在 [vllm/v1/core/sched/interface.py](vllm/v1/core/sched/interface.py))
>
> 📖 **详细文档**: [scheduler.md](scheduler.md)

调度器负责**决定每个 iteration 做什么**。这是 vLLM 最核心的算法所在。

**核心接口**:

```python
class SchedulerInterface(ABC):
    def schedule(self) -> SchedulerOutput:
        """每个 iteration 调用一次，返回本轮调度决策"""
        ...

    def update_from_output(self, scheduler_output, model_output):
        """用模型输出更新状态"""
        ...

    def add_request(self, request: Request):
        """添加新请求"""
        ...

    def finish_requests(self, request_ids, status):
        """中止请求"""
        ...
```

**SchedulerOutput** 包含:
- 哪些请求被调度 (new + running)
- 每个请求处理多少 tokens
- block tables (KV Cache 地址)
- attention metadata

**调度器需要决策的关键问题**:
1. **新请求准入**: 有足够 KV Cache 吗？应该接收哪些 WAITING 请求？
2. **Token 分配**: 每个请求本轮处理多少 tokens？（prefill 可能分块，decode 总是 1）
3. **抢占 (Preemption)**: 当显存不足时，需要踢掉一些请求
4. **前缀缓存 (Prefix Caching)**: 利用已有缓存减少重复计算

### 3.4 KV Cache 管理

> 文件: [vllm/v1/core/block_pool.py](vllm/v1/core/block_pool.py), [vllm/v1/core/kv_cache_manager.py](vllm/v1/core/kv_cache_manager.py)

KV Cache 是 LLM 推理的核心显存消耗者。vLLM 用 **PagedAttention** 的思想来管理它。

**核心概念**:

```
┌─────────────────────────────────────────────┐
│              BlockPool                      │
│  ┌─────┐ ┌─────┐ ┌─────┐ ┌─────┐          │
│  │ B0  │ │ B1  │ │ B2  │ │ B3  │  ...     │
│  │ free│ │used │ │used │ │free │          │
│  └─────┘ └──┬──┘ └──┬──┘ └─────┘          │
│             │       │                       │
│         Req A    Req B                      │
│         blocks   blocks                     │
└─────────────────────────────────────────────┘

每个 KVCacheBlock:
  - block_id: int          # 逻辑 ID
  - ref_cnt: int           # 引用计数 (多少请求在用)
  - block_hash: BlockHash  # 内容哈希 (用于前缀缓存)
  - is_null: bool          # 是否为哨兵块

FreeKVCacheBlockQueue:   # 空闲 block 列表 (LRU 淘汰)
BlockHashToBlockMap:     # 哈希 → blocks 映射 (前缀缓存查找)
```

**SingleTypeKVCacheManager**: 针对不同类型的 attention (FullAttention, SlidingWindow, MLA...) 有不同的 manager，按 `KVCacheSpec` 分发。

**前缀缓存原理**:
1. 每个 block 满了之后计算其内容的 `block_hash`
2. 新请求到来时，计算其 token blocks 的哈希，查找 `BlockHashToBlockMap`
3. 命中 → 复用已有 block，跳过该 block 的计算（`num_computed_tokens` 跳过）
4. 未命中 → 正常计算

### 3.5 Executor —— 执行器

> 文件: [vllm/v1/executor/](vllm/v1/executor/)

`Executor` 负责将调度决策分发到实际的计算设备上执行。

```python
class Executor(ABC):
    def execute_model(self, scheduler_output) -> ModelRunnerOutput:
        """执行一次模型前向"""
        ...

    def determine_available_memory(self) -> list[int]:
        """Profile 模型显存占用，计算可用于 KV Cache 的显存"""
        ...
```

**不同类型的 Executor**:

| Executor | 适用场景 |
|----------|---------|
| `UniProcExecutor` | 单 GPU |
| `MultiprocExecutor` | 单机多 GPU (TP/PP/DP) |
| `RayDistributedExecutor` | 多机分布式 (Ray) |
| `RayExecutorV2` | 多机分布式 (Ray, 新版本) |

**分布式策略**:
- **TP (Tensor Parallelism)**: 模型权重切分到多卡，AllReduce 通信
- **PP (Pipeline Parallelism)**: 模型按层切分到多卡，点对点通信
- **DP (Data Parallelism)**: 不同请求分到不同卡，独立推理

### 3.6 GPUModelRunner —— 模型运行器

> 文件: [vllm/v1/worker/gpu_model_runner.py](vllm/v1/worker/gpu_model_runner.py)

`GPUModelRunner` 是真正在 GPU 上跑模型的核心代码。每个 Worker 上有一个实例。

**核心职责**:

```
prepare_input(scheduler_output)
    │
    ├─ 从 block_table 解析 KV cache 物理地址
    ├─ 构造 position_ids, attention_mask
    ├─ 构造 AttentionMetadata (不同 backend 不同)
    ├─ 处理多模态输入 (images, audio)
    └─ 返回 ModelInputBatch
             │
             ▼
execute_model(scheduler_output)
    │
    ├─ prepare_input()
    ├─ 执行 CUDA Graph (如果已捕获)
    │    └─ Model.forward(...) → hidden_states → lm_head → logits
    └─ Sampler(logits) → next_tokens
             │
             ▼
         ModelRunnerOutput
```

**CUDA Graph 优化**: vLLM 用 CUDA Graph 来消除 CPU launch overhead。对于 decode 阶段（每次只处理 1 token），kernel launch 的开销很大，CUDA Graph 可以一次性录制整个 forward 过程并复用。

- **Piecewise CUDA Graph**: 只录制单个 attention/MLP 层，更灵活
- **Full CUDA Graph**: 录制整个 forward 过程

**v2 Model Runner**: 部分新架构模型（如 Qwen3, DeepSeekV2）使用 `v2_model_runner_mixin`，支持更高效的 `ubatching`（按 attention 类型分组执行）。

### 3.7 Attention Backends —— 注意力后端

> 文件: [vllm/v1/attention/backends/](vllm/v1/attention/backends/)

vLLM 支持多种 attention 实现，通过 `AttentionBackendEnum` 注册：

```python
class AttentionBackendEnum(Enum):
    FLASH_ATTN     # FlashAttention-2/3 (默认，最常用)
    FLASHINFER     # FlashInfer (更好的可变长度支持)
    TRITON_ATTN    # Triton 实现
    FLEX_ATTENTION # PyTorch FlexAttention
    # ... ROCm, MLA, Mamba 等专用后端
```

每种 backend 需要实现：
- `AttentionBackend`: 返回 attention 计算函数和 metadata builder
- `AttentionMetadata`: 传递给 attention kernel 的参数
- `AttentionMetadataBuilder`: 从前向参数构建 metadata

**MLA (Multi-head Latent Attention)**: DeepSeek-V2/V3 使用的低秩 attention，有独立的后端实现（[vllm/v1/attention/backends/mla/](vllm/v1/attention/backends/mla/)）。

### 3.8 Sampler —— 采样器

> 文件: [vllm/v1/sample/sampler.py](vllm/v1/sample/sampler.py)

将 logits 转换为 token 的最后一步。执行顺序：

```
1. 计算 logprobs (如果需要)
2. 应用 allowed token ids (白名单)
3. 应用 bad words (排除)
4. 应用 logit_bias, min_tokens
5. 应用 penalties:
   - repetition_penalty (惩罚重复token)
   - frequency_penalty (惩罚高频token)
   - presence_penalty (惩罚出现过token)
6. 采样:
   ├─ greedy (argmax): temperature=0 或只有 greedy 请求时
   └─ random:
        ├─ temperature scaling
        ├─ min_p filtering
        ├─ top_k, top_p filtering
        └─ multinomial sampling
7. 收集 logprobs (如果请求)
```

### 3.9 配置系统

> 文件: [vllm/config/](vllm/config/)

所有配置由 `VllmConfig` 统一管理，它是一个 dataclass，内部聚合了多个子配置：

| 配置类 | 文件 | 职责 |
|--------|------|------|
| `ModelConfig` | [config/model.py](vllm/config/model.py) | 模型名、dtype、max_model_len、tokenizer |
| `CacheConfig` | [config/cache.py](vllm/config/cache.py) | KV Cache 配置、block_size、prefix_caching |
| `SchedulerConfig` | [config/scheduler.py](vllm/config/scheduler.py) | chunked_prefill、max_seqs、调度策略 |
| `ParallelConfig` | [config/parallel.py](vllm/config/parallel.py) | TP/PP/DP、Ray、distributed backend |
| `AttentionConfig` | [config/attention.py](vllm/config/attention.py) | attention backend 选择 |
| `CompilationConfig` | [config/compilation.py](vllm/config/compilation.py) | CUDA Graph、torch.compile 级别 |
| `LoRAConfig` | [config/lora.py](vllm/config/lora.py) | LoRA 适配器配置 |
| `SpeculativeConfig` | [config/speculative.py](vllm/config/speculative.py) | 投机解码模型配置 |
| `QuantizationConfig` | [config/quantization.py](vllm/config/quantization.py) | AWQ, GPTQ, FP8 等量化 |
| `ObservabilityConfig` | [config/observability.py](vllm/config/observability.py) | 日志、metrics、tracing |

使用模式：
```python
# EngineArgs 收集输入参数 → VllmConfig 验证和整理
args = EngineArgs(model="meta-llama/Llama-3-8B", tensor_parallel_size=2)
vllm_config = args.create_engine_config()
# vllm_config 传递给所有下游组件
```

### 3.10 Speculative Decoding（投机解码）

> 文件: [vllm/v1/spec_decode/](vllm/v1/spec_decode/)

投机解码用小模型（draft model）快速生成候选 tokens，然后用大模型（target model）验证，从而加速推理。

```
Normal Decode:    Target模型每次生成1个token  (慢)
Spec Decode:      Draft模型一次生成K个候选 → Target模型一次验证K个  (快)

step()
  ├─ scheduler.schedule() → SchedulerOutput (含 draft tokens)
  ├─ executor.execute_model() → 验证 draft tokens, 接受/拒绝
  └─ scheduler.update_from_output()
       └─ update_draft_token_ids()  # 下一轮的候选 tokens
```

支持的 draft 来源：
- **Eagle** ([spec_decode/eagle.py](vllm/v1/spec_decode/eagle.py)): 用模型的 hidden states 训练草稿头
- **Medusa** ([spec_decode/medusa.py](vllm/v1/spec_decode/medusa.py)): 多个草稿头并行预测
- **N-gram** ([spec_decode/ngram_proposer.py](vllm/v1/spec_decode/ngram_proposer.py)): 基于已生成文本的 n-gram 匹配
- **Draft Model** ([spec_decode/draft_model.py](vllm/v1/spec_decode/draft_model.py)): 独立的小模型
- **Suffix Decoding** ([spec_decode/suffix_decoding.py](vllm/v1/spec_decode/suffix_decoding.py)): 基于后缀匹配

---

## 4. 关键机制深入

### 4.1 Chunked Prefill（分块预填充）

**问题**: 长 prompt 的 prefill 计算量大，如果把整个 prompt 一次性完成会阻塞其他 decode 请求。

**解决方案**: 将长 prompt 切成多个 chunk，每个 iteration 处理一个 chunk。

```
请求 "Hello world, this is a very long prompt..."
  │
  ├─ Iter 1: prefill "Hello world, this is"         (chunk_size=6)
  ├─ Iter 2: prefill " a very long prompt..."       (chunk_size=5)
  ├─ Iter 3: decode token #1
  ├─ Iter 4: decode token #2
  └─ ...
```

**关键**: chunked prefill 通过 `Scheduler` 来决定每个 chunk 的大小，与前缀缓存配合可以实现极高的效率。

### 4.2 Prefix Caching（前缀缓存）

**问题**: 很多请求共享相同的前缀（system prompt, few-shot examples, 多轮对话历史）。

**解决方案**: 将 KV Cache blocks 的内容哈希后缓存在 `BlockHashToBlockMap` 中。

```
请求A: "System: You are helpful. User: Hi"  → 计算完，blocks 内容哈希入库
请求B: "System: You are helpful. User: Bye" → "System: You are helpful. " 命中缓存！
                                              num_computed_tokens = 已缓存的 token 数
                                              这些 blocks 不需要重新计算
```

**核心实现**:
- `BlockHashToBlockMap` ([block_pool.py](vllm/v1/core/block_pool.py)): 哈希到 block 的映射
- `block_hasher` ([core.py](vllm/v1/engine/core.py)): 计算每个 block 的内容哈希
- Ref counting: 多个请求可以共享同一个 block

### 4.3 Continuous Batching（连续批处理）

**问题**: 传统方法是等整个 batch 完成才处理新 batch，导致 GPU 利用率低。

**解决方案**: 每个 iteration 都可以加入新请求或移除完成请求。

```
传统 batching:     [A, B, C] → 等全部完成 → [D, E, F]
Continuous:        每步动态调整 batch 组成
                   Iter 1: [A(prefill), B(decode), C(decode)]
                   Iter 2: [A(decode), B(decode), D(prefill)]  ← D 加入，C 完成退出
                   Iter 3: [A(decode), D(decode), E(prefill)]  ← B 完成退出
```

vLLM 的 Scheduler 在每次 `schedule()` 中自然实现了这一点。

### 4.4 PagedAttention

这是 vLLM 最著名的贡献。将 KV Cache 像操作系统的虚拟内存一样管理：

```
传统 KV Cache:    连续的 tensor [seq_len, kv_dim]  → 碎片化严重, 无法共享
PagedAttention:   KV Cache = 多个固定大小的 Block
                  Block_table = [block_id_1, block_id_2, ...]
                  不同序列可以共享相同 block (前缀缓存)
```

**Block Table** 是每个请求持有的 KV cache 地址映射表，类似于操作系统的页表。

---

## 5. 代码阅读路径建议

按优先级推荐的代码阅读顺序：

### Level 1: 理解整体流程 (必读)

```
1. vllm/entrypoints/llm.py              → 看 LLM.__init__ 和 generate 方法
2. vllm/v1/engine/async_llm.py          → 看 AsyncLLM.__init__ 和 generate
3. vllm/v1/engine/core.py               → 看 EngineCore.__init__ 和 step()
4. vllm/v1/core/sched/interface.py      → 理解 SchedulerInterface
5. vllm/v1/request.py                   → 理解 Request 生命周期
```

### Level 2: 深入执行流程 (核心)

```
6. vllm/v1/worker/gpu_model_runner.py   → execute_model(), prepare_input()
7. vllm/v1/attention/backends/flash_attn.py  → 最常用的 attention 实现
8. vllm/v1/sample/sampler.py            → 采样逻辑
9. vllm/v1/core/single_type_kv_cache_manager.py → KV Cache 分配/回收
10. vllm/v1/core/block_pool.py           → Block 级别的管理
```

### Level 3: 高级特性 (进阶)

```
11. vllm/v1/spec_decode/                → 投机解码
12. vllm/v1/structured_output/          → 结构化输出
13. vllm/v1/attention/backends/mla/     → DeepSeek MLA 实现
14. vllm/config/vllm.py                 → 完整配置解析
15. vllm/v1/core/sched/                 → 调度算法的完整实现
```

### 关键环境变量

```bash
VLLM_USE_V1=1                    # 使用 V1 引擎 (当前默认)
VLLM_ATTENTION_BACKEND=FLASH_ATTN # 指定 attention 后端
VLLM_CPU_GPU_OVERLAP=1           # CPU/GPU 计算重叠
VLLM_ENABLE_PREFIX_CACHING=1     # 启用前缀缓存
VLLM_USE_PRECOMPILED=1           # 使用预编译的 CUDA 扩展
```

### 调试入口

```python
# 最小化示例，帮助理解流程
from vllm import LLM, SamplingParams

llm = LLM(
    model="meta-llama/Llama-3.2-1B",
    enforce_eager=True,          # 禁用 CUDA Graph，方便调试
    disable_custom_all_reduce=True,
    max_num_seqs=2,
    gpu_memory_utilization=0.5,
)
outputs = llm.generate(
    ["Hello, how are you?"],
    SamplingParams(temperature=0, max_tokens=10),
)
print(outputs[0].outputs[0].text)
```

---

## 后续学习建议

1. **先跑通一个例子**: 用上面的最小化代码，在代码里打断点，跟踪 `step()` 的完整流程
2. **阅读 Scheduler 代码**: 这是 vLLM 智能调度的核心，理解它就能理解 vLLM 为什么高效
3. **深入 Attention Backend**: 选择一个 backend（推荐 flash_attn），理解它如何接收 metadata 并计算
4. **看 Speculative Decoding**: 理解 draft-verify 机制如何实现无损加速
5. **关注 KV Cache 管理**: 最复杂的显存管理逻辑，涉及分配、回收、前缀缓存、抢占
