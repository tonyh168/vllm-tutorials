# vLLM Scheduler 详解

> 调度器是 vLLM 最核心的组件。所有"智能"——continuous batching、chunked prefill、prefix caching、preemption——都在这里决策。本文基于 V1 引擎深入剖析调度器的设计。
>
> **前提**: 建议先阅读 [vLLM 核心组件快速入门](vllm_core_guide.md)。

---

## 目录

1. [调度器在架构中的位置](#1-调度器在架构中的位置)
2. [请求状态机](#2-请求状态机)
3. [调度核心：schedule() 方法](#3-调度核心schedule-方法)
4. [调度策略全景](#4-调度策略全景)
5. [关键机制详解](#5-关键机制详解)
6. [update_from_output：状态更新](#6-update_from_output状态更新)
7. [异步调度器 (AsyncScheduler)](#7-异步调度器-asyncscheduler)
8. [配置参数速查](#8-配置参数速查)
9. [调优指南](#9-调优指南)

---

## 1. 调度器在架构中的位置

```
EngineCore.step()
  │
  ├─ 1. scheduler.schedule()          → SchedulerOutput
  │     ├─ 调度所有 RUNNING 请求
  │     ├─ 准入 WAITING 请求
  │     └─ 必要时执行 preemption
  │
  ├─ 2. executor.execute_model(...)    → ModelRunnerOutput
  │     └─ GPU 上执行模型前向 + 采样
  │
  └─ 3. scheduler.update_from_output() → EngineCoreOutputs
        ├─ 更新每个 Request 的状态
        ├─ 检查停止条件
        └─ 释放已完成请求的 KV Cache
```

**调度器本身不执行任何 GPU 计算**——它只做决策。核心文件：

| 文件 | 职责 |
|------|------|
| [vllm/v1/core/sched/scheduler.py](vllm/v1/core/sched/scheduler.py) | 主调度器实现（~2650 行） |
| [vllm/v1/core/sched/async_scheduler.py](vllm/v1/core/sched/async_scheduler.py) | 异步调度器（继承 Scheduler） |
| [vllm/v1/core/sched/interface.py](vllm/v1/core/sched/interface.py) | 抽象接口 + PauseState |
| [vllm/v1/core/sched/output.py](vllm/v1/core/sched/output.py) | SchedulerOutput / NewRequestData |
| [vllm/v1/core/sched/request_queue.py](vllm/v1/core/sched/request_queue.py) | 请求队列（FCFS / Priority） |
| [vllm/v1/core/sched/utils.py](vllm/v1/core/sched/utils.py) | check_stop / repetition detection |
| [config/scheduler.py](vllm/config/scheduler.py) | SchedulerConfig 配置定义 |

---

## 2. 请求状态机

每个 `Request` 经历以下生命周期。状态定义见 [vllm/v1/request.py:323-339](vllm/v1/request.py#L323-L339)：

```
                    ┌──────────────┐
                    │   WAITING    │ ◄── 新请求到达
                    └──────┬───────┘
                           │ schedule() 准入，KV Cache 分配成功
                           ▼
         ┌─────────────────────────────────┐
         │            RUNNING              │
         │  (每轮 schedule 分配 tokens)      │
         └────┬──────────┬────────┬────────┘
              │          │        │
    资源不足时  │          │        │  满足停止条件
    抢占        │          │        │  (EOS, max_tokens, stop_string...)
              ▼          │        ▼
      ┌──────────┐       │  ┌─────────────────┐
      │PREEMPTED │       │  │ FINISHED_STOPPED │
      └────┬─────┘       │  │ FINISHED_LENGTH  │
           │             │  │ FINISHED_ABORTED │
           │ (放回 waiting│  │ FINISHED_ERROR   │
           │  队列头部)   │  │ FINISHED_REPETITION│
           ▼             │  └─────────────────┘
      ┌──────────┐       │
      │  WAITING  │       │
      └──────────┘       │
                         │
    特殊中间状态：         │
    ┌──────────────────────────────┐
    │ WAITING_FOR_REMOTE_KVS       │ ← P/D 分离，等待远程 KV 加载
    │ WAITING_FOR_STREAMING_REQ    │ ← streaming 请求等待后续输入
    │ WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR │ ← 等待结构化输出语法编译
    └──────────────────────────────┘
```

**关键判断**:
- `RequestStatus.is_finished(status)`: status > PREEMPTED 即为终态
- PREEMPTED 不等于终态——被抢占的请求会重新进入 WAITING 队列，`num_computed_tokens = 0`，从头开始

### 停止条件检查

```python
# vllm/v1/core/sched/utils.py:94-130
def check_stop(request, max_model_len):
    # 1. min_tokens 未达到 → 不停
    if num_output_tokens < min_tokens: return False

    # 2. EOS token → FINISHED_STOPPED
    if last_token_id == eos_token_id: return True

    # 3. 自定义 stop_token_ids → FINISHED_STOPPED
    if last_token_id in stop_token_ids: return True

    # 4. 达到 max_model_len 或 max_tokens → FINISHED_LENGTH_CAPPED
    if num_tokens >= max_model_len or num_output_tokens >= max_tokens: return True

    # 5. 检测到重复模式 → FINISHED_REPETITION
    if repetition_detection and has_repeating_pattern(...): return True

    return False
```

---

## 3. 调度核心：schedule() 方法

`schedule()` 是整个系统的"心跳"，每次调用产生一个 **SchedulerOutput**。核心文件：[vllm/v1/core/sched/scheduler.py:388-1124](vllm/v1/core/sched/scheduler.py#L388-L1124)。

### 3.1 统一调度模型

```python
# scheduler.py:390-399  (原作者注释)
# There's no "decoding phase" nor "prefill phase" in the scheduler.
# Each request just has num_computed_tokens and num_tokens_with_spec.
# At each step, the scheduler tries to assign tokens to the requests
# so that each request's num_computed_tokens can catch up its
# num_tokens_with_spec.
```

**核心理念**: 不区分 prefill/decode 阶段。每个 request 只有一个目标——让 `num_computed_tokens` 追上 `num_tokens_with_spec`。

```
request.num_tokens_with_spec = len(prompt_token_ids)
                             + len(output_token_ids)
                             + len(spec_token_ids)   # 投机解码

request.num_computed_tokens = 已计算（或已缓存）的 tokens 数

本轮分配 tokens = num_tokens_with_spec - num_computed_tokens
                 (受限 chunk size 和 token_budget)
```

这意味着 chunked prefill 和 speculative decoding 天然被统一建模。

### 3.2 调度流程：三阶段

```
schedule()
  │
  ├─ 阶段 1: 调度 RUNNING 请求 ──────────────────────────────
  │   for req in self.running:
  │     1. 跳过不需要新计算的请求（已达 max_tokens 等）
  │     2. 跳过 decode-throttle 受限的请求（PP+async）
  │     3. 跳过 DP prefill 节流下的 prefill chunk
  │     4. 计算 num_new_tokens (受 long_prefill_threshold, token_budget 限制)
  │     5. 调度 encoder inputs (多模态)
  │     6. kv_cache_manager.allocate_slots() ← 可能触发 preemption
  │     7. 记录到 scheduled_running_reqs
  │
  ├─ 阶段 2: 准入 WAITING 请求 ──────────────────────────────
  │   for req in waiting_queue:
  │     1. 检查约束: max_num_running_reqs, max_loras
  │     2. 查询 prefix caching 命中 (local + remote)
  │     3. 计算 num_new_tokens
  │     4. kv_cache_manager.allocate_slots()
  │     5. 请求状态: WAITING/PREEMPTED → RUNNING
  │     6. 记录到 scheduled_new_reqs / scheduled_resumed_reqs
  │
  └─ 阶段 3: 构造 SchedulerOutput ─────────────────────────
     - NewRequestData (新增请求的详细信息)
     - CachedRequestData (running 请求的复用信息)
     - block_table (每个请求的 KV cache block ids)
     - num_scheduled_tokens (每个请求分配了多少 tokens)
```

### 3.3 SchedulerOutput 结构

见 [vllm/v1/core/sched/output.py](vllm/v1/core/sched/output.py):

```python
@dataclass
class SchedulerOutput:
    # 本轮调度的 token 数 {req_id: num_tokens}
    num_scheduled_tokens: dict[str, int]

    # 新准入请求的完整信息
    scheduled_new_reqs: list[NewRequestData]

    # 本轮被调度的 running 请求（复用已有 KV Cache）
    scheduled_cached_reqs: CachedRequestData

    # 投机解码相关
    scheduled_spec_decode_tokens: dict[str, list[int]]

    # 结构化输出 grammar bitmask
    has_structured_output_requests: bool = False

    # 本轮 token 总数
    total_num_scheduled_tokens: int

    # KV Connector metadata (P/D 分离)
    kv_connector_metadata: KVConnectorMetadata | None = None
```

### 3.4 调度约束条件

```python
# scheduler.py:107-114
max_num_running_reqs = scheduler_config.max_num_seqs       # 最大并发请求数

max_num_scheduled_tokens = (
    scheduler_config.max_num_scheduled_tokens               # 每步最大 token 数
    if scheduler_config.max_num_scheduled_tokens is not None
    else scheduler_config.max_num_batched_tokens
)

# schedule() 中被检查的约束:
# 1. token_budget: 每步 token 总数上限
# 2. max_num_running_reqs: 运行中请求数上限
# 3. max_loras: LoRA 适配器数量上限
# 4. KV Cache blocks: 显存容量约束
# 5. encoder_compute_budget: 多模态 encoder 计算预算
```

---

## 4. 调度策略全景

### 4.1 请求排队策略 (Scheduling Policy)

| 策略 | 实现 | 配置值 |
|------|------|--------|
| **FCFS** (默认) | `FCFSRequestQueue` (deque) — 按到达顺序，先到先服务 | `policy="fcfs"` |
| **Priority** | `PriorityRequestQueue` (min-heap) — 按 `(priority, arrival_time)` 排序，值越小越优先 | `policy="priority"` |

```python
# FCFS: 简单的 deque
class FCFSRequestQueue(deque):
    def add_request(self, request): self.append(request)
    def pop_request(self): return self.popleft()

# Priority: heap 实现
class PriorityRequestQueue:
    def add_request(self, request):
        heapq.heappush(self._heap, request)
    def pop_request(self):
        return heapq.heappop(self._heap)
```

**两个队列的交织**: 调度器维护两个队列：
- `self.waiting`: 常规等待请求
- `self.skipped_waiting`: 被跳过的请求（等待 remote KV、grammar 编译、streaming 输入等）

在 FCFS 模式下，`skipped_waiting` 会被优先检查（尝试 promote 阻塞状态），然后才是 `waiting`。Priority 模式下则比较两个队列头部的优先级。

### 4.2 Continuous Batching（连续批处理）

这是"不做什么"的策略——**不**等整个 batch 完成。每个 iteration 都可以：
- 加入新请求（只要资源允许）
- 移除已完成请求

体现在 `schedule()` 的 while 循环中：遍历 `running` 列表，每个请求独立决定是否调度、分配多少 tokens。

### 4.3 Chunked Prefill（分块预填充）

将长 prompt 的计算分摊到多个 iteration，避免 prefill 阻塞 decode。

**关键参数**:

| 参数 | 默认值 | 作用 |
|------|--------|------|
| `enable_chunked_prefill` | `True` | 总开关 |
| `long_prefill_token_threshold` | `0` | 长 prompt 阈值，超过此值的 prompt 每步最多处理 `threshold` 个 tokens。0 表示不限制 |
| `max_num_partial_prefills` | `1` | 最多同时进行 chunked prefill 的请求数 |
| `max_long_partial_prefills` | `1` | 长 prompt 中最多同时 prefill 的数量 |
| `disable_chunked_mm_input` | `False` | 是否允许多模态输入的 chunk |

**长短 prompt 区分** (长短队列机制):

```python
# scheduler.py:470-471, 817-819
if 0 < long_prefill_token_threshold < num_new_tokens:
    num_new_tokens = long_prefill_token_threshold
```

`max_long_partial_prefills` < `max_num_partial_prefills` 时，**短 prompt 可以插队**，改善 TTFT (Time To First Token)。

**多模态 chunk 对齐**:

```python
# scheduler.py:1394-1406
if disable_chunked_mm_input
   and num_computed_tokens < start_pos
   and (num_computed_tokens + num_new_tokens) < (start_pos + num_encoder_tokens):
    # 回退：不切开一个 image/audio embedding
    num_new_tokens = max(0, start_pos - num_computed_tokens)
    break
```

### 4.4 Preemption（抢占）

当 KV Cache 不足时，踢出一个或多个 running 请求，释放其 blocks。

```python
# scheduler.py:1131-1152
def _preempt_request(self, request, timestamp):
    self._free_request_blocks(request)          # 释放所有 KV Cache blocks
    request.status = RequestStatus.PREEMPTED
    request.num_computed_tokens = 0             # 归零，下次从头计算
    request.num_preemptions += 1
    self.waiting.prepend_request(request)       # 放回队头
```

**抢占策略与 SchedulingPolicy 联动**:

```python
# scheduler.py:538-566
if self.policy == SchedulingPolicy.PRIORITY:
    # Priority 模式: 踢掉优先级最低的 (max priority value)
    preempted_req = max(self.running, key=lambda r: (r.priority, r.arrival_time))
else:
    # FCFS 模式: 踢掉最近加入的 (pop 尾部)
    preempted_req = self.running.pop()

self._preempt_request(preempted_req, scheduled_timestamp)
```

**特殊处理——自抢占**: 如果被踢的恰好是当前正在尝试调度的请求：
```python
if preempted_req == request:
    break  # 没有更多可踢的了，放弃调度这个请求
```

**运行中请求的 prefill-抢占恢复**: 如果被抢占的请求**已经**在 `scheduled_running_reqs` 中（即本轮已经给它分配了资源），需要撤回：
```python
if preempted_req in scheduled_running_reqs:
    scheduled_running_reqs.remove(preempted_req)
    token_budget += num_scheduled_tokens.pop(preempted_req_id)   # 恢复 token budget
    req_to_new_blocks.pop(preempted_req_id)                      # 释放 blocks
    encoder_compute_budget += num_embeds_to_restore              # 恢复 encoder budget
```

### 4.5 Prefix Caching（前缀缓存）

在准入新请求时，检查是否有可复用的 KV Cache blocks。

**两层缓存查询**:

```
请求 token sequence: [A] [B] [C] [D] [E] [F]   (每个 [·] 是一个 block)
                         │                 │
                    ┌────┴────┐       ┌────┴────┐
                    │ 本地命中  │       │ 远端命中  │
                    └────┬────┘       └────┬────┘
                         ▼                 ▼
               BlockHashToBlockMap    KVConnector
               (内容哈希匹配)          (P/D 分离架构)
```

```python
# scheduler.py:677-751
# 1. 本地缓存查询
new_computed_blocks, num_new_local_computed_tokens = (
    self.kv_cache_manager.get_computed_blocks(request)
)

# 2. 远程缓存查询 (如果有 KVConnector)
if self.connector is not None:
    ext_tokens, load_kv_async = self.connector.get_num_new_matched_tokens(
        request, num_new_local_computed_tokens
    )
    num_external_computed_tokens = ext_tokens

# 3. 合计
num_computed_tokens = num_new_local_computed_tokens + num_external_computed_tokens
```

**异步加载**: 如果 `load_kv_async=True`（需要从远端拉 KV），请求进入 `WAITING_FOR_REMOTE_KVS` 状态，不占用 running 位置，而是等待异步传输完成。

### 4.6 Watermark（水位线）

```python
# config/scheduler.py:146-151
watermark: float = 0.0   # [0.0, 1.0)，0.0 表示不启用
```

在 KV Cache 内部，保留一定比例的空闲 blocks 作为"安全余量"。当空闲 blocks 占比低于 watermark 时，**拒绝新请求准入**（waiting 队列中的请求不会被调入 running）。

**作用**: 避免 GPU 显存紧张 → 重复抢占 → 重复计算的 "thrashing" 恶性循环。

### 4.7 Full ISL Reservation（完整序列长度预检）

```python
# config/scheduler.py:140-144
scheduler_reserve_full_isl: bool = True
```

- `True`（默认）: 准入前检查**整个 prompt** 所需 blocks 是否能在 KV Cache 中一次性放下
- `False`: 每个 chunk 单独检查，可能导致后期显存不足而抢占

这体现在 `kv_cache_manager.allocate_slots()` 的 `full_sequence_must_fit` 参数中。

### 4.8 DP Prefill Balancing（数据并行预填充均衡）

当使用 Data Parallelism (DP > 1) 时：

```
DP Rank 0: prefill req A chunk1, decode req B, C
DP Rank 1: prefill req A chunk2, decode req B, C
           ↑ 两个 rank 的 prefill 需要对齐！
```

**`prefill_schedule_interval=N`**: 每 N 步才允许一次新 prefill 准入，确保各 DP rank 对齐。

**Throttle 机制**:

```python
# scheduler.py:426-463
defer_prefills = (
    throttle_prefills and not self.prefill_capacity_bound
) and any(not r.is_prefill_chunk for r in self.running)
# throttle_prefills: EngineCore 传入，非 cadence-aligned step 为 True
# prefill_capacity_bound: 上次 prefill 是否耗尽了 waiting 队列
```

- 非 cadence step → 推迟 prefill chunk，只做 decode
- 如果 prefill 容量已饱和 (`prefill_capacity_bound = True`) → 取消节流
- 这能减少不同 DP rank 间的 step 耗时差异，降低 AllReduce 等待时间

### 4.9 Async Scheduling（异步调度）

```python
# config/scheduler.py:158-161
async_scheduling: bool | None = None  # None = 自动判断
```

异步调度器 (AsyncScheduler) 继承 Scheduler，核心差异：

**Output Placeholders**:

```python
# async_scheduler.py:38-44
# 不等模型实际输出，先用占位符推进计数
request.num_output_placeholders += 1 + cur_num_spec_tokens
request.spec_token_ids = [-1] * num_spec_tokens  # 占位符
```

**Pipeline Parallelism Decode Throttle**:

```python
# async_scheduler.py:49
request.next_decode_eligible_step = self.current_step + self.pp_size
# V2+PP+async 场景: 同一请求两次 decode 间隔 ≥ pp_size
# 保证 worker 侧 token broadcast slot 对齐
```

**Stale Output Discard**: 当请求被 force-preempt 时，之前发出去的异步调用还在 GPU 上运行。回调时需要有机制丢弃这些"过期"输出：

```python
# async_scheduler.py:54-58
if request.async_tokens_to_discard > 0:
    request.async_tokens_to_discard -= 1
    return [], False  # 丢弃
```

### 4.10 Structured Output（结构化输出）

```python
# scheduler.py:1464-1486
def get_grammar_bitmask(self, scheduler_output) -> GrammarOutput | None:
    # 为非 prefill 的 structured output 请求生成 grammar bitmask
    # bitmask 限制下个 token 只能从合法的 token 集合中选择
    for req_id in scheduler_output.num_scheduled_tokens:
        if req.use_structured_output and not req.is_prefill_chunk:
            structured_output_request_ids.append(req_id)

    bitmask = self.structured_output_manager.grammar_bitmask(...)
    # bitmask shape: [num_requests, vocab_size]
```

### 4.11 Pause / Elastic EP

```python
# scheduler.py:408-411
if self._pause_state == PauseState.PAUSED_ALL:
    token_budget = 0   # 不调度任何新 tokens

# 准入 WAITING 请求时也检查
if self._pause_state == PauseState.UNPAUSED:
    # 正常准入
```

```python
# interface.py:22-33
class PauseState(IntEnum):
    UNPAUSED = 0    # 正常
    PAUSED_NEW = 1  # 不停新请求，不接新请求
    PAUSED_ALL = 2  # 完全暂停
```

用于 Elastic EP (弹性扩展) 场景：当需要 scale up/down 时，暂停调度以安全迁移 KV Cache。

---

## 5. 关键机制详解

### 5.1 调度约束的优先级

```
schedule() 中的约束检查顺序 (最优先 → 最后):

1. PauseState                  → PAUSED_ALL 直接 token_budget=0
2. max_tokens / max_model_len  → 请求已完成，跳过
3. next_decode_eligible_step   → PP+async decode throttle
4. DP prefill defer            → prefill 节流
5. long_prefill_threshold      → chunk size 上限
6. token_budget                → 全局 token 预算
7. Encoder budget/cache        → 多模态约束
8. KV Cache allocation         → 显存约束 (可能触发 preemption)
9. max_num_running_reqs        → 并发数限制 (仅 waiting → running 时)
10. max_loras                  → LoRA 限制
```

### 5.2 allocate_slots 的决策树

`KV Cache Manager.allocate_slots()` 是调度中最关键的一步：

```
allocate_slots(request, num_new_tokens, ...)
  │
  ├─ 有 prefix caching 命中?
  │   └─ Yes → 复用命中 blocks, 只分配新 blocks
  │
  ├─ full_sequence_must_fit?
  │   └─ Yes → 检查整个序列是否放得下
  │
  ├─ 空闲 blocks 够用?
  │   ├─ Yes → 分配, 返回 KVCacheBlocks
  │   └─ No  → 尝试 eviction (LRU)
  │            ├─ 有可 evict 的 → evict, 分配
  │            └─ 没有 → 返回 None (触发 preemption)
  │
  └─ 返回 KVCacheBlocks 或 None
```

### 5.3 Prefill Stats 追踪

```python
# scheduler.py:767-773
if request.prefill_stats is not None:
    request.prefill_stats.set(
        num_prompt_tokens=request.num_prompt_tokens,
        num_local_cached_tokens=num_new_local_computed_tokens,    # 本地缓存命中数
        num_external_cached_tokens=num_external_computed_tokens,  # 远端缓存命中数
    )
```

这提供了对 prefix caching 效果的精确度量。

### 5.4 Streaming Session

```python
# scheduler.py:1202-1243
def _update_request_as_session(self, session, update):
    # 1. 保留已计算但未输出的 tokens
    kept_output_tokens = session._all_token_ids[
        session.num_prompt_tokens : num_computed_tokens
    ]
    # 2. 将 kept tokens 追加到 prompt
    session.prompt_token_ids.extend(kept_output_tokens)
    # 3. 追加新到达的 prompt tokens
    session.prompt_token_ids.extend(update.prompt_token_ids)
    # 4. 更新 block_hashes
    session.update_block_hashes()
    # 5. status: WAITING_FOR_STREAMING_REQ → WAITING
    session.status = RequestStatus.WAITING
```

---

## 6. update_from_output：状态更新

`update_from_output()` 在模型执行后调用。核心代码：[scheduler.py:1488-1827](vllm/v1/core/sched/scheduler.py#L1488-L1827)。

### 6.1 处理流程

```
update_from_output(scheduler_output, model_runner_output)
  │
  ├─ 1. 处理 deferred block frees (异步调度)
  │
  ├─ 2. 处理 KV connector 加载失败 (重新计算)
  │     _handle_invalid_blocks() → 调整 num_computed_tokens
  │
  ├─ 3. 遍历 num_scheduled_tokens 的每个请求:
  │     ├─ 跳过已完成的 (异步 abort)
  │     ├─ 处理 speculative decoding 接受/拒绝
  │     │   num_computed_tokens -= num_rejected
  │     │   num_output_placeholders -= num_rejected
  │     ├─ 释放 encoder inputs
  │     ├─ _update_request_with_output():
  │     │   ├─ 追加 new_token_ids 到 output_token_ids
  │     │   ├─ check_stop()
  │     │   └─ 返回 (有效 tokens, 是否停止)
  │     ├─ 结构化输出 grammar accept
  │     ├─ 停止处理 (_handle_stopped_request):
  │     │   ├─ resumable → 等待 streaming input
  │     │   └─ non-resumable → _free_request()
  │     └─ 提取 logprobs
  │
  └─ 4. 返回 EngineCoreOutputs
```

### 6.2 Speculative Decoding 的接受/拒绝

```python
# scheduler.py:1572-1599
scheduled_spec_token_ids = scheduler_output.scheduled_spec_decode_tokens.get(req_id)
if scheduled_spec_token_ids:
    num_draft_tokens = len(scheduled_spec_token_ids)
    num_sampled = num_sampled_tokens_per_step       # 1 (normal) or 0 (diffusion)
    num_accepted = max(len(generated_token_ids) - num_sampled, 0)
    num_rejected = num_draft_tokens - num_accepted
    request.num_computed_tokens -= num_rejected      # 回退被拒绝的 tokens
```

---

## 7. 异步调度器 (AsyncScheduler)

[async_scheduler.py](vllm/v1/core/sched/async_scheduler.py) 继承 `Scheduler`，只覆写了两个关键方法：

### 7.1 _update_after_schedule 的差异

标准 Scheduler 在模型**执行前**就调整 `num_computed_tokens`，AsyncScheduler 额外做了：

```python
# async_scheduler.py:19-49
# 1. 为 decode 请求添加 output_placeholders
request.num_output_placeholders += 1 + cur_num_spec_tokens

# 2. 设置 PP 步进限制
request.next_decode_eligible_step = self.current_step + self.pp_size

# 3. 设置 spec_token 占位符
request.spec_token_ids = [-1] * num_spec_tokens
```

### 7.2 _update_request_with_output 的差异

处理异步 force-preempt 导致的 stale 输出丢弃（见 [4.9 节](#49-async-scheduling异步调度)）。

### 7.3 什么时候使用 AsyncScheduler

`SchedulerConfig.get_scheduler_cls()` 逻辑：
```python
# config/scheduler.py:180-188
if scheduler_cls is None:
    if async_scheduling:              # 默认 None = 自动判断
        return AsyncScheduler
    return Scheduler
```

当存在以下特征时自动启用 async_scheduling：
- Pipeline parallelism (PP > 1)
- batch queue (max_concurrent_batches > 1)

---

## 8. 配置参数速查

所有参数定义见 [config/scheduler.py](vllm/config/scheduler.py)。

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `policy` | `"fcfs" \| "priority"` | `"fcfs"` | 请求排队策略 |
| `max_num_batched_tokens` | `int` | `2048` | 每 iteration 最大批处理 token 数 |
| `max_num_scheduled_tokens` | `int \| None` | `None` | 调度器每步最大 token 数，默认等于 `max_num_batched_tokens` |
| `max_num_seqs` | `int` | `128` | 最大并发请求数 |
| `enable_chunked_prefill` | `bool` | `True` | 是否启用分块预填充 |
| `max_num_partial_prefills` | `int` | `1` | 最多同时进行 chunked prefill 的请求数 |
| `max_long_partial_prefills` | `int` | `1` | 长 prompt 最多同时 prefill 数 |
| `long_prefill_token_threshold` | `int` | `0` | 长 prompt 阈值 (`0`=不限制) |
| `disable_chunked_mm_input` | `bool` | `False` | 是否禁止多模态输入 chunk |
| `scheduler_reserve_full_isl` | `bool` | `True` | 准入前检查整个序列是否放得下 |
| `watermark` | `float` | `0.0` | KV Cache 水位线比例 |
| `prefill_schedule_interval` | `int` | `1` | DP prefill 准入间隔 |
| `async_scheduling` | `bool \| None` | `None` | 异步调度开关（None=自动） |
| `scheduler_cls` | `str \| type \| None` | `None` | 自定义调度器类 |
| `stream_interval` | `int` | `1` | Streaming 缓冲区大小 |

---

## 9. 调优指南

### 9.1 场景推荐配置

| 场景 | 关键参数 |
|------|---------|
| **在线服务 (低延迟)** | `max_num_seqs` 不宜过大，`enable_chunked_prefill=True`，`long_prefill_token_threshold` 设较小值确保 prefill 不阻塞 decode |
| **离线批处理 (高吞吐)** | 增大 `max_num_batched_tokens` 和 `max_num_seqs`，`watermark=0` |
| **长文本/多轮对话** | `policy="fcfs"`，确保 `enable_chunked_prefill=True` + prefix caching (`VLLM_ENABLE_PREFIX_CACHING=1`) |
| **多模态 (图像/音频)** | `disable_chunked_mm_input=True` 防止 embedding 被截断 |
| **混合长短 prompt** | 设置 `max_long_partial_prefills` < `max_num_partial_prefills` 让短 prompt 插队 |

### 9.2 调试技巧

1. **观察调度统计**: 设置 `--enable-mfu-metrics` 查看 scheduler stats
2. **禁用 chunked prefill**: 如果想观察"最原始"的 continuous batching 行为：
   ```python
   scheduler_config={"enable_chunked_prefill": False}
   ```
3. **打印调度信息**: 设置环境变量 `VLLM_LOGGING_LEVEL=DEBUG` 可以看到每次 iteration 的统计
4. **追踪请求生命周期**: 每个 Request 有 `events` 列表，记录了 QUEUED → SCHEDULED → PREEMPTED 等事件的时间戳

### 9.3 常见问题

**Q: 为什么请求一直在 waiting 队列中？**
- 检查 KV Cache 是否满了（`watermark` 太高）
- 检查 `max_num_seqs` 是否已达上限
- 检查 `max_loras` 约束
- streaming 请求可能卡在 `WAITING_FOR_STREAMING_REQ`

**Q: 为什么频繁 preemption？**
- `watermark` 设置太低或为 0
- `scheduler_reserve_full_isl=False` 导致后期显存不足
- 并发过多，考虑增大 `gpu_memory_utilization`

**Q: TTFT 太高？**
- 检查 `long_prefill_token_threshold` 是否设置过大
- 考虑减小 `max_num_partial_prefills` 让更多 prefill chunk 尽快完成
- 确保 prefix caching 已启用
