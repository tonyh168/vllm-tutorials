# vLLM 插件机制详解

> 本文档深入解析 vLLM 的插件体系——它是如何让不同厂商（NVIDIA / AMD / Intel / TPU / CPU）以及第三方开发者在不修改核心代码的前提下，扩展 vLLM 的能力。

---

## 目录

1. [插件体系总览](#1-插件体系总览)
2. [插件发现与加载机制](#2-插件发现与加载机制)
3. [四大插件组详解](#3-四大插件组详解)
   - [3.1 Platform Plugins — 平台插件](#31-platform-plugins--平台插件)
     - [3.1.6 Platform 接口深度解析 ★](#316-platform-接口深度解析不只是元数据)
   - [3.2 General Plugins — 通用插件](#32-general-plugins--通用插件)
   - [3.3 IO Processor Plugins — 输入输出处理插件](#33-io-processor-plugins--输入输出处理插件)
   - [3.4 Stat Logger Plugins — 统计日志插件](#34-stat-logger-plugins--统计日志插件)
4. [厂商适配：需要实现什么](#4-厂商适配需要实现什么)
5. [最佳实践与示例](#5-最佳实践与示例)

---

## 1. 插件体系总览

vLLM 的插件机制基于 Python 标准库的 `importlib.metadata.EntryPoints`。一个外部包只需在 `pyproject.toml` 中声明入口点，即可被 vLLM 自动发现和加载——**无需修改 vLLM 核心代码**。

```
┌─────────────────────────────────────────────────────────────────┐
│                     vLLM 插件体系                                │
│                                                                  │
│   ┌──────────────────────────────────────────────────────────┐  │
│   │                  Entry Points (pyproject.toml)             │  │
│   │                                                          │  │
│   │  [project.entry-points."vllm.platform_plugins"]          │  │
│   │  [project.entry-points."vllm.general_plugins"]           │  │
│   │  [project.entry-points."vllm.io_processor_plugins"]      │  │
│   │  [project.entry-points."vllm.stat_logger_plugins"]       │  │
│   └──────────────────────────────────────────────────────────┘  │
│                              │                                    │
│         ┌────────────────────┼────────────────────┐              │
│         ▼                    ▼                    ▼              │
│  ┌──────────────┐   ┌──────────────┐   ┌──────────────┐         │
│  │ Platform     │   │ General      │   │ IO / Stat    │         │
│  │ Plugins      │   │ Plugins      │   │ Plugins      │         │
│  │ (芯片适配)    │   │ (模型/功能扩展) │   │ (数据处理)    │         │
│  └──────────────┘   └──────────────┘   └──────────────┘         │
│                                                                  │
│  加载时机:                                                       │
│  ┌───────────────────────────────────────────────────────────┐  │
│  │ Platform  —— 首次访问 current_platform 时 (延迟初始化)       │  │
│  │ General   —— EngineCore/Worker/ModelRegistry 启动时         │  │
│  │ IO Proc   —— 模型配置请求时 (按需)                          │  │
│  │ Stat Logger—— AsyncLLM 服务启动时                           │  │
│  └───────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
```

**核心文件**:

| 文件 | 职责 |
|------|------|
| [vllm/plugins/__init__.py](vllm/plugins/__init__.py) | 插件发现和加载的核心逻辑 |
| [vllm/platforms/__init__.py](vllm/platforms/__init__.py) | 平台解析 + 内置/外置 platform 插件的统一处理 |
| [vllm/plugins/io_processors/](vllm/plugins/io_processors/) | IO 处理器插件接口和加载 |
| [vllm/plugins/lora_resolvers/](vllm/plugins/lora_resolvers/) | LoRA 解析器插件 (通过 General Plugins 注册) |

---

## 2. 插件发现与加载机制

### 2.1 入口点组 (Entry Point Groups)

定义在 [vllm/plugins/__init__.py:14-22](vllm/plugins/__init__.py#L14-L22):

```python
# 通用插件 — 在 EngineCore、Worker、ModelRegistry 启动时加载
DEFAULT_PLUGINS_GROUP = "vllm.general_plugins"

# IO 处理器插件 — 仅 process0 加载，处理模型特定的输入输出
IO_PROCESSOR_PLUGINS_GROUP = "vllm.io_processor_plugins"

# 平台插件 — 所有进程加载，决定 current_platform
PLATFORM_PLUGINS_GROUP = "vllm.platform_plugins"

# 统计日志插件 — 仅 process0 加载，自定义监控/日志输出
STAT_LOGGER_PLUGINS_GROUP = "vllm.stat_logger_plugins"
```

### 2.2 插件加载函数

`load_plugins_by_group(group)` 是核心加载函数：

```python
# vllm/plugins/__init__.py:28-66
def load_plugins_by_group(group: str) -> dict[str, Callable[[], Any]]:
    """加载指定组下的所有插件"""

    # 1. 用 importlib.metadata.entry_points 发现所有注册的插件
    discovered_plugins = entry_points(group=group)

    # 2. 受 VLLM_PLUGINS 环境变量控制白名单
    #    - VLLM_PLUGINS 未设置 → 加载所有发现的插件
    #    - VLLM_PLUGINS="plugin_a,plugin_b" → 只加载指定的
    allowed_plugins = envs.VLLM_PLUGINS

    # 3. 逐个调用 plugin.load() 实例化
    for plugin in discovered_plugins:
        if allowed_plugins is None or plugin.name in allowed_plugins:
            func = plugin.load()           # 调用注册的工厂函数
            plugins[plugin.name] = func    # {plugin_name: factory_function}

    return plugins
```

**关键设计点**:
- 每个插件注册的必须是一个**工厂函数**（返回实际类名或直接注册）
- `VLLM_PLUGINS` 环境变量可以精确控制加载哪些插件
- 加载失败不致命——`logger.exception` 后继续

### 2.3 插件白名单控制

```bash
# 加载所有已安装的插件 (默认)
VLLM_PLUGINS= vllm serve ...

# 只加载指定的插件
VLLM_PLUGINS=my_platform,my_logger vllm serve ...
```

### 2.4 注册插件的方式

第三方包在自己的 `pyproject.toml` 中声明入口点：

```toml
[project.entry-points."vllm.platform_plugins"]
my_vendor_platform = "my_package.plugin:register_my_platform"

[project.entry-points."vllm.general_plugins"]
my_model = "my_package.plugin:register_my_model"
```

**vLLM 自身的插件注册** (内置):

```toml
# vllm/pyproject.toml:46-48
[project.entry-points."vllm.general_plugins"]
lora_filesystem_resolver = "vllm.plugins.lora_resolvers.filesystem_resolver:register_filesystem_resolver"
lora_hf_hub_resolver = "vllm.plugins.lora_resolvers.hf_hub_resolver:register_hf_hub_resolver"
```

---

## 3. 四大插件组详解

### 3.1 Platform Plugins — 平台插件

> **组名**: `vllm.platform_plugins`
> **加载时机**: 首次访问 `current_platform` 时（延迟初始化）
> **加载位置**: 所有进程 (process0, engine core, workers)
> **入口文件**: [vllm/platforms/__init__.py](vllm/platforms/__init__.py)

#### 3.1.1 职责

决定 vLLM 当前在哪个硬件平台上运行。这是**厂商适配最重要的插件入口**。

#### 3.1.2 内置 vs 外置平台

```python
# vllm/platforms/__init__.py:202-208
builtin_platform_plugins = {
    "tpu":  tpu_platform_plugin,    # → TpuPlatform
    "cuda": cuda_platform_plugin,   # → CudaPlatform
    "rocm": rocm_platform_plugin,   # → RocmPlatform
    "xpu":  xpu_platform_plugin,    # → XPUPlatform
    "cpu":  cpu_platform_plugin,    # → CpuPlatform / ZenCpuPlatform
}
```

**内置平台**直接硬编码在 vLLM 源码中，每个是一个自动检测函数。

**外置平台**通过 entry point 注册，完全不需要修改 vLLM 源码。

#### 3.1.3 平台解析流程

[platforms/__init__.py:211-251](vllm/platforms/__init__.py#L211-L251):

```python
def resolve_current_platform_cls_qualname() -> str:
    # Step 1: 加载外置平台插件
    platform_plugins = load_plugins_by_group(PLATFORM_PLUGINS_GROUP)

    # Step 2: 依次尝试所有插件 (内置 + 外置)
    # 每个插件是一个工厂函数，返回平台类名或 None
    for name, func in chain(builtin_platform_plugins.items(), platform_plugins.items()):
        platform_cls_qualname = func()   # 调用工厂函数
        if platform_cls_qualname is not None:
            activated_plugins.append(name)

    # Step 3: 优先级规则
    # - 外置平台优先 (OOT)
    # - 最多激活一个平台
    if 激活了外置平台:
        return 外置平台的类名
    elif 激活了内置平台:
        return 内置平台的类名
    else:
        return "UnspecifiedPlatform"  # 兜底
```

**关键规则**:
1. 内置和外置按顺序尝试，**外置优先**
2. 不能同时激活多个平台（会报 RuntimeError）
3. `current_platform` 是**延迟初始化**的——首次 `import vllm.platforms.current_platform` 时才解析

#### 3.1.4 内置平台检测函数示例

```python
# CUDA 检测 (vllm/platforms/__init__.py:59-107)
def cuda_platform_plugin() -> str | None:
    try:
        pynvml = import_pynvml()
        pynvml.nvmlInit()
        if pynvml.nvmlDeviceGetCount() > 0 and not cpu_build:
            return "vllm.platforms.cuda.CudaPlatform"
    except Exception:
        # 检测 Jetson 等特殊设备
        if cuda_is_jetson():
            return "vllm.platforms.cuda.CudaPlatform"
    return None  # 未检测到 CUDA → 返回 None

# ROCm 检测 (vllm/platforms/__init__.py:110-128)
def rocm_platform_plugin() -> str | None:
    try:
        import amdsmi
        amdsmi.amdsmi_init()
        if len(amdsmi.amdsmi_get_processor_handles()) > 0:
            return "vllm.platforms.rocm.RocmPlatform"
    except Exception:
        pass
    return None
```

#### 3.1.5 厂商作为外置平台注册

```toml
# 第三方 package 的 pyproject.toml
[project.entry-points."vllm.platform_plugins"]
my_chip = "my_vendor_vllm.platform:detect_my_platform"
```

```python
# my_vendor_vllm/platform.py
def detect_my_platform() -> str | None:
    """检测是否为我的芯片。是 → 返回平台类名，否 → 返回 None"""
    try:
        import my_chip_sdk
        if my_chip_sdk.device_count() > 0:
            return "my_vendor_vllm.platform:MyChipPlatform"
    except Exception:
        pass
    return None


class MyChipPlatform(Platform):
    _enum = PlatformEnum.OOT         # Out-Of-Tree
    device_name = "my_chip"
    device_type = "my_chip"
    dispatch_key = "MyChip"
    dist_backend = "my_chip_ccl"     # 厂商通信后端
    supported_quantization = ["awq", "fp8"]
    supported_dtypes = [torch.bfloat16, torch.float16]
```

#### 3.1.6 Platform 接口深度解析：不只是元数据

> `Platform` 是一个**策略类 (Strategy Pattern)**，除元数据外还包含 40+ 个方法，定义了 vLLM 与硬件交互的**全部行为**。
> 接口定义在 [vllm/platforms/interface.py](vllm/platforms/interface.py)。

**接口分类一览：**

```
Platform 基类
│
├── 类属性（元数据）         ← 3.1.5 展示的部分
├── 硬件查询                 ← 获取设备信息
├── 设备控制                 ← 操作硬件
├── 算子/后端选择 ★         ← 核心：选 attention、通信、编译后端
├── 能力查询 ★              ← 告诉上层什么能做、什么不能
├── 生命周期钩子             ← 介入启动流程
├── KV Cache / 内存管理      ← 显存操作
├── 分布式通信               ← 多卡/NIC 拓扑
└── 请求验证                 ← 校验模型/量化/参数兼容性
```

---

**① 硬件查询 — 获取设备信息**

这些方法让上层代码无需 `import pynvml` / `import amdsmi` 等厂商 SDK，即可统一获取硬件参数。

```python
@classmethod
def get_device_capability(cls, device_id: int = 0) -> DeviceCapability | None:
    """返回设备计算能力 (如 CUDA 的 (8,0) 表示 Ampere A100)"""
    return None  # 基类默认：无计算能力

@classmethod
def get_device_name(cls, device_id: int = 0) -> str:
    """返回设备名称 (如 "NVIDIA A100-SXM4-80GB")"""
    raise NotImplementedError

@classmethod
def get_device_total_memory(cls, device_id: int = 0) -> int:
    """返回设备总内存 (字节)"""
    raise NotImplementedError

@classmethod
def get_device_uuid(cls, device_id: int = 0) -> str:
    """返回设备唯一标识 (如 PCI bus ID)"""
    raise NotImplementedError

@classmethod
def num_compute_units(cls, device_id: int = 0) -> int:
    """返回计算单元数 (NVIDIA SM / AMD CU / Intel EU)"""
    raise NotImplementedError

@classmethod
def device_count(cls) -> int:
    """返回可用设备数量"""
```

**② 设备控制 — 操作硬件**

```python
@classmethod
def set_device(cls, device: torch.device) -> None:
    """设置当前进程使用的设备 (如 torch.cuda.set_device)"""
    raise NotImplementedError

@classmethod
def manual_seed_all(cls, seed: int) -> None:
    """在所有设备上设置随机种子"""
    raise NotImplementedError

@classmethod
def inference_mode(cls):
    """设备特定的推理模式上下文。
    GPU 用 torch.inference_mode()，TPU 回退到 torch.no_grad()。
    """
    return torch.inference_mode(mode=True)

@classmethod
def get_current_memory_usage(cls, device=None) -> float:
    """返回当前内存使用量 (字节)"""
    raise NotImplementedError
```

**③ 算子/后端选择 ★ — 决定 vLLM 的运行时行为**

这是 Platform 最核心的部分。不同的硬件平台返回**不同的类/实现**，从而在运行时替换整个算子栈。

```python
@classmethod
def get_attn_backend_cls(cls, selected_backend, attn_selector_config,
                         num_heads=None) -> str:
    """返回 attention 后端的类路径。
    CUDA 根据 compute capability 选择 FLASH_ATTN / FLASHINFER / FLASHMLA；
    ROCm 有自己的一组后端；CPU 可能回退到 TORCH_SDPA。
    """
    return ""

@classmethod
def get_supported_vit_attn_backends(cls) -> list[AttentionBackendEnum]:
    """返回视觉模型 (ViT) 支持的 attention 后端列表"""
    return [AttentionBackendEnum.TORCH_SDPA]

@classmethod
def get_vit_attn_backend(cls, head_size, dtype, backend=None) -> AttentionBackendEnum:
    """选择视觉模型的 attention 后端"""

@classmethod
def get_punica_wrapper(cls) -> str:
    """返回 LoRA Punica 算子的包装器类路径"""
    raise NotImplementedError

@classmethod
def get_compile_backend(cls) -> str:
    """返回 torch.compile 后端 (默认 "inductor").
    某些平台可能需要自定义编译后端。"""
    return cls.simple_compile_backend

@classmethod
def get_pass_manager_cls(cls) -> str:
    """返回编译 Pass Manager 类路径。
    控制 torch.compile 的图优化策略。"""

@classmethod
def get_device_communicator_cls(cls) -> str:
    """返回设备通信器类路径 (如 NCCL 通信器)。
    不同平台使用不同的通信库。"""

@classmethod
def get_static_graph_wrapper_cls(cls) -> str:
    """返回静态图包装器类路径 (用于 CUDA Graph 等)."""

@classmethod
def get_default_ir_op_priority(cls, vllm_config) -> IrOpPriorityConfig:
    """返回 IR 算子的优先级策略 (native vs custom op)."""
```

**④ 能力查询 ★ — 告诉上层什么能做**

大量 `supports_xxx` / `is_xxx` 方法，让上层代码避免硬编码平台判断。

```python
@classmethod
def supports_fp8(cls) -> bool:
    """是否支持 FP8 数据类型"""
    return False

@classmethod
def supports_mx(cls) -> bool:
    """是否支持 MX (Microscaling) 格式"""
    return False

@classmethod
def is_fp8_fnuz(cls) -> bool:
    """FP8 是否为 FNUZ 格式。
    AMD MI300 系列使用 FNUZ，其他使用 OCP 标准。"""
    return False

@classmethod
def fp8_dtype(cls) -> torch.dtype:
    """返回平台首选 FP8 dtype (OCP vs FNUZ)"""
    return torch.float8_e4m3fn

@classmethod
def use_custom_allreduce(cls) -> bool:
    """是否使用自定义 allreduce (如 NCCL 自定义 allreduce)"""
    return False

@classmethod
def opaque_attention_op(cls) -> bool:
    """是否将 attention 注册为 opaque 自定义算子"""
    return False

@classmethod
def support_hybrid_kv_cache(cls) -> bool:
    """是否支持混合 KV Cache (如 Mamba + Attention 混合模型)"""
    return False

@classmethod
def support_static_graph_mode(cls) -> bool:
    """是否支持静态图模式 (如 CUDA Graph)"""
    return False

@classmethod
def support_deep_gemm(cls) -> bool:
    """是否支持 DeepGEMM 加速"""
    return False

@classmethod
def use_custom_op_collectives(cls) -> bool:
    """是否使用自定义集合通信算子 (torch.ops.vllm.*)"""
    return False

@classmethod
def is_pin_memory_available(cls) -> bool:
    """是否支持 pinned memory (锁页内存)"""
    return True  # WSL 下返回 False

@classmethod
def is_integrated_gpu(cls, device_id: int = 0) -> bool:
    """是否为集成 GPU (UMA 架构，如 GH200, Jetson Orin)"""
    return False

@classmethod
def is_sleep_mode_available(cls) -> bool:
    """是否支持 GPU Sleep/Wake-up 模式"""
    return False

@classmethod
def can_update_inplace(cls) -> bool:
    """是否允许 inplace 内存更新"""
    return True

@classmethod
def use_all_gather(cls) -> bool:
    """LogitsProcessor 是否使用 allgather 收集 logits"""
    return True
```

**⑤ 生命周期钩子 — 介入 vLLM 启动流程**

这些钩子让 Platform 在 vLLM 启动的不同阶段注入逻辑。

```python
@classmethod
def import_kernels(cls) -> None:
    """导入平台专属的 C++ 内核扩展。
    CUDA 导入 _C_stable_libtorch, _qutlass_C, _moe_C_stable_libtorch；
    ROCm 导入 ROCm 版本的内核；CPU 可能不导入。
    """
    import vllm._C  # noqa

@classmethod
def import_ir_kernels(cls) -> None:
    """导入 IR 算子内核实现。
    OOT 平台必须覆写此方法以导入自己的内核模块。"""
    import vllm.kernels  # noqa

@classmethod
def pre_register_and_update(cls, parser=None) -> None:
    """在 VllmConfig 初始化和 CLI 参数解析之前调用。
    OOT 平台可在此动态注册量化配置等。"""

@classmethod
def apply_config_platform_defaults(cls, vllm_config: VllmConfig) -> None:
    """在 CLI 参数解析后，对 VllmConfig 应用平台默认值。
    例如：根据启用的特性打开 custom_ops。"""

@classmethod
def check_and_update_config(cls, vllm_config: VllmConfig) -> None:
    """校验并修正配置。
    可抛出异常表示不兼容，或静默修改配置使其兼容。"""

@classmethod
def register_custom_kv_cache_specs(cls, vllm_config: VllmConfig) -> None:
    """注册平台自定义的 KV Cache 规格。"""

@classmethod
def update_block_size_for_backend(cls, vllm_config: VllmConfig) -> None:
    """确保 block_size 与 attention 后端兼容。
    对混合模型 (hybrid)，还需对齐 mamba page size。"""
```

**⑥ KV Cache / 内存管理 — 显存操作**

```python
@classmethod
def insert_blocks_to_device(cls, blocks, device) -> None:
    """将 KV Cache blocks 插入到设备内存。"""

@classmethod
def swap_out_blocks_to_host(cls, blocks, device) -> None:
    """将 KV Cache blocks 换出到主机内存。"""

@classmethod
def get_lora_vocab_padding_size(cls) -> int:
    """LoRA 词表 logits 需要的 padding 大小 (默认 256)"""
    return 256

@classmethod
def get_infinity_values(cls, dtype) -> tuple[float, float]:
    """返回平台特定的 (-inf, inf) 值"""
    return float("-inf"), float("inf")
```

**⑦ 分布式通信 — 多卡拓扑**

```python
@classmethod
def stateless_init_device_torch_dist_pg(cls, backend, prefix_store,
                                         group_rank, group_size,
                                         timeout) -> ProcessGroup:
    """初始化平台特定的 torch 分布式进程组。"""
    raise NotImplementedError

@classmethod
def get_all_gpu_pci_bus_ids(cls) -> dict[int, str]:
    """返回设备索引到 PCI bus ID 的映射。
    用于 VLLM_GPU_NIC_PCIE_MAPPING (RDMA NIC 选择)。"""

@classmethod
def is_fully_connected(cls, device_ids: list[int]) -> bool:
    """检查设备之间是否全互联。"""

@classmethod
def get_nixl_supported_devices(cls) -> dict[str, tuple[str, ...]]:
    """返回 nixl (跨节点 KV Cache 传输) 支持的设备。"""

@classmethod
def get_nixl_memory_type(cls) -> str | None:
    """返回 nixl 内存类型。"""
```

**⑧ 请求/模型验证 — 兼容性检查**

```python
@classmethod
def verify_model_arch(cls, model_arch: str) -> None:
    """验证当前平台是否支持指定模型架构。
    不支持可抛 Error 或 Warning。"""

@classmethod
def verify_quantization(cls, quant: str) -> None:
    """验证当前平台是否支持指定量化方案。"""

@classmethod
def validate_request(cls, processed_inputs, params) -> None:
    """验证请求参数在当前平台上是否合法。"""

@classmethod
def check_max_model_len(cls, max_model_len: int) -> int:
    """检查/修正最大模型长度。"""

@classmethod
def check_if_supports_dtype(cls, dtype: torch.dtype):
    """检查是否支持指定的数据类型。"""
```

---

**总结：厂商实现 Platform 子类时，实际在做的事**

| 类别 | 必须覆写 | 强烈建议 | 按需 |
|------|----------|----------|------|
| 元数据（类属性） | ✅ | | |
| 硬件查询 | `get_device_name` `get_device_total_memory` | `get_device_capability` `num_compute_units` | `get_device_uuid` |
| 设备控制 | `set_device` `manual_seed_all` | | `inference_mode` |
| 算子/后端选择 | `get_attn_backend_cls` | `get_punica_wrapper` `get_device_communicator_cls` | `get_compile_backend` `get_pass_manager_cls` |
| 能力查询 | | `supports_fp8` `support_hybrid_kv_cache` | `is_fp8_fnuz` `is_integrated_gpu` 等 |
| 生命周期钩子 | `import_kernels` `import_ir_kernels` | `check_and_update_config` | `pre_register_and_update` |
| KV Cache/内存 | | `insert_blocks_to_device` `swap_out_blocks_to_host` | |
| 分布式通信 | `stateless_init_device_torch_dist_pg` | `is_fully_connected` | `get_nixl_supported_devices` |

> **一句话**: Platform 不只是"我是谁"（元数据），更定义了 vLLM **在这个硬件上怎么做所有事**（策略）。它让 vLLM 核心代码中零 `if cuda` / `if rocm` 分支，所有差异通过多态调度。

---

### 3.2 General Plugins — 通用插件

> **组名**: `vllm.general_plugins`
> **加载时机**: EngineCore 初始化、Worker 初始化、ModelRegistry 启动时
> **加载位置**: 所有进程
> **入口文件**: [vllm/plugins/__init__.py:69-82](vllm/plugins/__init__.py#L69-L82)

#### 3.2.1 职责

General Plugins 是最灵活的插件类型，主要用于**在 vLLM 启动时执行任意注册逻辑**。典型用途：
- 注册模型架构（OOT 模型）
- 注册 LoRA 解析器
- 注册自定义 attention backend
- 注册自定义量化方案
- 执行厂商特定的初始化逻辑

#### 3.2.2 加载流程

```python
# vllm/plugins/__init__.py:69-82
def load_general_plugins():
    global plugins_loaded
    if plugins_loaded:        # ★ 只加载一次
        return
    plugins_loaded = True

    plugins = load_plugins_by_group(group=DEFAULT_PLUGINS_GROUP)
    for func in plugins.values():
        func()                 # ★ 直接调用工厂函数 (无返回值处理)
```

**关键**: General Plugins 的工厂函数不返回类名，而是**在函数内部执行注册动作**（修改全局字典、注册表等）。

#### 3.2.3 加载位置

`load_general_plugins()` 在多个地方被**显式**调用：

```python
# 1. EngineCore 初始化时
# vllm/v1/engine/core.py:108-110
from vllm.plugins import load_general_plugins
load_general_plugins()

# 2. Worker 初始化时
# vllm/v1/worker/worker_base.py:245-247
from vllm.plugins import load_general_plugins
load_general_plugins()

# 3. 模型注册表启动时
# vllm/model_executor/models/registry.py:1426-1428
from vllm.plugins import load_general_plugins
load_general_plugins()

# 4. EngineArgs 处理时
# vllm/engine/arg_utils.py:757-759
from vllm.plugins import load_general_plugins
load_general_plugins()
```

#### 3.2.4 使用示例：LoRA 解析器注册

vLLM 自身就用 General Plugins 注册 LoRA 解析器：

```toml
# pyproject.toml
[project.entry-points."vllm.general_plugins"]
lora_filesystem_resolver = "vllm.plugins.lora_resolvers.filesystem_resolver:register_filesystem_resolver"
lora_hf_hub_resolver = "vllm.plugins.lora_resolvers.hf_hub_resolver:register_hf_hub_resolver"
```

```python
# vllm/plugins/lora_resolvers/filesystem_resolver.py:49-60
def register_filesystem_resolver():
    """注册文件系统 LoRA 解析器 -- 被 vllm.general_plugins 入口点调用"""

    lora_cache_dir = envs.VLLM_LORA_RESOLVER_CACHE_DIR
    if lora_cache_dir:
        fs_resolver = FilesystemResolver(lora_cache_dir)
        # ★ 向全局注册表注册
        LoRAResolverRegistry.register_resolver("Filesystem Resolver", fs_resolver)
```

#### 3.2.5 使用示例：注册 OOT 模型

第三方模型包可以用 General Plugins 向 vLLM 的 `ModelRegistry` 注册新模型：

```python
# my_vendor_vllm/plugin.py
from vllm.model_executor.models.registry import ModelRegistry

def register_my_models():
    """注册厂商定制的模型架构"""
    ModelRegistry.register_model(
        "MyChipLlamaForCausalLM",          # HuggingFace architecture 名
        "my_vendor_vllm.models.llama",     # Python 模块路径
        "MyChipLlamaForCausalLM",          # 类名
    )
```

```toml
# pyproject.toml
[project.entry-points."vllm.general_plugins"]
my_models = "my_vendor_vllm.plugin:register_my_models"
```

---

### 3.3 IO Processor Plugins — 输入输出处理插件

> **组名**: `vllm.io_processor_plugins`
> **加载时机**: 模型特定地请求时 (按需)
> **加载位置**: 仅 process0
> **入口文件**: [vllm/plugins/io_processors/__init__.py](vllm/plugins/io_processors/__init__.py)

#### 3.3.1 职责

为特定模型提供**自定义的输入预处理和输出后处理逻辑**。主要用于：
- 多模态模型需要特殊的 prompt 格式化
- Embedding/Pooling 模型的输出需要特定处理
- 模型需要在 tokenization 前后做额外处理

#### 3.3.2 IOProcessor 接口

[interface.py](vllm/plugins/io_processors/interface.py):

```python
class IOProcessor(ABC, Generic[IOProcessorInput, IOProcessorOutput]):

    def __init__(self, vllm_config: VllmConfig, renderer: BaseRenderer): ...

    def parse_data(self, data: object) -> IOProcessorInput:
        """将原始请求数据解析为插件特定的输入类型"""

    def merge_sampling_params(self, params: SamplingParams | None) -> SamplingParams:
        """合并/生成采样参数（可在此设置默认值）"""

    def merge_pooling_params(self, params: PoolingParams | None) -> PoolingParams:
        """合并/生成 pooling 参数"""

    @abstractmethod
    def pre_process(self, prompt: IOProcessorInput, request_id: str) -> PromptType:
        """输入预处理 → 转换为 vLLM 标准 PromptType"""

    @abstractmethod
    def post_process(self, model_output: Sequence[PoolingRequestOutput], request_id: str) -> IOProcessorOutput:
        """输出后处理 → 转换为用户期望的格式"""

    # 异步版本
    async def pre_process_async(self, prompt, request_id): ...
    async def post_process_async(self, model_output, request_id): ...
```

#### 3.3.3 触发方式

模型通过 `hf_config` 的 `io_processor_plugin` 字段声明需要的 IO Processor：

```json
// config.json of a model
{
  "architectures": ["MySpecialModel"],
  "io_processor_plugin": "my_vendor_io_processor"
}
```

```python
# vllm/plugins/io_processors/__init__.py:32-88
def get_io_processor(vllm_config, renderer, plugin_from_init=None):
    # 1. 从 hf_config 读取 io_processor_plugin 字段
    hf_config = vllm_config.model_config.hf_config.to_dict()
    model_plugin = hf_config.get("io_processor_plugin")

    # 2. 加载所有 IO 处理器插件
    multimodal_data_processor_plugins = load_plugins_by_group(
        IO_PROCESSOR_PLUGINS_GROUP
    )

    # 3. 匹配请求的插件
    if model_plugin not in loadable_plugins:
        raise ValueError(f"Required IO processor '{model_plugin}' not installed")

    # 4. 实例化并返回
    activated_plugin_cls = resolve_obj_by_qualname(loadable_plugins[model_plugin])
    return activated_plugin_cls(vllm_config, renderer)
```

#### 3.3.4 使用示例

```python
# my_vendor_vllm/io_processor.py
class MyModelIOProcessor(IOProcessor):
    def pre_process(self, prompt, request_id):
        # 特殊格式化
        formatted = f"<|system|>{prompt}<|user|>"
        return super().pre_process(formatted, request_id)

    def post_process(self, model_output, request_id):
        # 后处理
        return process_embeddings(model_output)

def register_my_io_processor():
    return "my_vendor_vllm.io_processor:MyModelIOProcessor"
```

```toml
# pyproject.toml
[project.entry-points."vllm.io_processor_plugins"]
my_vendor_io_processor = "my_vendor_vllm.io_processor:register_my_io_processor"
```

---

### 3.4 Stat Logger Plugins — 统计日志插件

> **组名**: `vllm.stat_logger_plugins`
> **加载时机**: AsyncLLM 服务启动时
> **加载位置**: 仅 process0 (异步服务)
> **入口文件**: [vllm/v1/metrics/loggers.py](vllm/v1/metrics/loggers.py)

#### 3.4.1 职责

自定义 vLLM 的**监控和日志输出**。每个 Stat Logger 实现 `StatLoggerBase` 接口。

#### 3.4.2 StatLoggerBase 接口

```python
# vllm/v1/metrics/loggers.py
class StatLoggerBase(ABC):
    @abstractmethod
    def __init__(self, vllm_config: VllmConfig, engine_index: int = 0): ...

    @abstractmethod
    def log_engine_initialized(self):
        """引擎初始化完成时调用一次"""

    def log(self):
        """每个 logging interval 调用一次，可获取最新的调度统计"""

    def record_sleep_state(self, is_awake: int, level: int):
        """Sleep/Wake-up 事件通知"""

    # ... 还有 log_iteration_stats, 等扩展点
```

#### 3.4.3 加载方式

```python
# vllm/v1/metrics/loggers.py:74-88
def load_stat_logger_plugin_factories() -> list[StatLoggerFactory]:
    factories = []
    for name, plugin_class in load_plugins_by_group(STAT_LOGGER_PLUGINS_GROUP).items():
        if not issubclass(plugin_class, StatLoggerBase):
            raise TypeError(...)
        factories.append(plugin_class)   # ★ 直接使用类，不是工厂函数
    return factories
```

**注意**: Stat Logger 插件与其他插件不同——它直接注册**类**（而非工厂函数）。

#### 3.4.4 使用示例

```python
# my_vendor_vllm/logger.py
from vllm.v1.metrics.loggers import StatLoggerBase

class MyChipStatLogger(StatLoggerBase):
    def __init__(self, vllm_config, engine_index=0):
        self.engine_index = engine_index

    def log_engine_initialized(self):
        # 初始化厂商的监控系统
        pass

    def log(self):
        # 获取并发送统计到厂商的监控系统
        stats = self._get_latest_stats()
        my_monitoring_system.send(stats)
```

```toml
# pyproject.toml
[project.entry-points."vllm.stat_logger_plugins"]
my_chip_logger = "my_vendor_vllm.logger:MyChipStatLogger"
```

---

## 4. 厂商适配：需要实现什么

如果你是要将 vLLM 移植到一个**新 GPU 厂商**，以下是需要实现（或封装为插件）的清单：

### 4.1 必须实现：Platform Plugin

```python
# 注册平台检测函数
# 返回 Platform 子类名，或 None (表示不匹配)

def detect_my_platform() -> str | None:
    try:
        import my_sdk
        if my_sdk.device_count() > 0:
            return "my_vendor_vllm.platform.MyPlatform"
    except:
        pass
    return None
```

### 4.2 必须实现：Platform 子类

```python
class MyPlatform(Platform):
    _enum = PlatformEnum.OOT           # 标记为 Out-Of-Tree
    device_name = "my_vendor"
    device_type = "my_vendor"          # 如果 PyTorch 已支持该设备
    dispatch_key = "CPU"               # 或使用自定义 dispatch key
    dist_backend = "my_custom_backend"  # 或 "gloo"
    device_control_env_var = "MY_VISIBLE_DEVICES"

    supported_quantization = []        # 先空着
    supported_dtypes = [torch.float16, torch.bfloat16]
```

### 4.3 强烈建议：通过 General Plugin 注册

```python
def register_my_vendor():
    """在 vLLM 启动时注册厂商专属的:
       1. Attention Backends
       2. 量化方案
       3. 模型实现 (如果有定制)
       4. 自定义 CUDA 扩展
    """
    # 注册 attention backend
    AttentionBackendEnum.register_backend("MY_ATTN", "...")

    # 注册模型
    ModelRegistry.register_model("MyLlamaForCausalLM", ...)

    # 注册量化方案
    # 加载厂商 C++ 扩展
    import my_vendor._C
```

### 4.4 按需实现：IO Processor Plugin

如果某些模型需要特殊的输入处理（如芯片特定的模型格式）。

### 4.5 按需实现：Stat Logger Plugin

如果需要向厂商的监控系统发送指标。

### 4.6 完整注册示例

```toml
# my_vendor_vllm/pyproject.toml
[project.entry-points."vllm.platform_plugins"]
my_chip = "my_vendor_vllm.platform:detect_my_platform"

[project.entry-points."vllm.general_plugins"]
my_chip_init = "my_vendor_vllm.plugin:register_my_vendor"

[project.entry-points."vllm.io_processor_plugins"]
my_chip_io = "my_vendor_vllm.io_processor:register_my_io_processor"

[project.entry-points."vllm.stat_logger_plugins"]
my_chip_logger = "my_vendor_vllm.logger:MyChipStatLogger"
```

用户只需：
```bash
pip install my_vendor_vllm
vllm serve my-model  # vLLM 自动检测并加载
```

---

## 5. 最佳实践与示例

### 5.1 插件生命周期

| 阶段 | 说明 |
|------|------|
| **注册** | pip install 时，`pyproject.toml` 的 entry points 被写入 `importlib.metadata` |
| **发现** | vLLM 启动时调用 `entry_points(group=...)` 扫描 |
| **加载** | `VLLM_PLUGINS` 白名单过滤 → `plugin.load()` 调用工厂函数 |
| **激活** | Platform 插件 → 设置 `current_platform`；General 插件 → 执行注册逻辑 |

### 5.2 调试技巧

```bash
# 查看已安装的 vLLM 插件
python -c "
from importlib.metadata import entry_points
for group in ['vllm.general_plugins', 'vllm.platform_plugins',
              'vllm.io_processor_plugins', 'vllm.stat_logger_plugins']:
    print(f'\n=== {group} ===')
    for ep in entry_points(group=group):
        print(f'  {ep.name} -> {ep.value}')
"

# 只加载特定插件
VLLM_PLUGINS=my_chip,my_logger vllm serve my-model

# 查看平台检测日志
VLLM_LOGGING_LEVEL=DEBUG python -c "from vllm.platforms import current_platform; print(current_platform)"
```

### 5.3 参考实现

| 参考 | 位置 |
|------|------|
| vLLM 内置 Platform 插件 | [platforms/__init__.py](vllm/platforms/__init__.py) — `cuda_platform_plugin`, `rocm_platform_plugin` 等 |
| LoRA Resolver (General Plugin) | [plugins/lora_resolvers/](vllm/plugins/lora_resolvers/) |
| vLLM 自己的插件声明 | [pyproject.toml:46-48](vllm/pyproject.toml#L46-L48) |
| Platform 接口定义 | [platforms/interface.py](vllm/platforms/interface.py) |
| 外置平台优先级逻辑 | [platforms/__init__.py:211-251](vllm/platforms/__init__.py#L211-L251) |
