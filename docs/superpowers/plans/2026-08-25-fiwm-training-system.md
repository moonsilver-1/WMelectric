# FIWM完整训练系统实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:**实现可由单机8张A800直接训练的FIWM完整软件系统，并与现有53项ICML实验队列对接。

**Architecture:**数据层使用JSONL清单连接SceneConfig、EnergyPlus轨迹、Blender三视图和反事实配对。模型层提供统一预测接口，FIWM与4个基线共享训练引擎和评测器。正式入口强制检查CUDA与完整数据，本地测试使用小型真实PyTorch张量。

**Tech Stack:**Python3.12、PyTorch、Transformers、Pandas、NumPy、Pillow、PyYAML、POSIXsh

**Spec:**`docs/superpowers/specs/2026-08-25-fiwm-training-system-design.md`

## Global Constraints

- ICML范围固定为建筑能源Alpha，不实现OpenDSS。
- 正式数据固定为1500栋建筑，按照1050、225、225划分。
- 历史窗口固定为168小时，预测长度固定为24小时。
- 正式训练使用单卡单任务、CUDA和BF16。
- `train.py`必须兼容现有8卡脚本的全部参数。
- 本地小数据和CPU只允许通过显式测试参数启用。
- 所有新行为先写失败测试，再写生产实现。

---

### Task1:训练依赖和数据协议

**Files:**
- Modify:`pyproject.toml`
- Create:`pgwm/__init__.py`
- Create:`pgwm/data/schema.py`
- Create:`pgwm/data/validation.py`
- Create:`tests/test_fiwm_data.py`

**Interfaces:**
- Produces:`SceneRecord`、`DatasetSummary`、`load_manifest()`、`validate_dataset()`

- [x] 编写数据清单解析、字段校验和建筑泄漏失败测试。
- [x] 运行测试并确认因`pgwm.data`缺失而失败。
- [x] 添加PyTorch、Transformers和Pillow训练依赖。
- [x] 实现数据协议和完整性校验。
- [x] 运行数据测试并确认通过。

### Task2:训练环境和样本窗口

**Files:**
- Create:`pgwm/data/dataset.py`
- Create:`pgwm/data/transforms.py`
- Modify:`tests/test_fiwm_data.py`

**Interfaces:**
- Consumes:`SceneRecord`、`stats.json`和轨迹CSV
- Produces:`InterventionalEnergyDataset`、`collate_interventional_batch()`

- [x] 编写168小时历史、24小时未来、成对轨迹和变体行为失败测试。
- [x] 运行测试并确认接口缺失。
- [x] 实现全局标准化、窗口索引、图像加载和反事实配对。
- [x] 运行数据测试并确认通过。

### Task3:FIWM和4个基线

**Files:**
- Create:`pgwm/models/common.py`
- Create:`pgwm/models/fiwm.py`
- Create:`pgwm/models/baselines.py`
- Create:`pgwm/models/factory.py`
- Create:`pgwm/training/losses.py`
- Create:`tests/test_fiwm_models.py`

**Interfaces:**
- Consumes:批量样本字典
- Produces:`build_model()`、统一模型输出字典、`compute_losses()`

- [x] 编写FIWM机制路由、4个基线形状和损失分量失败测试。
- [x] 运行测试并确认模型接口缺失。
- [x] 实现轻量视觉编码器、DINOv2包装器、时序编码器和条件编码器。
- [x] 实现FIWM、PatchTST、TimesNet、条件Transformer和黑盒WM。
- [x] 实现轨迹、物理恢复、潜在动力学、成对干预和机制稳定损失。
- [x] 运行模型测试并确认通过。

### Task4:训练引擎、评测和train.py

**Files:**
- Create:`pgwm/training/engine.py`
- Create:`pgwm/training/checkpoint.py`
- Create:`pgwm/evaluation/metrics.py`
- Create:`pgwm/evaluation/evaluator.py`
- Create:`train.py`
- Create:`tests/test_train_entry.py`

**Interfaces:**
- Consumes:`build_model()`、数据集和现有8卡脚本参数
- Produces:检查点、`metrics.json`、`history.jsonl`和预测文件

- [x] 编写一轮训练、检查点恢复、CPU测试开关和CLI协议失败测试。
- [x] 运行测试并确认训练入口缺失。
- [x] 实现优化器、BF16、梯度累积、调度器、早停和检查点。
- [x] 实现全部评测指标与逐划分评测。
- [x] 实现`train.py`参数解析、正式门槛和退出状态。
- [x] 运行训练入口测试并确认通过。

### Task5:正式数据生成和视觉预计算

**Files:**
- Create:`scripts/generate_icml_scenes.py`
- Create:`scripts/run_icml_data_generation.py`
- Create:`scripts/render_blender_scene.py`
- Create:`scripts/build_icml_manifest.py`
- Create:`scripts/precompute_dinov2.py`
- Create:`scripts/select_best_hparams.py`
- Create:`tests/test_icml_data_generation.py`

**Interfaces:**
- Consumes:天气注册表、SceneConfig和仿真输出
- Produces:7800个场景配置、三视图图像、正式数据清单和视觉特征

- [x] 编写场景数量、干预阶数、建筑划分和清单构建失败测试。
- [x] 运行测试并确认生成器缺失。
- [x] 实现场景采样、干预组合和确定性ID。
- [x] 实现EnergyPlus并行调用、Blender无界面渲染和清单构建。
- [x] 实现DINOv2特征预计算。
- [x] 运行数据生成测试并确认通过。

### Task6:8卡集成和交接验证

**Files:**
- Modify:`scripts/run_icml_8gpu.sh`
- Modify:`tests/test_run_icml_8gpu.sh`
- Modify:`README.md`

**Interfaces:**
- Consumes:`train.py`和正式数据协议
- Produces:单命令8卡真实训练交接流程

- [x] 编写真实训练入口发现、数据审计和CUDA门槛协议测试。
- [x] 运行测试并确认现有脚本未覆盖新协议。
- [x] 增加训练依赖预检、数据审计和GPU训练参数。
- [x] 更新正式数据生成与8卡交接说明。
- [x] 运行全部Python测试、Shell测试和现有EnergyPlus回归测试。
