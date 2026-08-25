# FIWM建筑能源World Model

本仓库已经包含可交付给8张A800服务器的FIWM训练系统。系统以EnergyPlus轨迹和建筑三视图为环境观测，使用最近168小时预测未来24小时，并在单因素训练后评测两因素与三因素组合干预。

## 项目范围

ICML阶段固定研究建筑能源World Model。环境包含建筑静态场景、天气轨迹、暖通控制和能源状态。3类干预依次改变窗墙比、天气轨迹和制冷设定点。FIWM将潜在状态拆分为环境潜变量和能源潜变量，并使用静态场景机制、天气机制和控制机制预测干预后的能源轨迹。

仓库包含以下训练内容：

- FIWM主模型和`shared_dynamics`、`no_pair_loss`、`no_interaction`、`no_image`、`shuffled_image`、`explicit_context`、`per_area_normalization`消融。
- PatchTST、TimesNet、条件Transformer和黑盒World Model基线。
- 轨迹损失、潜在动力学损失、物理状态恢复损失、成对干预效应损失、机制稳定损失、多步一致性损失和潜变量正则。
- MAE、RMSE、干预效应MAE、干预方向准确率、干预响应R²、24小时开放滚动误差和最差组合干预误差。
- BF16训练、断点续训、最优检查点、早停、梯度累积和显存不足纠偏。

## 关键入口

```text
train.py                              单项训练和统一评测入口
scripts/run_icml_8gpu.sh              8卡53项ICML实验队列
scripts/generate_icml_scenes.py       1500栋建筑和7800个场景配置
scripts/run_icml_data_generation.py   EnergyPlus和Blender并行执行
scripts/render_blender_scene.py       建筑三视图渲染
scripts/build_icml_manifest.py        清单、训练统计量和数据审计
scripts/precompute_dinov2.py          冻结DINOv2特征预计算
pgwm/data                             数据协议和训练Dataset
pgwm/models                           FIWM和4个基线
pgwm/training                         损失、训练引擎和检查点
pgwm/evaluation                       指标和逐场景预测导出
```

## A800服务器安装

服务器需要Python3.12、支持A800的NVIDIA驱动、EnergyPlus、Blender和`uv`。在仓库根目录执行：

```sh
uv sync --extra train
uv run python train.py --help
sh scripts/run_icml_8gpu.sh --list --phase all
```

正式训练默认要求CUDA和BF16。`train.py`不会在CUDA不可用时自动改用CPU。CPU入口只供小数据接口测试使用，并且需要同时传入`--device cpu --precision fp32 --allow-small-data`。

## 正式数据协议

正式数据包含1500栋建筑，其中1050栋属于训练集，225栋属于验证集，225栋属于测试集。同一栋建筑的全部轨迹只能属于一个划分。

每栋训练建筑包含1条基准轨迹和3条单因素干预轨迹。每栋验证建筑和测试建筑额外包含3条两因素干预轨迹和1条三因素干预轨迹。正式数据共有7800条轨迹。训练程序只从训练集读取基准轨迹和单因素干预。

数据根目录最终包含：

```text
manifest.jsonl
stats.json
dataset_summary.json
scene_plan.jsonl
features/<scene_id>.pt
scenes/<scene_id>/
  config.yaml
  config.json
  trajectory.csv
  trajectory.npy
  views/top.png
  views/oblique_left.png
  views/oblique_right.png
```

## 正式数据生成

首先根据实际机器修改`configs/weather_registry.yaml`中的EPW路径。正式协议固定使用8个气候地点，其中4个属于训练集，2个属于验证集，2个属于测试集。各划分天气文件互不重复，并且所有路径必须能够被EnergyPlus读取。

生成1500栋建筑和7800个确定性场景配置：

```sh
DATA_ROOT=/data/pgwm_icml

uv run python scripts/generate_icml_scenes.py \
  --output-root "${DATA_ROOT}" \
  --weather-registry configs/weather_registry.yaml \
  --train-buildings 1050 \
  --validation-buildings 225 \
  --test-buildings 225 \
  --seed 2027
```

执行EnergyPlus并渲染三视图。`--workers`控制同时运行的CPU进程数，这一步不占用A800训练队列：

```sh
uv run python scripts/run_icml_data_generation.py \
  --data-root "${DATA_ROOT}" \
  --phase all \
  --workers 16 \
  --energyplus-dir /opt/EnergyPlus-26-1-0 \
  --blender-bin /opt/blender/blender
```

生成清单、紧凑二进制轨迹和仅基于训练集的全局统计量。训练Dataset从`trajectory.npy`随机读取窗口，避免A800等待Pandas重复解析年度CSV：

```sh
uv run python scripts/build_icml_manifest.py --data-root "${DATA_ROOT}"
```

使用A800预计算冻结DINOv2特征，程序支持断点续跑并跳过已有特征：

```sh
CUDA_VISIBLE_DEVICES=0 uv run python scripts/precompute_dinov2.py \
  --data-root "${DATA_ROOT}" \
  --batch-size 64
```

特征程序会把`visual_embedding_path`写回`manifest.jsonl`。随后再次执行数据审计，使`dataset_summary.json`记录最终特征数量：

```sh
uv run python scripts/build_icml_manifest.py --data-root "${DATA_ROOT}"
```

## 8卡完整训练

脚本共安排53项实验，包括8项真实GPU启动校验、12项基线、9项超参数搜索、3项主实验和21项消融。每张GPU同时只运行1项实验，空闲GPU会自动领取下一项任务。9项搜索全部完成后，`scripts/select_best_hparams.py`按照验证集MAE分别选择潜变量维度、成对干预损失权重和交互维度，并把结果写入`selected_hparams.json`。主实验和消融随后使用选定参数启动。

先查看最终命令：

```sh
DATA_ROOT=/data/pgwm_icml \
OUTPUT_ROOT=/data/runs/icml_2027 \
uv run sh scripts/run_icml_8gpu.sh --dry-run --phase all
```

正式启动：

```sh
DATA_ROOT=/data/pgwm_icml
OUTPUT_ROOT=/data/runs/icml_2027
mkdir -p "${OUTPUT_ROOT}"

nohup env \
  PYTHON_BIN="$(pwd)/.venv/bin/python" \
  TRAIN_ENTRY="$(pwd)/train.py" \
  DATA_ROOT="${DATA_ROOT}" \
  OUTPUT_ROOT="${OUTPUT_ROOT}" \
  MAX_RETRIES=2 \
  sh scripts/run_icml_8gpu.sh \
    --phase all \
    --gpus 0,1,2,3,4,5,6,7 \
  >"${OUTPUT_ROOT}/runner.log" 2>&1 &

printf '%s\n' "$!" >"${OUTPUT_ROOT}/runner.pid"
```

脚本会在占用8张GPU前调用`train.py --validate-only`。该预检会检查正式数据规模、建筑划分、组合干预隔离、全部文件、二进制轨迹、DINOv2特征、CUDA和BF16。任一条件不满足时脚本直接退出。

`--phase all`依次执行启动校验阶段、基线与搜索阶段、主实验与消融阶段。每项启动校验执行20个真实批次。正式训练每轮随机抽取131072个窗口，早停验证使用32768个均匀窗口，最终指标使用完整验证集和测试集。任一启动校验失败后，后续实验都不会启动。基线或搜索失败后，主实验与消融不会启动。显存不足时，脚本将批量规模减半并把梯度累积倍数提高到2。数据错误不会重复消耗GPU时间。

每项实验目录包含：

```text
config.json
run_metadata.json
history.jsonl
last.pt
best.pt
metrics.json
validation_metrics.json
test_metrics.json
validation_predictions.csv
test_predictions.csv
command.txt
train.log
attempt_<n>.log
.done或.failed
```

实验根目录还会保存`selected_hparams.json`，其中记录搜索阶段选出的3个超参数。

中断后重新执行同一条命令，调度器会跳过`.done`任务，未完成任务会从`last.pt`恢复。需要全部重跑时传入`--no-resume`。

## 验证命令

以下命令只执行语法和单元测试，不生成正式数据，也不启动A800训练：

```sh
uv run python -m unittest \
  tests.test_fiwm_data \
  tests.test_fiwm_models \
  tests.test_train_entry \
  tests.test_icml_data_generation -v

sh -n scripts/run_icml_8gpu.sh tests/test_run_icml_8gpu.sh
sh tests/test_run_icml_8gpu.sh all
```

原有EnergyPlus最小环境验收仍可通过`uv run python -m tests.test_pipeline`执行。
