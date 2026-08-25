# ICML8卡实验队列设计

## 目标

新增一个适用于单机8张A800的Bash脚本。脚本把ICML实验计划拆成独立单卡任务，并在GPU空闲后动态分配下一项任务。脚本负责实验编排、日志、断点续跑和失败汇总，不负责实现模型训练代码。

## 当前约束

- 仓库没有train.py、PyTorch依赖、训练配置或模型代码。
- EnergyPlus流程使用Windows路径并主要消耗CPU，脚本不调度EnergyPlus。
- 训练模型规模目标小于5000万可训练参数，默认采用单卡单任务并行实验。
- 训练入口必须实现本规范约定的命令行参数。
- 脚本使用POSIXsh语法，在Linux的sh和Bash环境运行。

## 文件

- `scripts/run_icml_8gpu.sh`负责参数解析、任务生成、动态派卡、日志和退出状态。
- `tests/test_run_icml_8gpu.sh`使用临时假训练入口验证脚本行为。
- `docs/superpowers/plans/2026-08-25-icml-8gpu-runner.md`记录实现步骤。

## 训练入口协议

脚本通过环境变量`TRAIN_ENTRY`选择训练入口，默认值为仓库根目录的`train.py`。脚本向训练入口传递以下参数：

```text
--experiment
--model
--variant
--seed
--data-root
--output-dir
--precision
--latent-dim
--pair-loss-weight
--interaction-dim
--max-epochs
--data-fraction
--batch-size-scale
--gradient-accumulation-scale
--eval-splits
--save-best
```

训练入口需要在`--output-dir`下保存检查点、指标和配置快照。训练入口返回0表示任务成功，其他返回值表示任务失败。

## 实验阶段

### smoke

运行8个短任务，每个任务训练1轮并使用2%的数据。该阶段覆盖全部核心模型类型和关键输入变体，用于尽早发现参数接口、数据读取和显存问题。

### baselines

运行PatchTST、TimesNet、条件Transformer和黑盒潜在动力学模型。每个模型使用3个随机种子，共12个任务。

### sweep

使用FIWM的种子0扫描潜变量维度、成对干预损失权重和交互模块维度，共9个任务。主实验默认配置通过环境变量提供，脚本不自动解析超参数搜索结果。

### main

使用FIWM默认配置运行3个随机种子，共3个任务。

### ablations

运行共享动力学、移除成对干预监督、移除交互模块、移除图像、打乱图像、显式结构参数和单位面积归一化7类消融。每类消融使用3个随机种子，共21个任务。

默认完整计划共53个任务。`--phase all`先运行smoke阶段。smoke阶段全部成功后，脚本才会启动其余45个正式任务。

## 调度

脚本为每张GPU启动1个工作进程。工作进程通过原子目录锁从共享队列领取下一项任务。不同任务的耗时可以不同，先完成的GPU会立即领取下一项任务。

父进程在启动工作进程前为每张GPU预分配首项任务，避免短任务导致单张GPU连续领取全部任务。后续任务继续通过共享队列动态分配。

脚本为每个任务创建独立日志目录。成功任务写入`.done`，失败任务写入`.failed`。断点续跑默认跳过`.done`任务。一个任务失败后，其他GPU继续执行剩余任务。完整队列结束后，只要存在失败任务，脚本返回非0状态。

脚本默认允许2次重试。每次尝试使用独立日志进行错误分类，旧日志不会影响后续判断。显存不足时，脚本把下一次尝试的批量规模缩小一半，并把梯度累积倍数提高一倍。数据缺失、数据损坏和校验和错误不会重试。通信错误、数值错误和一般运行错误使用原配置重试。训练入口可以读取`PGWM_CORRECTION_MODE`、`PGWM_BATCH_SIZE_SCALE`和`PGWM_GRADIENT_ACCUMULATION_SCALE`环境变量。

## 参数

```text
--phase all|smoke|baselines|sweep|main|ablations
--gpus 0,1,2,3,4,5,6,7
--data-root PATH
--output-root PATH
--train-entry PATH
--limit N
--dry-run
--no-resume
--list
--help
```

环境变量可以设置同名大写参数，并设置`PYTHON_BIN`、`OMP_NUM_THREADS`、`LOCK_RETRY_SECONDS`、`MAX_RETRIES`、`RETRY_BACKOFF_SECONDS`、`TERMINATION_GRACE_STEPS`、`BEST_LATENT_DIM`、`BEST_PAIR_LOSS_WEIGHT`和`BEST_INTERACTION_DIM`。

## 预检

实际运行前，脚本检查Python、训练入口、数据目录和GPU编号。脚本通过`nvidia-smi`读取GPU数量，并确认请求的每个GPU编号存在。`--list`和`--dry-run`不要求真实GPU或训练入口，便于交接前检查任务计划。

## 信号和失败处理

脚本收到HUP、INT或TERM信号后停止派发新任务，并终止当前脚本启动的全部工作进程。工作进程先向训练进程发送TERM信号，超过宽限时间后发送KILL信号。任务日志和分次尝试日志保留。下一次运行会跳过已完成任务并重新运行未完成任务。

## 非目标

- 脚本不安装CUDA、PyTorch或Python依赖。
- 脚本不生成EnergyPlus数据。
- 脚本不自动选择最佳超参数。
- 脚本不实现多机训练或Slurm提交。
