# ICML8卡实验队列实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:**实现一个单机8卡ICML实验队列脚本，能够动态派卡、记录日志、断点续跑并汇总失败任务。

**Architecture:**一个Bash主脚本在内存中生成结构化任务记录，父进程管理GPU槽位并启动单卡子进程。一个Bash测试脚本创建临时假训练入口，对任务生成、参数校验、并发派卡和断点续跑进行端到端验证。

**Tech Stack:**POSIXsh、Python3假训练入口、nvidia-smi兼容预检

**Spec:**`docs/superpowers/specs/2026-08-25-icml-8gpu-runner-design.md`

## Global Constraints

- 生产脚本路径固定为`scripts/run_icml_8gpu.sh`。
- 默认GPU列表固定为`0,1,2,3,4,5,6,7`。
- 默认完整计划固定为53个任务。
- 单张GPU同时只运行1个任务。
- `--list`和`--dry-run`不得依赖GPU、数据目录或训练入口。
- 实际任务通过非0返回值标记失败，其他任务继续运行。
- 不使用`eval`执行训练命令。

---

### Task1:任务计划和命令行接口

**Files:**
- Create:`tests/test_run_icml_8gpu.sh`
- Create:`scripts/run_icml_8gpu.sh`

**Interfaces:**
- Consumes:设计文档中的阶段、参数和训练入口协议
- Produces:`build_tasks`、`parse_args`、`print_tasks`和命令行入口

- [x] **Step1:编写失败测试**

测试调用尚不存在的脚本执行`--list --phase all`，断言输出53行任务并包含5个阶段。测试调用`--help`，断言帮助中包含训练入口协议。

- [x] **Step2:运行测试并确认失败原因**

Run:`bash tests/test_run_icml_8gpu.sh list`

Expected:FAIL，原因是`scripts/run_icml_8gpu.sh`不存在。

- [x] **Step3:实现最小任务生成和参数解析**

实现结构化任务记录、5个阶段、53个任务、`--list`、`--phase`、`--limit`和`--help`。每条任务输出阶段、名称、模型、变体和种子。

- [x] **Step4:运行测试并确认通过**

Run:`bash tests/test_run_icml_8gpu.sh list`

Expected:PASS。

### Task2:预检和dry-run

**Files:**
- Modify:`tests/test_run_icml_8gpu.sh`
- Modify:`scripts/run_icml_8gpu.sh`

**Interfaces:**
- Consumes:`parse_args`和任务记录
- Produces:`preflight`和`render_command`

- [x] **Step1:编写失败测试**

测试`--dry-run --phase smoke --gpus 2,4 --limit 2`不需要训练入口和GPU，并输出2条包含`CUDA_VISIBLE_DEVICES`的完整命令。测试实际运行模式在训练入口缺失时返回非0并包含明确错误。

- [x] **Step2:运行测试并确认失败原因**

Run:`bash tests/test_run_icml_8gpu.sh preflight`

Expected:FAIL，原因是dry-run和预检尚未实现。

- [x] **Step3:实现预检和命令渲染**

实现Python、训练入口、数据目录、nvidia-smi和GPU编号检查。命令使用Bash数组执行，dry-run只渲染经过shell转义的命令。

- [x] **Step4:运行测试并确认通过**

Run:`bash tests/test_run_icml_8gpu.sh preflight`

Expected:PASS。

### Task3:动态派卡和日志

**Files:**
- Modify:`tests/test_run_icml_8gpu.sh`
- Modify:`scripts/run_icml_8gpu.sh`

**Interfaces:**
- Consumes:通过预检的任务队列和GPU列表
- Produces:`launch_task`、`run_scheduler`、任务日志、`.done`和`.failed`

- [x] **Step1:编写失败测试**

测试使用临时假训练入口和假nvidia-smi，在GPU2和GPU4上执行4个任务。假训练入口记录`CUDA_VISIBLE_DEVICES`和实验名。测试断言4个任务全部完成，两张GPU都被使用，每个任务存在`.done`和日志。

- [x] **Step2:运行测试并确认失败原因**

Run:`bash tests/test_run_icml_8gpu.sh scheduler`

Expected:FAIL，原因是动态调度尚未实现。

- [x] **Step3:实现动态调度**

父进程为每张GPU启动工作进程。工作进程使用原子目录锁从共享队列领取任务。子进程设置`CUDA_VISIBLE_DEVICES`，训练输出通过`tee`写入独立日志，并根据返回值写入状态文件。

- [x] **Step4:运行测试并确认通过**

Run:`bash tests/test_run_icml_8gpu.sh scheduler`

Expected:PASS。

### Task4:断点续跑、失败汇总和信号处理

**Files:**
- Modify:`tests/test_run_icml_8gpu.sh`
- Modify:`scripts/run_icml_8gpu.sh`

**Interfaces:**
- Consumes:任务状态目录和运行中的子进程
- Produces:断点跳过、失败列表、非0退出状态和清理trap

- [x] **Step1:编写失败测试**

测试第二次运行跳过已有`.done`任务。测试假训练入口对指定任务返回7，断言其余任务继续执行，失败任务写入`.failed`，主脚本最终返回非0。

- [x] **Step2:运行测试并确认失败原因**

Run:`bash tests/test_run_icml_8gpu.sh recovery`

Expected:FAIL，原因是恢复和失败汇总尚未实现。

- [x] **Step3:实现恢复和失败处理**

默认跳过`.done`。`--no-resume`重新运行全部任务。INT和TERM处理函数终止子进程并等待退出。队列结束后打印成功数、跳过数和失败数。

- [x] **Step4:运行测试并确认通过**

Run:`bash tests/test_run_icml_8gpu.sh recovery`

Expected:PASS。

### Task5:完整验证和交接检查

**Files:**
- Modify:`scripts/run_icml_8gpu.sh`
- Modify:`tests/test_run_icml_8gpu.sh`
- Modify:`README.md`

**Interfaces:**
- Consumes:完整脚本和测试
- Produces:可交接命令和最终验证记录

- [x] **Step1:运行Bash语法检查**

Run:`bash -n scripts/run_icml_8gpu.sh tests/test_run_icml_8gpu.sh`

Expected:exit0。

- [x] **Step2:运行全部脚本测试**

Run:`bash tests/test_run_icml_8gpu.sh all`

Expected:PASS，0个失败。

- [x] **Step3:运行现有Python回归测试**

Run:`uv run python -m tests.test_pipeline`

Expected:`9/9PASS`。

- [x] **Step4:在README增加交接命令**

说明训练入口协议、完整运行、仅列任务、dry-run和断点续跑命令。记录初始审计时仓库尚未包含train.py，后续完整训练系统已由FIWM实施计划补齐。

- [x] **Step5:复查计划覆盖和占位符**

确认设计文档每项要求都有实现与测试，生产脚本没有TBD、TODO和未处理的占位命令。
