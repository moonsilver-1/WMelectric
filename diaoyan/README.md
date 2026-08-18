# PowerGrid World Model — 项目资料索引

Stage 0（Feasibility Study）文献与调研阶段。当前定位：**纯 World Model**（观测→潜在能源状态→动力学→预测/反事实），非 WAM，不做机器人/动作策略线。

## 文件清单

| 文件 | 内容 | 状态 |
|---|---|---|
| `00_研究方案_原文.md` | 研究方案全文（目标/科学问题/框架/数据/实验/Go-NoGo 判据） | 输入文档 |
| `01_具身WM文献精读_面向PowerGridWM参考报告.md` | 本地 11 篇 WM 论文精读：逐篇卡片 + 方案模块×文献依据映射 + 8GB 最小配方 v1.1 + 评估协议蓝图 | ✅ 完成 |
| `02_WM综述清单与非机器人域WM经验迁移.md` | WM 综述全景（通用/自动驾驶/声学物理信息）+ 各域经验迁移表 + 论文写作收益 | ✅ 完成 |
| `03_撞车检索_潜在动力学与反事实块.md` | Task A 四路检索中已完成的一路：Tier1 撞车论文 + 三条相邻线现状 + 零命中负面证据 | ✅ 完成（其余三路待重跑，清单见文末） |
| `04_v2.0_模型结构设计_原文.md` | PGWM-v2 正式模型结构设计（结构化 latent / 物理接地 / 干预感知动力学 / 四 Gate） | 已被 v2.1 取代 |
| `05_v2.0设计评审.md` | 对 v2.0 的设计评审：9 项技术问题（P1–P9）+ alpha 最小修订集 | ✅ 意见已全部吸收进 v2.1 |
| `06_v2.1_模型结构设计_原文.md` | **PGWM-v2.1 当前冻结版本**：Alpha 双子空间 latent / 三类干预体系 / Parameter-Consistent Pipeline / 1000+ 建筑 | 实现基线 |
| `07_v2.1核对与遗留项.md` | 评审意见→v2.1 逐项追踪（9/9 落实）+ 3 个遗留小项（天气文件多样性等） | ✅ 完成 |

## 关键结论速查

1. **撞车红线**：ThermoForce（arXiv 2607.03942，2026-07）已占"建筑能源 world model + counterfactual + EnergyPlus 反事实真值"提法——必须显式切割（我们有：视觉模态 + P/Q/V 电力 + 结构/PV 级干预 + 四任务体系）。
2. **空白证据**：能源/电力域在通用 WM 综述（至 2026 年初）零提及；Dreamer 系建筑应用零命中；TSFM 电力应用无人称 world model；"latent dynamics + building energy"零命中。
3. **技术路线共识**（11 篇 + 综述交叉验证）：latent/特征空间动力学（弃像素生成）｜冻结 DINOv2｜IDM 分支｜连续 z_t + 容量正则｜teacher forcing→历史加噪→self-rollout 三段训练。
4. **8GB 配方**：可训参数 <50M，见报告 01 §5。

## 下一步（按 v2.1 §67 执行顺序）

- [ ] **Step 2：EnergyPlus 最小建筑仿真**（验收 = v2.1 §68 的 9 条；同时记录单场景耗时与可导出变量清单）
- [ ] Step 3：SceneConfig 统一场景参数接口（v2.1 §69）+ 组合采样（天气维度配比见 07 号文件遗留项 1）
- [ ] Task A 剩余三路检索重跑（能源域直接 / 视觉×能源 / 错架原版+科学域+数据集）
- [ ] Step 5/6：Electrical Only vs Visual+Electrical（含 §36 时序 SOTA 基线族）→ Gate 1
- [ ] 后续：Structured Latent → One-step Dynamics → Multi-step Rollout → Counterfactual Benchmark

## 外部资源

- 素材库：`F:\VLAVLM\output\mineru_md`（11 篇具身 WM 论文，含两篇错架：`(WAM) DreamZero/` 实为 NVIDIA WAM 零样本策略、`VERA/` 实为 MIT 视频机器人策略、`LEPA/` 实为 LAPA）
- 综述 GitHub：tsinghua-fib-lab/World-Model（2411.14499）｜LMD0311/Awesome-World-Model（2502.10498）｜GigaAI-research/General-World-Models-Survey（2405.03520）
