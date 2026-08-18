# WM 综述清单与非机器人域 WM 经验迁移

> 背景：本项目定位为纯 World Model（观测→潜在状态→动力学→预测/反事实），无动作策略分支，不是 WAM（World **Action** Model）。机器人/具身动作文献仅作方法论参考，重点迁移 WM 在自动驾驶、游戏、视频生成、声学/科学域的经验。
> 检索日期：2026-08-18 | 来源：arXiv API（ti:"world models" AND ti:"survey"，30 条结果人工筛读）+ abs 页核实

---

## 1. WM 综述全景（已滤除机器人专属综述）

### A. 通用 WM 综述（推荐精读 ★）

| 综述 | 出处 | 分类法 | 对本项目的价值 |
|---|---|---|---|
| **Understanding World or Predicting Future? A Comprehensive Survey of World Models** | arXiv 2411.14499（v4 2025-12，ACM CSUR 扩展版，49 页，清华 FIB lab，github.com/tsinghua-fib-lab/World-Model） | 双功能：①构建内部表征以理解世界机制 ②预测未来状态以支撑决策；覆盖生成式游戏/自动驾驶/机器人/社会仿真 | ★★★★★ 权威通用综述。"理解世界 vs 预测未来"的双功能框架与我们的状态重建/预测/反事实三任务**一一对应**，论文 Related Work 可直接用其框架组织 |
| **World Models: A Comprehensive Survey of Architectures, Methodologies, Reasoning Paradigms, and Applications** | arXiv 2606.00133（2026-05，26 位作者） | 四轴：架构 / 方法族（SSM-循环/Transformer/扩散/物理信息/语言多模态）/ **推理范式（含 counterfactual reasoning、不确定下规划）** / 应用域（含**科学建模、医学影像、金融**） | ★★★★☆ 最新最全。**推理范式轴显式包含反事实推理**——为 Task 4 提供综述级分类锚点；科学/金融等非视觉域先例可用于"WM 应用域扩展"论证。开放挑战（误差累积/sim-to-real/评估碎片化）与我们方案 §27 的判据设计吻合 |
| **Is Sora a World Simulator? A Comprehensive Survey on General World Models and Beyond** | arXiv 2405.03520（v2 2025-10，GigaAI，GitHub 持续维护） | 三块：视频生成 / 自动驾驶 / 自主智能体；核心之问："物理定律理解是否区分世界模拟器与视频生成器" | ★★★☆ "什么才算 WM"的定位之问模板——我们论文引言"为什么负荷预测器不是 WM"的论证可仿此结构 |

### B. 自动驾驶 WM 综述（非机器人域中最成熟的 WM 经验库）★

| 综述 | 出处 | 分类法 | 关键收获 |
|---|---|---|---|
| **The Role of World Models in Shaping AD: A Comprehensive Survey** | arXiv 2502.10498（v2 2026-02，华科 Xiang Bai 组，github.com/LMD0311/Awesome-World-Model） | 按**预测场景模态**五分类：视频 / 点云 / 占用栅格 / **latent feature** / **traffic map** | "latent feature 预测"与"traffic map（结构化非视觉状态）预测"是**非像素 WM 的直接先例**——与我们在特征空间做动力学的路线同型；含仿真器/数据集/指标生态章节（DWM ecosystem）可仿写成"能源 WM 生态" |
| **A Survey of World Models for AD** | arXiv 2501.11260（v4 2025-09，浙大 Yi Yang 组） | 三层：未来物理世界生成（图像/BEV/占用/点云）+ 智能体行为规划 + 预测-规划交互；训练范式：自监督/多模态预训练/**生成式数据增强** | 训练范式三分类直接对应我们的预训练-微调设计；附 AwesomeWMAD + WMAD-Benchmarks 基准库 |
| Exploring the Interplay Between Video Generation and World Models in AD | arXiv 2411.02914（2024-11） | 视频生成 × WM 交叉 | 补充阅读 |
| World Models for AD: An Initial Survey | arXiv 2403.02622（2024-03） | 早期综述 | 已被上两篇覆盖，略读 |

### C. 特殊模态 / 3D WM 综述

| 综述 | 出处 | 一句话 |
|---|---|---|
| **A Survey on World Models Grounded in Acoustic Physical Information** | arXiv 2506.13833（2025-06） | ★★★★☆ **把声波定位为"物理事件机械波能量的直接载体"（编码材料属性/几何/交互动力学），构建感知/因果物理推理/预测仿真三任务；方法支柱 PINN+生成模型+自监督多模态**。与我们"电力时序=能源动力学的直接载体"论证**完全同构**——立项定位的最佳类比模板（另见 §3.4） |
| 3D and 4D World Modeling: A Survey | arXiv 2509.07996（v4） | 3D/4D 显式表征路线，与建筑 3D 结构编码有关，可选 |
| From 2D to 3D Cognition: A Brief Survey of General World Models | arXiv 2506.20134 | 认知视角简综述，可选 |
| From Efficient Multimodal Models to World Models: A Survey | arXiv 2407.00118 | 多模态→WM 演进视角，可选 |

### D. 已滤除（机器人/具身动作专属，按用户指示跳过）
World Models for Robotic Manipulation (2606.00113)、World Model for Robot Learning (2605.00080)、A Step Toward World Models: Robotic Manipulation (2511.02097)、A Comprehensive Survey on World Models for Embodied AI (2510.16732)、Learning Embodied Intelligence from Physical Simulators and World Models (2507.00917)、以及已精读的 WAM 综述（具身动作耦合视角，仅方法学已提炼入报告 01）。

---

## 2. 各非机器人域 WM 经验迁移表

| 域 | 代表 WM | 迁移到 PowerGrid WM 的经验 |
|---|---|---|
| **自动驾驶**（最丰富） | GAIA-1/2（Wayve，多模态自回归：相机+动作+文本）、OccWorld（占用栅格 latent 预测）、DriveDreamer、Vista、UniSim、MILE、Drive-WM | ① **结构化非视觉状态（HD 地图/自车动作/交通状态）作为一等观测模态**与视觉联合编码——与"电力 P/Q/V + 视觉"同型；② **场景生成作为反事实数据引擎**（GAIA-1 的核心卖点：生成罕见/危险场景训练数据 ≈ 我们用 EnergyPlus 生成结构改造反事实真值）；③ 双轨评估：生成质量指标 + 下游任务指标；④ DWM 生态三件套（仿真器/数据集/基准）的综述写法 |
| **游戏 / 交互环境** | Genie 1/2/3、GameNGen、Oasis、DIAMOND | ① **潜在动作发现**（Genie：从无标注视频学 latent action 交互接口）——已在报告 01 提炼（LAPA/UniVLA/AdaWorld 同主线）；② 交互式环境生成 = 可交互的"神经仿真器"定位 |
| **视频生成 / 世界模拟器** | Sora、Cosmos 1/3（已精读） | ① "物理定律理解"作为 WM 与生成器的分界（定位论证模板）；② latent 空间生成 + 分阶段训练课程（已在报告 01 §2.11） |
| **声学物理信息** | PINN+声学 WM（综述 2506.13833） | ① **"物理信号是环境动力学的直接载体"的模态论证**——声波之于机械事件 ≈ 电流/电压之于能源系统；② PINN 作为方法族支柱（我们的 z 动力学可加物理一致性约束）；③ 感知/因果推理/预测仿真三任务分解 ≈ 我们的重建/反事实/预测 |
| **科学建模 / 医学 / 金融**（综述 2606.00133 收录） | 分领域神经仿真器 | "WM 应用域扩展"的先例群——能源域缺席本身即立项证据 |

---

## 3. 对论文写作的三点直接收益

1. **定位框架**：用 2411.14499 的"理解世界 vs 预测未来"双功能 + 2606.00133 的 counterfactual reasoning 推理范式轴，把我们的四任务（重建/预测/泛化/反事实）嵌入通用 WM 分类法，而不是自造名词。
2. **模态论证**：引用声学 WM 综述的"物理信号载体"论证（声学能建 WM，电力时序为何不能？）+ WAM 综述 open challenge 2（关键物理量在 RGB 中不可见）——双锚点支撑"电气观测作为一等模态"。
3. **先例引用**：自动驾驶的 traffic-map/latent-feature WM（2502.10498 分类）证明"非像素结构化状态 WM"有成熟先例，我们的"建筑视觉+电气时序统一 latent"是其在能源域的组合扩展。

## 4. 建议下一步

- **精读优先级**：2411.14499（通用框架）> 2502.10498（AD 非像素先例+生态写法）> 2506.13833（模态论证）> 2606.00133（扫读应用域与挑战章节即可）。
- 可用 MinerU 把 2411.14499 和 2502.10498 转 Markdown 后按报告 01 的卡片模板精读（与本地 11 篇同流程）。
- 声学综述若深挖，重点读其"causal physical reasoning"章节——反事实推演的评估协议可能有现成设计。
