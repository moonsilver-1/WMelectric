# 具身智能 World Model 文献精读——面向 PowerGrid World Model 的参考报告

> 素材：`F:\VLAVLM\output\mineru_md` 下 11 篇论文（MinerU 转换的 Markdown）
> 用途：为《PowerGrid World Model 研究方案》提供方法论参照
> 日期：2026-08-18 | 精读方式：4 个并行子代理全文精读 + 人工综合

---

## 0. 一页结论（TL;DR）

1. **11 篇全部是具身智能/机器人领域的 World Model 文献，无一涉及能源/电力/建筑领域**。WAM 综述（复旦 OpenMOSS，引用文献至 2026 年初）全文 grep 核查对能源领域**零提及**（唯一 "energy" 命中是参考文献里 LeCun 的 energy-based models）。具身 WM 的方法论谱系可以整体移植，而应用域空白仍在——这支持研究方案的立项逻辑（正式的能源领域撞车检索 Task A 仍需单独执行）。
2. **全谱系共识：在 latent/特征空间做动力学预测，放弃像素空间生成**（JEPA 路线、V-JEPA、DINOv2 特征目标、Cosmos 连续 VAE latent）。这与 RTX5060 8GB 显存约束天然契合，也与研究方案"不需要生成未来建筑图像"的设定一致。
3. **Inverse Dynamics（逆动力学）是这批文献最可移植的单一技术**：从状态转移对 (z_t, z_{t+1}) 反推隐驱动 û_t，既可作为无标注预训练的代理标签（LAPA/UniVLA/AdaWorld/DreamDojo 四篇主线），又是"从负荷轨迹反推隐含占用/设定点"的状态重建工具（Cosmos FD/ID/policy 三模式），还可作为反事实可解释性的诊断器。
4. **u_t 条件化不是可选项而是必需项**（WorldVLA 实证：action-conditioned 世界模型严格优于无条件视频预测，混训双向增益 +4% 成功率 / FVD −10%）——直接支持方案里 z_{t+1}=D(z_t,u_t) 的设计。
5. **z_t 的具体配方有现成答案**：连续 32–128 维向量 + 信息容量正则（VCM/KL/β-VAE，扫描正则强度选工作点，且按下游任务而非预测误差选点）。离散 VQ 仅对"外生模式类变量"（天气型/占用型）可选。
6. **多步 rollout 抗漂移有完整工具箱**：teacher forcing → self-rollout 训练（Self-Forcing）、历史加噪（AdaWorld noise augmentation）、差分一致性损失（DreamDojo temporal consistency loss）、短视野+周期重锚定（DreamZero KV-cache 真值重注入）。
7. **评估协议可整套移植**：反事实专门基准（DreamDojo）、surrogate 效度与模拟器 Oracle 对照（AdaWorld/PolaRiS 式）、Physics-IQ 式 real-vs-real 归一化（Cosmos）、In-Domain/Cross-Env/Cross-Embodiment × Seen/Unseen 泛化矩阵（LAPA，"建筑即 embodiment"）。
8. **两个文件夹的论文与文件夹名对不上**（详见 §1 勭误表），其中被顶替的两篇原版（Gao et al. 的网络动力学 DreamZero、Monteiro et al. 的 Value-Equivalent VERA）反而与电力系统决策场景更相关，建议补检索。

---

## 1. 论文清单与身份劭误

| # | 文件夹 | 实际论文 | 机构 / 出处 | 与项目的相关度 |
|---|--------|----------|------------|----------------|
| 1 | (Survey) WAM | World Action Models: The Next Frontier in Embodied AI（综述） | 复旦 OpenMOSS + 上创院 + NUS，arXiv ~2026 | ★★★★★ 分类法与评估框架 |
| 2 | learnlatent | Learning Latent Action World Models In The Wild | FAIR/Meta + Inria + NYU（Garradio…LeCun, Rabbat），arXiv ~2025-26 | ★★★★★ z_t 正则与评估方法论 |
| 3 | (WAM) DreamZero | World Action Models are Zero-Shot Policies | NVIDIA，arXiv 2602.15922 | ★★★★ rollout 重锚定、评估矩阵 |
| 4 | Adaworld | AdaWorld: Learning Adaptable World Models with Latent Actions | HKUST + MIT + UMass（Chuang Gan 组），ICML 2025 | ★★★★★ 全项目契合度最高 |
| 5 | VERA | Turning Video Models into Generalist Robot Policies（Video-to-Embodied Robot Action） | MIT（Sitzmann 组）+ CMU + Amazon | ★★★★ 局部线性动力学+联合逆训练 |
| 6 | DreamDojo | DreamDojo: A Generalist Robot World Model from Large-Scale Human Videos | NVIDIA + HKUST + UCB 等 | ★★★★★ 反事实评估+注入工程 |
| 7 | LARA | LARA: Latent Action Representation Alignment for VLA | BIGAI 等，ICML 2026 | ★★★ 零成本对齐正则 |
| 8 | LEPA | **LAPA**: Latent Action Pretraining from Videos（文件夹名拼错） | KAIST + UW + MSR + NVIDIA + AI2，NeurIPS 2024 | ★★★★ 预训练范式+泛化矩阵 |
| 9 | UniVLA(1) | Learning to Act Anywhere with Task-centric Latent Actions | HKU + OpenDriveLab + AgiBot，arXiv 2505 | ★★★★ 双 codebook 解耦+DINOv2 |
| 10 | worldVLA | Towards Autoregressive Action World Model | 阿里达摩院 + 浙大，arXiv 2506 | ★★★ u_t 必要性证据+损失平衡 |
| 11 | cosmos3 | Cosmos 3: Omnimodal World Models for Physical AI | NVIDIA 技术报告 2026 | ★★★★ FD/ID/policy 三模式+评估 |

**劭误与补读建议**：
- 文件夹 `(WAM) DreamZero` 里的**不是** Gao et al. 的 *DreamZero: Learning to Reason in Latent Space for Zero-Shot Policy Optimization*（在传染病/图网络模拟器中做 latent space 零样本策略优化的那篇）。原版与"OpenDSS 模拟器 + 学习式决策"场景高度同构，建议另行检索精读。
- 文件夹 `VERA` 里的**不是** Monteiro et al. 的 *VERA: Value-Equivalent Robot Learning*（value equivalence：表征只需足以预测价值而非完整观测）。value equivalence 思想对"潜在能源状态只需支撑下游决策/预测"的论证非常有用，建议补读。
- 这 11 篇的参数规模（300M–14B）与算力（64×H100 级）均不可直接复现，但全部核心技术组件都有 8GB 可缩放版本（见 §5）。

---

## 2. 逐篇精读卡片

### 2.1 WAM 综述（论文1）

- **核心**：提出 World Action Models 概念，统一建模联合分布 p(o′, a | o, l)，给出首个系统 taxonomy + 数据生态 + 评估协议综述。
- **Taxonomy 顶层二分**：
  - **Cascaded WAM**：先预测未来状态再派生动作（Explicit Planning 走像素/光流/位姿中间载体；Implicit Planning 走 latent 载体——MWM mask latents、LAPA 离散 latent action tokens）；
  - **Joint WAM**：单模型联合输出（自回归 GR 系/CoT-VLA/WorldVLA；扩散 Unified Stream——PAD/DreamZero/Cosmos Policy，与 Implicit——FLARE/FRAPPE 用 future token 对齐 teacher 表征）。
  - 背景层：Action-conditioned WM（pixel vs latent：RSSM/TSSM/JEPA）vs Language-conditioned WM；WM 服务 VLA 四角色（IL 数据生成 / RL surrogate / reward / policy evaluation）。
- **潜在状态设计谱系**：像素/视频空间 → RSSM（确定 RNN + 随机 latent）→ TSSM（Transformer 版）→ 离散 VQ token → 连续 latent 预测（JEPA 家族，LeWorldModel 用 SIGReg 防坍塌）→ 结构化中间表征（semantic mask、optical flow、DINO latent）。
- **动作注入方式细分轴**：frame-level conditioning（Ctrl-World/IRASim 把动作注入 spatial attention）、latent frame injection（Cosmos Policy 把 proprio/动作/未来状态/value 都编码为 latent frame）、AdaLN/conditioning token、attention masking（WorldVLA 模态因果掩码；AIM intent-causal mask 阻止动作 token 偷看未来）。
- **抗误差累积手段汇总**：latent 空间预测；diffusion 非自回归整段生成；**重锚定真实观测**（DreamZero 每 chunk 执行后用 KV-cache 换回真值）；keyframe 分段；分层时间抽象（Act2Goal 近密远疏多尺度）；训练-推理解耦（推理时丢 world 分支只留 latent query）。
- **评估三轴**：Visual Fidelity（PSNR/SSIM/LPIPS/FVD）→ Physical Commonsense（VideoPhy、WorldModelBench 五项二值物理律检查、Physics-IQ）→ Action Plausibility（IDM Turing Test：从生成视频反推动作→真实执行验证）。
- **Open Challenges 清单**（可直接用于立项论证）：
  1. Architectural Coupling——像素预测是否必要存疑，latent-predictive 路线 grounding 待验证；
  2. **Multimodal Physical State Representation**——关键物理量（tactile/force/acoustic ↔ 我们的电力/天气）在 RGB 中不可见，呼吁把 world state 重定义为多模态联合分布；提出 modality-adaptive prediction（传感缺失时优雅降级）；
  3. 数据混合设计无原则方法；三层知识等级（物理先验/因果动态/任务逻辑）；
  4. 长视野规划与时间抽象；
  5. 推理延迟——提出 task-adaptive predictive fidelity / **minimal sufficient world model**；
  6. 评估方法学——**公认缺失：Counterfactual Consistency 与 Foresight-Conditioned Success 两个耦合指标**；
  7. 安全部署（预测不确定性作为安全监视器输入）。
- **能源域检索结果：零提及**。

### 2.2 learnlatent：Learning Latent Action World Models In The Wild（论文2，FAIR/LeCun）

- **核心**：纯从无动作标注的自然视频（YoutubeTemporal-1B）联合训练 IDM + forward world model，学出连续 latent action 空间；证明**连续约束式 latent action 能刻画复杂动作而 VQ 离散化不能**。
- **架构**：冻结 V-JEPA 2-L 作状态编码器（全程不训）；latent action z_t = 128 维连续向量，由 IDM 从相邻表征对推断；forward model 为 ViT-L + RoPE 因果 Transformer，teacher forcing 单步训练；z_t 经**改造的 AdaLN-zero 做 frame-wise conditioning** 注入；规划用 CEM。
- **三种容量正则**（本文方法学精华）：
  - Sparsity：L1 + **VCM 正则**（方差防坍塌 + 协方差去相关 + 均值防偏移）；
  - Noise addition：VAE 式 KL(q(z)‖N(0,1))，扫 β；
  - Discretization：VQ 码本 16–32768（对照组，**无法随容量扩展、始终接近确定性基线**）。
- **关键结论**：容量-可迁移性存在最优中间工作点；**rollout 画质与下游规划性能不严格相关**；掺 10% 域内数据即大幅提升（规划误差 0.14→0.09）；训练时长 > 模型大小 > 数据量的收益排序。
- **可移植评估三件套**：
  - **Future-leakage 测试**：人为拼接场景突变，看预测误差是否飙升（验证没作弊编码未来）；
  - **Cycle-consistency 迁移测试**：A 视频推断动作→应用到 B→再反推回 A，量化迁移误差；
  - **容量-性能双轴曲线**：正则强度 vs（预测误差， 下游性能），按下游选点。
- **算力**：64×H100×12h（预训练部分我们不需要）；可缩配方见 §5。

### 2.3 DreamZero（论文3，NVIDIA《World Action Models are Zero-Shot Policies》）

- **核心**：在 Wan2.1-I2V-14B 上联合预测"未来视频+未来动作"，把策略学习变为 inverse dynamics 学习，实现对新任务/新环境 zero-shot 泛化（seen 62.2% vs 最佳 VLA 27.4%）。
- **可借鉴点**：
  - **KV-cache 真值重注入**：闭环时每个 action chunk 执行完后用真实观测替换预测帧，机制上消除 compounding error → 能源多步预测的"周期重锚定"蓝本；
  - Eq.1 分解 π = 视频预测 × IDM → 前向预测与逆控制可联合训练；
  - **数据结论：多样数据 > 重复数据（50% vs 33%）**；14B > 5B（50% vs 21%，小模型会"幻觉"）；
  - seen/unseen 任务 × unseen 环境矩阵式评估 + 部分得分制（任务进度分级）；
  - 失败归因分析（区分"预测错"还是"翻译错"）。
- **不适用**：14B 像素级视频扩散、真机 7Hz 闭环、GB200 专属量化。

### 2.4 AdaWorld（论文4，ICML 2025）——**全批次契合度最高**

- **核心**：自监督从无标注视频提取连续 latent action（32 维，β-VAE β=2e-4）作统一控制接口，对 world model 做 action-aware 预训练；新环境适配 = 平均 latent action 或 2 层 MLP + ~100 样本 + 数百步微调（接口级适配，无需重训模型）。
- **架构**：两阶段——(1) Latent action autoencoder（500M Transformer，相邻帧→(μ,σ)→decoder 像素重构）；(2) World model（SVD 3D UNet 初始化，1.5B，扩散单帧去噪，latent action 与 timestep embedding 拼接注入，memory ≤6 帧且**显式输入 memory length 条件**）。
- **抗漂移**：**训练时对历史帧 noise augmentation（0–0.7 随机），推理不加噪也显著缓解长期漂移**——零推理开销的可移植技巧。
- **信息瓶颈设计**：ã 维度远小于整帧信息，迫使只编码"引起转移的关键变化"，从而 context-invariant（UMAP 显示同一动作跨环境聚类）；连续空间支持插值组合。
- **评估三层**：动作迁移（FVD+I3D ECS）/ 仿真保真（PSNR + **微调步数曲线**）/ 视觉规划（CEM vs random vs Q-learning vs **Oracle=真模拟器上界**）。
- **采数策略**：程序化生成 1000 个 Gym 环境 + **偏置动作采样**促进探索 → 对应 EnergyPlus 参数扫描时对控制序列做时间偏置采样而非均匀随机。
- **PowerGrid 映射**：把天气演变/设定点调度/结构改造统一编码为连续 latent driver ũ_t，与建筑上下文解耦——正是反事实推演需要的"干预变量与背景变量分离"；**"A 建筑的 latent driver 序列迁移到 B 建筑生成反事实轨迹，与真仿真对照"= 反事实忠实度的量化协议**。

### 2.5 VERA（论文5，MIT《Turning Video Models into Generalist Robot Policies》）

- **核心**：冻结 14B 视频生成模型作纯 action-free 视觉规划器 + 结构化 **Jacobian inverse dynamics model（J-IDM）**把"梦想的视频"翻译成动作；证明"解耦的视频规划 + 忠实的视频→动作翻译"是零样本跨本体控制的可行路线。
- **J-IDM 细节**：单帧 RGB → 冻结 DINOv2（仿真）/VGGT（真机）+ DPT 头 → 稠密 per-pixel Jacobian 场；**联合 forward-inverse 损失** = Charbonnier(J·δa − optical_flow) + 0.3·‖δa − J^†,λ·flow‖²；ridge 正则伪逆闭式解。
- **PowerGrid 映射**：δz ≈ J_θ(z_t)·δu 的**局部线性动力学 + 联合前向-逆向训练**几乎量身定做——forward 项保证反事实忠实，inverse 项支持从状态变化反解隐含驱动（隐性 occupancy）；**J(z_t) = ∂(下一时刻能源状态)/∂(干预变量) 本身就是可交付的敏感度图谱**。注意：建筑结构类持久参数变化应建模为"z 的初始条件偏移 + 动力学参数调制"，比纯局部线性更合适。
- **其他可借鉴**：多视角像素拼接画布 + 缺槽空白 padding；Diffusion Forcing 逐帧噪声级别（混合真值历史+预测未来的多步训练）；**主指标用闭环下游任务而非验证损失**；数据量 × 控制维度扫描；**单卡路径明确**（Wan-1.3B @ 1×H100；J-IDM 单消费级显卡可训）。

### 2.6 DreamDojo（论文6，NVIDIA）

- **核心**：44,711 小时 ego-centric 人类视频 + 连续 latent action（32 维，β=1e-6）作统一 proxy 标签，在 Cosmos-Predict2.5 上预训练通用机器人世界模型，蒸馏成自回归少步模型实现 10.81 FPS 实时交互。
- **动作注入三件套**（条件化动力学完整工程配方）：
  1. **相对/差分动作（rebaseline）**：以每个 latent frame 起点为基准做差分，分布更窄、跨轨迹共享；
  2. **分块注入（chunked injection）**：与 tokenizer 时间压缩比严格对齐（4 帧 1 chunk），杜绝未来信息泄漏；
  3. **零初始化注入层**：轻量 MLP 最后一层零初始化，保护预训练权重。
- **Temporal consistency loss**：$\mathcal{L}_{temporal}=\sum\|(z^{i+1}-z^i)-(v^{i+1}-v^i)\|^2$（λ=0.1，匹配帧间速度差分而非绝对值）——契合能源动力学"慢变量、看增量"性质，可零成本移植。
- **Self-Forcing 蒸馏**：student（因果注意力 + 4 步去噪）**用自己生成的历史 latent 做上下文**继续训练、生成 N′>N 帧只在随机窗口算损失——"训练分布对齐推理分布"是对抗 compounding error 的根本答案；600 帧长程 rollout 仅轻微退化。
- **评估协议（最值得抄）**：
  - **Counterfactual Eval 专门建集**：数据集中不存在的反事实动作（拍打玩具、伸手落空）→ 我们的版本：改温度 setpoint/PV 容量/建筑结构的 held-out 仿真轨迹；
  - **Surrogate 效度验证**：世界模型内策略成功率 vs 真实世界成功率的 **Pearson r=0.995、MMRV=0.003** → 我们：预测性能 vs EnergyPlus/OpenDSS 真值的相关性，论证"世界模型=可微加速仿真器"；
  - 12 人 side-by-side 偏好（physics correctness 分维度）；
  - 消融：latent action 条件化 ≈ 真值动作条件化，远好于 action-free；数据多样性单调涨点。
- **分层范式**："人类视频（proxy 标签）大规模预训练 → 目标机器人小数据 post-train 换真标签头" ↔ "粗仿真/无标签大规模预训练 → EnergyPlus 精细数据微调"。

### 2.7 LARA（论文7，BIGAI，ICML 2026）

- **核心**：LAM（latent action model）与 diffusion VLA 联合训练，用极轻量 **cosine 表征对齐损失**把 LAM 的在线连续 latent action 对齐到 action-DiT 深层（L−2 层）中间特征，双向正则：LAM 被真动作接地（抑制光照/背景伪相关），VLA 被前向动力学先验正则。
- **关键细节**：$\mathcal{L}_{LARA}=-\cos(z_t, f_\psi(h_t^\theta))$，权重仅 0.01（0.1/1.0 会主导训练反而降效）；**对齐目标必须可更新（joint 训练），冻结版显著更差**；对齐深度越靠近预测头越有效。
- **PowerGrid 映射**：在负荷预测头倒数第二层特征与 z_t 之间加 0.01 权重 cosine 对齐——**近零成本、专治天气/日历类伪相关**；embodiment-specific MLP 编码器 → 共享嵌入空间，可直译为"建筑类型专属编码器 → 共享能源状态空间"。
- **评估**：受控变量法（固定一切只换 z_t 来源看下游）是证明"z_t 设计本身有价值"的最干净实验设计；attention/saliency 验证 z_t 关注因果输入。

### 2.8 LAPA（论文8，NeurIPS 2024，文件夹名误为 LEPA）

- **核心**：首个无真值动作的 VLA 预训练：VQ-VAE 从无标签视频学离散 latent action（$8^4$ = vocab 8 × 序列长 4），VLM 在其上做 behavior cloning，再小样本微调换真动作头；**30–40× 预训练效率超过 OpenVLA（+6.22%）**。
- **技术细节**：C-ViViT encoder 取相邻帧特征**差分 d₁=e₂−e₁**（外生驱动最简洁的自监督定义）；decoder 用 cross-attention 注入量化 d₁，对前帧 patch stop-gradient 防坍缩；NSVQ（噪声替代 VQ 误差）+ 早期 codebook replacement；latent 预训练**一个 epoch 即最优**（proxy 任务勿过拟合）；LoRA 与全量微调相当。
- **评估矩阵（可逐格翻译）**：**In-Domain / Cross-Task / Cross-Environment × Seen/Unseen**；部分得分制（reaching 0.25/grasping 0.5/moving 0.75/success 1.0）；pairwise win rate；预训练效率核算（GPU-hours）；scaling 四维扫描（模型/数据/序列长/词表）；窗口 H 按动态性选取。
- **警示**：纯离散 latent 对连续量欠拟合（细粒度连续动作弱于真值标签）——最终预测头应连续化。

### 2.9 UniVLA（论文9，HKU）

- **核心**：无监督 IDM 从海量无动作视频提取"任务中心"离散 latent action（codebook 16、每动作 4 token，动作空间从 256⁷ 压缩到 16⁴），next-token prediction 预训练 VLA；**1/20 预训练算力（960 vs 21500 A100-hours）超 OpenVLA**；下游仅 12.6M 解码头。
- **双 codebook 解耦（最可移植设计）**：Stage 1 以语言为条件——第一个 codebook 吸收"任务无关动态"（相机抖动、他人运动 ≈ 我们的天气噪声、日历效应）；Stage 1 冻结后，新初始化的 codebook 专门学"任务中心动作"（≈ 我们的温控设定、PV、结构参数引起的可控转移）。
- **DINOv2 patch 特征作预测目标**（JEPA 思路，非像素）：天然过滤纹理/光照噪声，对 Blender 渲染差异不敏感——直接支持研究方案 §10 的 DINOv2 选择。
- **历史 latent action 回灌 prompt** 形成纠错反馈环（R2R 30.6→47.1）；action chunk 并行解码。
- **评估**：latent 质量 probing（换不同来源 latent 训练下游对比）；数据效率曲线（10% 数据超 OpenVLA 全量）；泛化三轴（光照/干扰物/新物体）。

### 2.10 WorldVLA（论文10，阿里达摩院）

- **核心**：单自回归 Transformer（Chameleon-7B 初始化）统一 action model 与 world model，统一词表 65,536（VQGAN 图像 + 动作 bin 化 + BPE 文本）混训互相增益（动作模型 +4%、世界模型 FVD −10%）；**action attention mask** 阻断动作间自回归误差传播（chunk 生成 +4–23%，越长收益越大）。
- **三条铁证级结论**：
  1. **action-conditioned 世界模型严格优于无条件 video prediction 预训练**（未来不唯一，无条件引入歧义噪声）→ z_{t+1}=D(z_t,u_t) 的 u_t 必要性直接证据；
  2. **world model 预训练 → action model 微调**（62.8%→66.8%）= 世界模型权重是更好的下游初始化；
  3. **模态损失平衡 α=0.04**（图像 token 256/1024 个 vs 动作 token 7 个）→ 多通道异构目标损失加权模板。
- 组件增量 ablation 表（只加 world 数据/只加 mask/全加）是论文实验骨架模板。

### 2.11 Cosmos 3（论文11，NVIDIA 技术报告）

- **核心**：单一 Mixture-of-Transformers 骨干统一理解与生成五模态（language/image/video/audio/action），"预训练→mid-training→post-training"课程。**注意：本篇是 Reasoner+Generator 双塔（AR 推理子序列 + Diffusion 生成子序列），不是 Cosmos 1 的 tokenizer/世界模型/guardrail 三联**。
- **Action 三种训练模式（直接映射我们的任务谱系）**：
  - **Forward dynamics**（干净 action 条件下去噪未来视觉）↔ 负荷预测；
  - **Inverse dynamics**（干净视觉条件下推断 action）↔ 从负荷-PV 轨迹反推隐含设定点/占用（状态重建）；
  - **Policy**（action 与视觉联合去噪）↔ 反事实推演（改 u 看 z 如何变）。
- **工程细节**：action 统一几何表示 + 每域独立输入/输出线性投影共享骨干 + 逐维归一化 [−1,1]；**绝对时间调制 δt=TPS_base/TPS 把不同采样率模态对齐到同一物理时间轴**（电力 15min/天气小时级/日尺度反事实共享一条时间轴）；**action 损失 ×10 补偿小量级**；"干净条件 token 在前、加噪目标在后"的序列布局 = rollout 统一接口；Generator 训练时冻结 Reasoner 塔。
- **数据**：合成数据（SDG 五套）作为一等公民注入 mid-training（action 25% + video transfer 25%）并开源——**Blender/CityEngine+EnergyPlus+OpenDSS 管线就是能源版 SDG**；数据管线 7.8B 图 → 嵌入去重 + 分类过滤 + 结构化 JSON caption。
- **评估**：**Physics-IQ 协议**（给定真实起始上下文，生成续段 vs 真实物理结果，按 real-vs-real 上界归一化 0–100——纯物理保真度隔离测量）；Cosmos HUE 原子化二值人评；**PT-init vs MT-init 对照**（证明 action mid-training 可迁移：DROID FD PSNR 22.99→25.52；LIBERO 新本体 0%→24.6%）；**跨域 action 数据 synergy 矩阵**（两两混训量化正负迁移）。
- **规模**：Edge 4B / Nano 16B（Qwen3-VL-8B 初始化，31T token @1024×GB200）/ Super 64B——仅方法论参照。

---

## 3. 横向综合：研究方案模块 × 文献依据映射表

| 研究方案模块 | 文献依据 | 落地建议 |
|---|---|---|
| §10 Visual Encoder（DINOv2 ViT-S / CLIP ViT-B 冻结） | UniVLA（DINOv2 patch 特征作目标，过滤渲染噪声）、VERA（冻结 DINOv2+DPT 单卡可训）、learnlatent（冻结 V-JEPA）、综述（DINO 系自监督降低视觉噪声敏感度） | **方案选择得到强支持**。优先 DINOv2（语义/几何特征）而非 CLIP（图文对齐目标与几何无关）；特征空间作为一切预测目标，不做像素重构 |
| §11 Electrical Encoder（轻量 Transformer） | Cosmos（绝对时间调制对齐多采样率）、learnlatent（ViT+RoPE 因果 + teacher forcing） | 4–6 层 causal Transformer，d=256；若天气(小时级)与电力(15min)混流，用时间调制而非简单插值对齐 |
| §12 Multimodal State Encoder（concat baseline → cross-attn 主模型） | WorldVLA（统一 token 序列单骨干）、learnlatent/DreamDojo（AdaLN-zero frame-wise 注入）、Cosmos（模态嵌入+共享骨干）、DreamZero（多视角像素拼接画布+缺槽 padding） | v1 用 concat（方案已定，正确）；v2 升级方向按成本排序：AdaLN 条件注入（最便宜）> cross-attention；**注意区分"逐步控制量 u_t"与"静态结构上下文 c"（建筑几何/类型是持久条件，应作上下文编码而非逐步动作注入，DreamDojo 的 chunk 注入原则）** |
| §13 Latent Energy State（核心） | learnlatent（128 维连续 + VCM/KL 容量正则 + 扫描选点 + "rollout 质量≠下游性能"）、AdaWorld（32 维 β-VAE 瓶颈 + UMAP 聚类诊断）、UniVLA（双 codebook 解耦可控/不可控）、综述（RSSM 确定+随机双分量；JEPA 式 latent 预测优于像素） | z_t 取 **64 维连续向量 + KL 或 VCM 容量正则**；做容量扫描实验（正则强度 vs 下游性能双轴图，按下游选点）；可选：确定分量（物理演化）+ 随机分量（占用行为）双分量 RSSM 式设计；诊断用 linear probing + t-SNE/UMAP（方案 §13 已列，正确） |
| §14 World Dynamics Model（小型 Transformer Dynamics） | learnlatent（teacher forcing 单步 latent L1，计算最省）、DreamDojo（相对差分条件化 + chunk 注入 + temporal consistency loss）、WorldVLA（α 损失平衡 + attention mask）、VERA（局部线性 J + 联合 forward-inverse） | 4 层 causal Transformer；损失 = latent L1（teacher forcing）+ **差分一致性损失** ‖Δz − Δẑ‖² +（可选）VERA 式联合逆分支 ‖û_t − u_t‖；u_t 注入用 AdaLN-zero（零初始化） |
| §15 预测任务（1/6/24h，多步 rollout） | DreamDojo（Self-Forcing：student 在自己 rollout 上训练 + 超长生成窗口监督）、AdaWorld（历史加噪 + memory 长度条件）、DreamZero（KV 真值重锚定）、WorldVLA（attention mask 阻断步间误差传播）、综述（Act2Goal 近密远疏多尺度） | 训练三阶段：teacher forcing → 历史加噪/scheduled sampling → self-rollout 窗口监督；评估多步误差-步数曲线（方案 §15.2 已列）；日级以上视野考虑分层时间尺度 |
| §16 Counterfactual（World Model 定位关键） | DreamDojo（专门反事实评估集 + surrogate 效度 Pearson r=0.995）、AdaWorld（latent 干预跨上下文迁移协议 + Oracle 真模拟器对照）、Cosmos（FD/ID/policy 三模式 + Physics-IQ real-vs-real 归一化）、VERA（Jacobian 敏感度图谱）、综述（Counterfactual Consistency 公认缺失指标） | 见 §6 评估蓝图；结构类反事实建模为"z 初始条件偏移+动力学调制"而非逐步扰动；报告 Δ(预测) vs Δ(EnergyPlus 真值) 的敏感度一致性 |
| §17 Baseline | WorldVLA（action-conditioned vs 无条件对照）、LAPA（ActionVLA 真值上界对照）、AdaWorld（Oracle=真模拟器上界） | 除方案所列时序/多模态 baseline 外，**必加 Oracle 行（EnergyPlus/OpenDSS 直接仿真）与"无 u_t 条件"对照**——后者是 WorldVLA 级别的铁证实验 |
| §18 消融 | LARA（受控变量法：只换 z_t 来源）、WorldVLA（组件增量表） | z_t 来源受控实验（预训练 z / 随机投影 PCA / 直接编码器特征）+ 组件增量表（+u_t / +IDM 分支 / +容量正则 / +差分损失逐项累加） |
| §19 泛化 | LAPA（In-Domain/Cross-Env/Cross-Embodiment × Seen/Unseen 矩阵）、UniVLA（泛化三轴）、综述（GemBench 四级递进） | **建筑 = embodiment**：同建筑同气候(in-domain) / 未见天气年+极端天气(cross-env) / 未见建筑类型与结构(cross-embodiment)，× seen/unseen 组合 |
| §20 Sim-to-Real | 综述（SimplerEnv/PolaRiS：仿真评测与真实性能相关性验证）、LAPA（预训练-微调两段式）、learnlatent（10% 域内数据大幅提升） | 保持方案的 Simulation Pretraining → Real Fine-tuning → Real Eval 三段；补一个"仿真评测分数 vs 真实数据表现"的相关性分析（DreamDojo r=0.995 是标杆） |
| §26 Task D 最小 baseline | 全部 11 篇的轻量化共识 | 方案的 DINOv2+Transformer+concat+MLP 方向正确；增强版见 §5 |

---

## 4. 七大可复用设计模式（跨论文共识）

### 模式 A：特征空间预测（JEPA 式），放弃像素生成
UniVLA（DINOv2 特征目标优于像素）、learnlatent（V-JEPA 冻结表征上做动力学）、综述（latent-predictive 列为核心开放方向；FLARE/Being-H0.7 推理时丢生成头不掉性能）、Cosmos（生成虽在 VAE latent 但明确分层）。**对 PowerGrid：z_t 与所有预测目标都在特征/潜空间，无任何图像生成——8GB 显存的根本保障。**

### 模式 B：Inverse Dynamics 双重角色
LAPA/UniVLA/AdaWorld/DreamDojo：IDM 从 (z_t, z_{t+1}) 提取 latent 驱动作代理标签 → 无标注/粗仿真数据大规模预训练；Cosmos ID 模式：从观测转移反推控制 → 状态重建（隐性占用/设定点反演）；learnlatent：联合训练 IDM+forward 互为正则。**变量对应关系劭误提醒：这批文献的 s_t（冻结编码器表征）↔ 我们的 z_t；它们的 latent action ↔ 我们的 u_t。我们比它们优越的地方：u_t 大多可直接观测（天气/PV 容量），无需从视觉推断；但 IDM 分支对不可观测驱动（occupancy）仍有实值。**

### 模式 C：连续低维 latent + 信息容量正则
learnlatent（128 维 + VCM/KL；VQ 失败结论）、AdaWorld（32 维 β-VAE）、DreamDojo（32 维连续跨本体迁移好）、LAPA/UniVLA（离散 VQ 仅适合"模式类"变量）。**z_t = 32–128 维连续 + 正则旋钮（λ_l1/β）+ 容量扫描，外生模式变量（天气型/占用型）可选小 codebook 离散化（UniVLA 双 codebook 解耦）。**

### 模式 D：条件注入工程学
AdaLN-zero frame-wise（learnlatent/DreamDojo，零初始化保护）< cross-attention（LARA）< 统一 token 序列（WorldVLA）按成本递增；相对/差分条件化（DreamDojo rebaseline：设定点、负荷变化量都应差分输入）；chunk 注入与时间粒度对齐（1 个 z_t 对应 1 小时，则该小时天气/占用拼 chunk）；模态损失平衡（WorldVLA α=0.04；Cosmos action×10）。

### 模式 E：多步 rollout 稳定性（训练分布对齐推理分布）
训练侧：teacher forcing → 历史加噪（AdaWorld）→ scheduled sampling / self-rollout 窗口监督（Self-Forcing）；结构侧：attention mask 阻断步间传播（WorldVLA）、历史 latent 回灌纠错（UniVLA）；推理侧：短视野+周期重锚定真值（DreamZero KV 替换）；目标侧：差分一致性损失（DreamDojo）。

### 模式 F：数据策略——仿真为一等公民 + 多样性优先
Cosmos SDG（mid-training 注入仿真域数据是物理一致性关键杠杆）；DreamZero（多样>重复，50% vs 33%）；AdaWorld（偏置采样拓覆盖）；LAPA/DreamDojo（proxy 标签粗仿真预训练 → 精细仿真/真值小数据微调，单 epoch 即最优）。**对应：CityEngine 程序化生成最大化场景多样性（而非精细重仿真少数建筑），EnergyPlus 精细轨迹作 post-train。**

### 模式 G：评估协议栈（从"预测准"到"是 World Model"的证据链）
1. 状态表达：linear probing（方案 §13.1）+ t-SNE/UMAP 聚类诊断（AdaWorld 式）；
2. 预测：MAE/RMSE/MAPE + 多步误差-步数曲线 + **Oracle=EnergyPlus/OpenDSS 直接仿真上界行**；
3. 反事实：专门 held-out 反事实集（DreamDojo）+ Physics-IQ 式 real-vs-real 归一化（用两个不同天气年份仿真差异作"真实上界"）+ 敏感度方向一致性（ΔPred vs ΔGT，可仿 WorldModelBench 二值物理律检查做"能量守恒检查"）；
4. 干预语义：IDM 分支反推 u 的精度（learnlatent controller 接口式）+ future-leakage 突变测试 + cycle-consistency 跨建筑迁移测试；
5. 泛化矩阵：In-Domain/Cross-Env(天气)/Cross-Embodiment(建筑) × Seen/Unseen（LAPA）；
6. surrogate 效度：模型排序与真仿真器排序的相关性（DreamDojo Pearson r）；
7. 消融证据：z_t 来源受控实验（LARA）+ 组件增量表（WorldVLA）+ "无 u_t 条件"对照（WorldVLA 铁证）。

---

## 5. RTX5060（8GB）最小可行配方 v1.1（在方案 Task D 基础上增强）

方案 Task D 原配方（DINOv2 + Transformer + concat + MLP）方向被文献全面支持，以下是吸收 11 篇经验后的增强版：

```text
[冻结] DINOv2 ViT-S/14 —— 建筑俯视图 + 3D 渲染图（拼画布，缺槽 padding）
        → patch tokens → 学习 query 池化（4 query）→ v ∈ R^384
[可训] Electrical Encoder：4 层 causal Transformer, d=256
        输入 P/Q/V/PV/HVAC 历史窗口 L=168h(15min 粒度) + 天气 w_t（时间调制对齐）
[可训] Fusion v1：concat(v, e) → 2 层 MLP → z_t ∈ R^64（连续，LayerNorm）
[可训] Dynamics：4 层 causal Transformer, d=256
        u_t（天气增量、时间特征、设定点）经零初始化 AdaLN-zero 注入
        ẑ_{t+1} = D(z_t, u_t)，teacher forcing 单步 latent L1
[可训] Decoder：G(z) → {P,Q,V,PV,HVAC} 多头回归（连续输出）
[可训，可选 v1.1] IDM 分支：(z_t, z_{t+1}) → û_t（逆动力学，监督=真值 u 或无标注自监督）
[可训，可选 v1.1] 容量正则：KL(q(z)‖N(0,1)) 或 VCM(z)，强度 λ 扫描

损失：L = ‖ẑ_{t+1} − sg(z_{t+1})‖₁              (latent foresight)
        + λ_rec·‖G(z_t) − x_t‖₁                  (状态重建，方案 Task 1)
        + λ_idm·‖û_t − u_t‖₁                     (逆动力学，可选)
        + λ_temp·‖Δz − Δẑ‖²                      (差分一致性，可选)
        + λ_reg·L_capacity(z)                     (容量正则，可选)
总可训参数目标 < 50M（fp16/bf16 + 梯度检查点；DINOv2-S 推理 ~1GB）

对照实验（Go/No-Go 判据 §27-3 直接相关）：
  A. Electrical Only（无视觉）
  B. Visual + Electrical（本模型）
  C. Visual + Electrical + 无 u_t 条件（WorldVLA 式对照）
  D. Oracle：EnergyPlus 直接仿真（上界）
在 Load Forecasting / State Reconstruction / 未见建筑泛化 三个任务上看
B−A 的稳定增益（方案 Go 条件 3）。
```

训练阶段建议（对应模式 E）：
1. Phase 1：teacher forcing，单步；
2. Phase 2：历史加噪（σ 0–0.3 随机）+ scheduled sampling；
3. Phase 3（多步任务需要时）：self-rollout 窗口监督（预测 H=24 步，只在随机窗口算损失）。

---

## 6. 对研究方案文本的具体修订建议

1. **§10 Visual Encoder**：首选从 CLIP 改为 DINOv2（文献一致选 DINO 系；CLIP 的图文对齐目标与建筑几何/能源语义无关），CLIP 降为消融对照（§18.5 已含，保留）。
2. **§12/§14**：明确区分两类外部输入——逐步控制量 u_t（天气增量、设定点调度）与静态结构上下文 c（建筑几何、类型、PV 容量作为持久参数），后者经 building encoder 作为上下文条件（cross-attn 或前缀 token），不进逐步动态注入。这一区分来自 DreamDojo chunk 注入原则与 Cosmos 的域感知投影，能避免"结构参数被当作时变动作"的语义错位。
3. **§13 Latent State**：补"信息容量正则 + 容量扫描"实验（learnlatent 方法学）；补"z_t 只需支撑下游任务（minimal sufficient world model）"的论证引用（综述 open challenge 5）。
4. **§16 Counterfactual**：结构类反事实（高度/窗墙比/面积）建模为 z 的初始条件偏移 + 动力学参数调制，而非逐步扰动（VERA 局部线性的适用边界）；补 Physics-IQ 式归一化与 Oracle 对照。
5. **§18 消融**：加三行——"无 u_t 条件"（WorldVLA 铁证）、"z_t 来源受控"（LARA）、组件增量累加表（WorldVLA）。
6. **§19 泛化**：按 LAPA 矩阵组织为 In-Domain / Cross-Weather / Cross-Building × Seen/Unseen，直接给论文成表。
7. **§21 四任务**：Task 4（反事实）的评估指标具体化为——敏感度方向一致率、ΔPred vs ΔGT 回归 R²、能量守恒二值检查、real-vs-real 归一化得分。
8. **命名**：正文术语可借用综述框架自证定位——"非具身的多模态物理状态世界模型（multimodal physical state world model, non-embodied）"，引用其 open challenge 2（关键物理量在 RGB 中不可见，呼吁 world state 重定义为多模态联合分布）作为立项动机。

---

## 7. 与 Go/No-Go 的关系（基于本次精读的初步判断）

**有利证据**：
- 综述级检索（引用至 2026 年初的具身 WM 综述）对能源/电力/建筑 world model **零提及**——"Visual-Electrical Energy World Model"框架在具身 WM 谱系中无先例（Go 条件 1 的必要非充分证据）；
- 综述 open challenge 2 明确呼吁"把 RGB 之外的关键物理量纳入 world state"——本项目恰好是该呼吁在能源域的首次系统实现，动机有直接文献锚点；
- 方案的架构选型（冻结 DINOv2 + 轻量 Transformer + latent 动力学）与 11 篇文献的轻量化共识完全一致，8GB 可行性有依据。

**仍未关闭的风险**（正式 Go 判断前必须完成）：
- **Task A 未执行**：能源领域自身文献（IEEE TSG/TII、Applied Energy、Energy and Buildings）中的 "world model / latent dynamics / satellite-image load forecasting" 检索仍未做——具身综述零提及 ≠ 能源期刊零撞车；
- 两篇被顶替的原版论文（Gao et al. DreamZero 网络动力学版、Monteiro et al. VERA value-equivalence 版）与"模拟器+学习式决策"场景高度相关，需确认能源域没有同类移植工作；
- Go 条件 2（数据闭环）与条件 3（视觉增益）尚无实验证据，依赖 Task B/C/D 落地。

**建议的执行顺序**：Task A（能源域撞车检索，用 arxiv-watcher + 期刊检索）→ Task C（公开数据检索）→ Task B（EnergyPlus/Blender 可行性）→ Task D（§5 配方跑 A/B/C/D 对照）。

---

## 附：子代理精读的原始报告

4 份完整结构化精读报告已在本报告生成过程中产出（每篇含观测模态/潜在状态/动力学/训练目标/rollout 稳定性/评估/计算规模/借鉴点/不适用点的完整字段）。如需归档，可按本文卡片结构回溯；关键数字与结论均已汇入正文。
