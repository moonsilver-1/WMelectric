# PGWM-v2.1 Step 2：EnergyPlus最小建筑仿真实施规范

## 1.当前任务

当前冻结版本：

**PowerGrid World Model v2.1**

简称：

**PGWM-v2.1**

当前进入正式执行顺序中的：

```text
Step 2
EnergyPlus最小建筑仿真
```

本阶段只完成EnergyPlus最小仿真闭环。

本阶段暂时不实现：

- Blender
- OpenDSS
- DINOv2
- Electrical Encoder
- Structured Latent
- World Dynamics
- Counterfactual World Model
- Inverse Dynamics Model

当前目标是先证明：

> 可以通过统一的Python接口参数化建筑场景，自动调用EnergyPlus，获得PGWM-v2.1 Alpha阶段需要的能源状态和天气状态，并为后续Blender联合生成视觉数据预留统一SceneConfig接口。

---

# 2.Step 2核心目标

Step 2需要完成以下最小数据链路：

```text
SceneConfig
    |
    v
Building Parameters
    |
    v
EnergyPlus Model Generation
    |
    v
EnergyPlus Simulation
    |
    v
Raw Simulation Outputs
    |
    v
Output Extraction
    |
    v
Structured PGWM Energy Trajectory
```

最终每一个场景必须具有唯一：

```text
scene_id
```

并且同一个`scene_id`能够关联：

- 建筑参数
- HVAC参数
- 天气文件
- EnergyPlus模型
- 仿真输出
- 后续Blender视觉观测

---

# 3.Alpha阶段需要获得的状态变量

PGWM-v2.1 Alpha阶段定义电气与能源状态：

\[
x_t=
[
P_t,
P_t^{HVAC},
P_t^{PV},
P_t^{net},
T_t^{indoor}
]
\]

其中：

- \(P_t\)表示时间\(t\)的建筑总有功功率。
- \(P_t^{HVAC}\)表示时间\(t\)的暖通空调功率。
- \(P_t^{PV}\)表示时间\(t\)的光伏发电功率。
- \(P_t^{net}\)表示时间\(t\)的建筑净负荷。
- \(T_t^{indoor}\)表示时间\(t\)的室内温度。

外生天气状态定义为：

\[
w_t=
[
T_t^{out},
H_t,
G_t,
W_t
]
\]

其中：

- \(T_t^{out}\)表示室外空气温度。
- \(H_t\)表示相对湿度。
- \(G_t\)表示太阳辐照度。
- \(W_t\)表示风速。

---

# 4.净负荷定义

保留建筑总功率\(P_t\)和净负荷\(P_t^{net}\)两个变量。

定义：

\[
P_t^{net}
=
P_t-P_t^{PV}
\]

其中：

- \(P_t\)表示建筑侧总用电功率。
- \(P_t^{PV}\)表示现场光伏发电功率。
- \(P_t^{net}\)表示建筑从外部电网实际获得的净功率。

虽然\(P_t^{net}\)可以由另外两个变量计算得到，但当前数据层仍然同时保存三者。

原因是后续反事实评估主要直接使用：

\[
P_t^{net}
\]

作为光伏干预后的核心物理指标。

---

# 5.Step 2暂时不要求光伏完整实现

Step 2的第一阶段重点是EnergyPlus建筑负荷和HVAC状态。

因此允许按照以下顺序实现。

## Step 2A

先跑通：

\[
P_t
\]

\[
P_t^{HVAC}
\]

\[
T_t^{indoor}
\]

以及天气：

\[
T_t^{out},
H_t,
G_t,
W_t
\]

此阶段允许暂时设置：

\[
P_t^{PV}=0
\]

因此：

\[
P_t^{net}=P_t
\]

---

## Step 2B

在最小建筑仿真稳定后增加PV模块。

得到：

\[
P_t^{PV}
\]

并重新计算：

\[
P_t^{net}
=
P_t-P_t^{PV}
\]

PV不是Step 2A跑通的阻塞条件。

---

# 6.EnergyPlus环境要求

优先使用EnergyPlus官方版本和官方Python API。

推荐技术栈：

```text
EnergyPlus
+
EnergyPlus Python API
+
Python 3.x
```

可以使用：

```text
eppy
```

辅助修改IDF文件。

但是项目不能把核心仿真调用完全绑定到只支持旧EnergyPlus版本的第三方封装。

推荐原则：

```text
EnergyPlus Official API
    |
    +--> Main Simulation Interface

eppy
    |
    +--> Optional IDF Editing Helper
```

---

# 7.第一个目标：跑通官方样板建筑

首先不要自己从零写复杂IDF。

优先选择EnergyPlus官方ExampleFiles中的简单建筑。

要求：

1. 建筑结构简单。
2. HVAC系统完整。
3. 能够输出建筑负荷。
4. 能够输出HVAC功率。
5. 能够输出Zone Mean Air Temperature。
6. 能够使用EPW天气文件运行。

第一阶段只要求：

```text
Single Building
+
Single Climate File
+
One-Year Simulation
```

完整跑通。

---

# 8.时间分辨率

第一版优先使用：

```text
Hourly
```

即每小时一个状态。

因此一天包含：

\[
24
\]

个时间步。

一年约包含：

\[
8760
\]

个时间步。

第一版不需要立即做15分钟粒度。

原因是Step 2主要验证数据闭环，不验证最终预测性能。

待pipeline稳定后，再考虑：

```text
15-minute
```

或更高时间分辨率。

---

# 9.SceneConfig统一接口

从Step 2开始正式建立：

```python
SceneConfig
```

所有后续模块必须围绕同一份SceneConfig运行。

建议字段如下：

```yaml
scene_id: scene_000001

building:
  building_type: office
  footprint_length: 30.0
  footprint_width: 20.0
  height: 12.0
  orientation: 0.0
  wwr: 0.30
  roof_type: flat
  envelope_type: standard

pv:
  capacity_kw: 0.0
  layout: none

hvac:
  hvac_type: ideal_loads
  cooling_setpoint_c: 24.0
  heating_setpoint_c: 20.0

weather:
  climate_zone: climate_01
  weather_year: year_01
  weather_file: weather/example.epw

occupancy:
  profile: office_default
```

---

# 10.SceneConfig设计原则

SceneConfig必须满足：

```text
One SceneConfig
        |
        +--> EnergyPlus Adapter
        |
        +--> Blender Adapter
        |
        +--> OpenDSS Adapter
```

其中：

- EnergyPlus Adapter负责生成能源状态。
- Blender Adapter后续负责生成建筑视觉。
- OpenDSS Adapter后续负责生成馈线电气状态。

因此SceneConfig不能出现只对EnergyPlus有意义、但无法与视觉场景对应的模糊字段。

例如：

```text
building_height
```

必须同时用于：

- EnergyPlus建筑几何
- Blender建筑几何

这样后续Context Intervention时才能做到参数同步。

---

# 11.Scene ID规范

每个场景具有唯一：

```text
scene_id
```

推荐格式：

```text
scene_000001
scene_000002
scene_000003
...
```

后续反事实样本可以使用：

```text
scene_000001_cf_001
```

或者另外维护：

```text
base_scene_id
```

和：

```text
counterfactual_scene_id
```

---

# 12.最小项目目录结构

建议GLM直接创建：

```text
energyplus_minimal/
├── README.md
├── requirements.txt
├── configs/
│   ├── scene_000001.yaml
│   └── weather_registry.yaml
├── templates/
│   └── base_building.idf
├── weather/
│   └── example.epw
├── src/
│   ├── __init__.py
│   ├── scene_config.py
│   ├── idf_builder.py
│   ├── run_energyplus.py
│   ├── extract_outputs.py
│   ├── batch_runner.py
│   └── utils.py
├── outputs/
│   └── scene_000001/
│       ├── config.yaml
│       ├── model.idf
│       ├── eplusout.csv
│       ├── trajectory.csv
│       └── metadata.json
└── tests/
    ├── test_scene_config.py
    ├── test_single_run.py
    ├── test_parameter_change.py
    └── test_output_schema.py
```

---

# 13.scene_config.py职责

实现统一的数据类。

推荐使用：

```python
@dataclass
class SceneConfig:
    ...
```

或者：

```python
pydantic.BaseModel
```

SceneConfig负责：

1. 读取YAML或JSON。
2. 参数合法性检查。
3. Scene ID管理。
4. 向EnergyPlus Adapter提供参数。
5. 后续向Blender Adapter提供相同参数。
6. 保存完整场景配置快照。

---

# 14.idf_builder.py职责

`idf_builder.py`负责：

```text
Base IDF
+
SceneConfig
        ↓
Parameterized IDF
```

第一版至少支持修改：

- footprint_length
- footprint_width
- height
- orientation
- wwr
- cooling_setpoint
- heating_setpoint

第一轮不要求支持所有材料和复杂建筑结构。

---

# 15.第一批必须参数化的变量

优先顺序如下。

## Level 1

必须实现：

```text
footprint_length
footprint_width
height
orientation
wwr
cooling_setpoint
heating_setpoint
weather_file
```

---

## Level 2

Step 2后期增加：

```text
building_type
envelope_type
occupancy_profile
```

---

## Level 3

暂时延后：

```text
roof_type
pv_layout
complex_facade
multi-zone_geometry
```

---

# 16.run_energyplus.py职责

输入：

```text
SceneConfig
+
Parameterized IDF
+
EPW
```

输出：

```text
EnergyPlus Raw Outputs
```

要求支持：

```bash
python run_energyplus.py --config configs/scene_000001.yaml
```

或者：

```bash
python -m src.run_energyplus --config configs/scene_000001.yaml
```

运行结束后必须明确返回：

```text
SUCCESS
```

或者：

```text
FAILED
```

不能仅依赖人工查看文件判断是否运行成功。

---

# 17.错误检查

每一次EnergyPlus仿真必须检查：

```text
eplusout.err
```

并至少解析：

- Warning数量
- Severe Error数量
- Fatal Error数量

只有：

```text
Fatal Error = 0
```

才能标记场景为成功。

推荐metadata保存：

```json
{
  "scene_id": "scene_000001",
  "simulation_success": true,
  "warnings": 2,
  "severe_errors": 0,
  "fatal_errors": 0
}
```

---

# 18.extract_outputs.py职责

负责把EnergyPlus原始输出转换成PGWM统一格式。

最终输出：

```text
trajectory.csv
```

每行对应一个时间步。

---

# 19.trajectory.csv最低字段

建议第一版：

```text
scene_id
timestamp

outdoor_temperature_c
relative_humidity_pct
solar_irradiance_wm2
wind_speed_ms

total_load_kw
hvac_load_kw
pv_generation_kw
net_load_kw
indoor_temperature_c

hvac_cooling_setpoint_c
hvac_heating_setpoint_c
```

---

# 20.功率单位统一

EnergyPlus内部很多变量以：

```text
W
J
```

等形式输出。

PGWM数据集统一保存：

```text
Power:
kW

Energy:
kWh

Temperature:
°C

Solar Irradiance:
W/m²

Wind Speed:
m/s
```

例如：

\[
P_{kW}
=
\frac{P_W}{1000}
\]

其中：

- \(P_W\)表示瓦特单位功率。
- \(P_{kW}\)表示千瓦单位功率。

---

# 21.天气变量同步

天气状态必须与每一个能源时间步严格对齐。

因此每个时间步都要保存：

\[
w_t=
[
T_t^{out},
H_t,
G_t,
W_t
]
\]

不能只保存EPW文件路径而不保存实际时间序列。

---

# 22.天气多样性接口

虽然Step 2最小样板只需要一个EPW，但代码从第一天开始就必须支持多个天气文件。

建议建立：

```yaml
weather_registry:
  climate_01:
    train:
      - weather_a.epw
    validation:
      - weather_b.epw
    test:
      - weather_extreme.epw

  climate_02:
    train:
      - weather_c.epw
    validation:
      - weather_d.epw
    test:
      - weather_extreme_02.epw
```

---

# 23.正式数据集天气目标

后续正式PGWM数据集至少包含：

\[
N_{climate}\geq3
\]

个气候区域。

每个气候区域至少准备：

\[
N_{weather}\geq2
\]

套不同天气条件或不同天气年份。

建议：

```text
3+ Climate Zones
×
2+ Weather Years
```

极端天气年独立保留给Cross-Weather测试。

---

# 24.Cross-Weather数据划分

不能随机拆分同一个天气文件的时间段后就称为Cross-Weather。

真正的Cross-Weather测试需要：

```text
Train:
Weather Files A/B/C

Test:
Unseen Weather File D
```

更强的版本：

```text
Train:
Normal Weather Years

Test:
Extreme Weather Year
```

---

# 25.建筑参数修改测试

至少设计一个最简单的Parameter Change Test。

例如：

基础场景：

```text
WWR = 0.30
```

得到：

\[
X^{base}
\]

修改为：

```text
WWR = 0.50
```

得到：

\[
X^{cf}
\]

系统必须自动：

1. 修改SceneConfig。
2. 重建IDF。
3. 运行EnergyPlus。
4. 保存新的trajectory。
5. 保持原始场景不被覆盖。

---

# 26.HVAC控制修改测试

Driver Intervention最小测试：

基础：

```text
Cooling Setpoint = 24°C
```

反事实：

```text
Cooling Setpoint = 27°C
```

运行两次EnergyPlus。

获得：

\[
P_t^{HVAC,base}
\]

和：

\[
P_t^{HVAC,cf}
\]

用于验证未来Driver Intervention Oracle生成流程。

---

# 27.天气轨迹修改测试

Step 2不要求自己修改EPW内部天气。

但必须证明系统可以：

```text
SceneConfig A
→
weather_A.epw

SceneConfig B
→
weather_B.epw
```

自动选择不同天气文件并完成仿真。

这为未来：

```text
Exogenous Trajectory Intervention
```

提供基础。

---

# 28.批量运行接口

实现：

```python
batch_runner.py
```

输入：

```text
configs/
```

输出：

```text
outputs/
```

要求支持：

```bash
python -m src.batch_runner --config_dir configs/
```

自动执行：

```text
scene_000001
scene_000002
scene_000003
...
```

---

# 29.批量运行结果汇总

批量完成后输出：

```text
batch_summary.csv
```

建议字段：

```text
scene_id
simulation_success
runtime_seconds
warning_count
severe_error_count
fatal_error_count
trajectory_rows
output_path
```

---

# 30.数据归一化暂时不要放进EnergyPlus Pipeline

Step 2只保存真实物理量。

例如：

```text
125.4 kW
24.7 °C
650 W/m²
```

不要在数据生成阶段转换成：

```text
0.72
-0.31
1.24
```

模型训练时再单独执行全训练集标准化：

\[
\tilde{x}
=
\frac{x-\mu_{train}}
{\sigma_{train}}
\]

其中：

- \(\mu_{train}\)表示训练集均值。
- \(\sigma_{train}\)表示训练集标准差。

---

# 31.禁止逐建筑归一化

严禁：

```text
Each Building
→
Independent Min-Max Scaling
```

原因是视觉的重要信息之一就是建筑规模。

例如：

```text
Small Building
vs
Large Building
```

视觉可以观察到尺度差异。

这种尺度差异应该对应真实绝对负荷差异。

逐建筑归一化会人为消除这一信号。

---

# 32.后续Blender兼容性

Step 2暂时不安装和运行Blender。

但是SceneConfig必须已经能够支持：

```text
footprint_length
footprint_width
height
orientation
wwr
roof_type
pv_capacity
pv_layout
```

这样后续Blender Adapter可以直接读取同一配置。

---

# 33.Parameter-Consistent Pipeline最低验证

Step 2阶段至少证明：

```text
SceneConfig
    |
    +--> EnergyPlus
```

能够稳定工作。

Step 3后扩展：

```text
SceneConfig
    |
    +--> EnergyPlus
    |
    +--> Blender
```

Beta阶段再扩展：

```text
SceneConfig
    |
    +--> EnergyPlus
    |
    +--> Blender
    |
    +--> OpenDSS
```

---

# 34.Step 2九项验收标准

必须逐条完成。

## Acceptance 1

能够通过Python自动生成或修改建筑参数。

验收：

```text
PASS / FAIL
```

---

## Acceptance 2

能够通过Python批量调用EnergyPlus。

验收：

```text
PASS / FAIL
```

---

## Acceptance 3

能够获得小时级或更高时间分辨率的建筑负荷。

验收：

```text
PASS / FAIL
```

---

## Acceptance 4

能够获得HVAC负荷。

验收：

```text
PASS / FAIL
```

---

## Acceptance 5

能够获得室内温度。

验收：

```text
PASS / FAIL
```

---

## Acceptance 6

能够同步保存天气输入。

至少包括：

\[
T_t^{out},
H_t,
G_t,
W_t
\]

验收：

```text
PASS / FAIL
```

---

## Acceptance 7

同一个Scene ID能够唯一关联：

- 配置
- IDF
- EPW
- 原始结果
- PGWM trajectory

验收：

```text
PASS / FAIL
```

---

## Acceptance 8

修改建筑参数后能够自动重新生成模型并重新仿真。

验收：

```text
PASS / FAIL
```

---

## Acceptance 9

SceneConfig可以被未来Blender Adapter直接复用。

当前不要求安装Blender。

只要求证明几何参数接口已经独立于EnergyPlus实现。

验收：

```text
PASS / FAIL
```

---

# 35.Step 2最终验收表

README必须包含：

|验收项|状态|证据|
|---|---|---|
|Python修改建筑参数|PASS/FAIL|测试文件或输出路径|
|批量调用EnergyPlus|PASS/FAIL|batch_summary.csv|
|小时级负荷|PASS/FAIL|trajectory.csv|
|HVAC负荷|PASS/FAIL|trajectory.csv|
|室内温度|PASS/FAIL|trajectory.csv|
|天气同步|PASS/FAIL|trajectory.csv|
|Scene ID关联|PASS/FAIL|scene目录|
|参数修改后重仿真|PASS/FAIL|base/counterfactual结果|
|Blender接口可复用|PASS/FAIL|SceneConfig定义|

九项全部：

```text
PASS
```

才能进入Step 3。

---

# 36.Alpha阶段IDM启用时机

当前Step 2完全不实现IDM。

后续模型阶段按照：

```text
Alpha-1
No IDM

Alpha-2
Add IDM
```

因此Alpha-1训练目标定义为：

\[
\mathcal{L}^{\alpha1}
=
\mathcal{L}_{dyn}
+
\lambda_{env}\mathcal{L}_{env}
+
\lambda_{energy}\mathcal{L}_{energy}
+
\lambda_{reg}\mathcal{L}_{reg}
\]

其中：

- \(\mathcal{L}_{dyn}\)表示潜在状态动力学损失。
- \(\mathcal{L}_{env}\)表示环境潜在状态恢复损失。
- \(\mathcal{L}_{energy}\)表示能源潜在状态恢复损失。
- \(\mathcal{L}_{reg}\)表示潜在状态容量正则。
- \(\lambda_{env}\)、\(\lambda_{energy}\)、\(\lambda_{reg}\)分别表示对应损失的权重。

Alpha-2才增加：

\[
\lambda_{inv}\mathcal{L}_{inv}
\]

其中：

- \(\mathcal{L}_{inv}\)表示Inverse Dynamics损失。
- \(\lambda_{inv}\)表示Inverse Dynamics损失权重。

---

# 37.本阶段禁止提前实现的内容

为了防止项目跑偏，Step 2期间不要实现：

```text
DINOv2
Transformer Forecasting
PatchTST
TimesNet
Structured Latent
World Dynamics
Inverse Dynamics
Counterfactual Neural Model
OpenDSS
Blender Rendering
Cross Attention
Mamba
LLM
```

只做：

```text
EnergyPlus
+
SceneConfig
+
Simulation Automation
+
Output Extraction
+
Data Consistency
```

---

# 38.Step 2结束后的正式输出

至少提交：

```text
energyplus_minimal/
```

完整工程。

以及：

```text
STEP2_REPORT.md
```

---

# 39.STEP2_REPORT.md内容

必须包括：

## 39.1环境信息

```text
OS
Python Version
EnergyPlus Version
Python API Version
eppy Version
```

---

## 39.2最小场景

记录：

```text
scene_id
building_type
geometry
WWR
HVAC
weather_file
simulation_period
timestep
```

---

## 39.3输出变量

列出实际从EnergyPlus获得的变量名称及单位。

必须明确它们如何映射到：

\[
x_t
\]

和：

\[
w_t
\]

---

## 39.4九项验收

逐项：

```text
PASS / FAIL
```

---

## 39.5参数修改实验

至少展示：

```text
WWR 0.30
vs
WWR 0.50
```

或者：

```text
Cooling Setpoint 24°C
vs
Cooling Setpoint 27°C
```

证明自动重仿真可工作。

---

## 39.6遗留问题

只记录真实未解决问题。

不要为了完成报告把失败项写成成功。

---

# 40.给GLM5.3的直接执行指令

请严格按照PGWM-v2.1冻结设计开始执行Step 2：EnergyPlus最小建筑仿真。

当前只完成EnergyPlus数据闭环，不实现Blender、OpenDSS和任何World Model网络。

请完成以下任务：

1. 安装并验证EnergyPlus及其Python API。
2. 优先使用官方EnergyPlus API作为仿真入口，可以使用eppy辅助修改IDF。
3. 跑通一个官方简单建筑样例和一个EPW天气文件。
4. 建立统一SceneConfig。
5. SceneConfig必须独立于EnergyPlus实现，并能够被未来Blender和OpenDSS Adapter复用。
6. 实现Python参数化修改建筑几何、WWR、朝向和HVAC Setpoint。
7. 实现自动EnergyPlus调用。
8. 实现批量运行。
9. 自动检查eplusout.err中的Warning、Severe和Fatal Error。
10. 提取小时级建筑总负荷、HVAC负荷、室内温度和天气序列。
11. 第一阶段允许PV功率设为0，后续再接PV。
12. 保存真实绝对物理单位，不做逐建筑归一化。
13. 每一个场景建立唯一scene_id。
14. 每个scene目录保存完整配置、IDF、原始结果、标准trajectory和metadata。
15. 实现至少一个建筑参数修改后的自动重仿真实验。
16. 从代码设计上支持多个EPW文件。
17. 为未来Cross-Weather实验预留climate_zone、weather_year和weather_file字段。
18. 完成PGWM-v2.1 §68中的9项Step 2最低验收标准。
19. 最终生成STEP2_REPORT.md。
20. 九项验收必须逐项给出PASS或FAIL以及对应证据，不允许只写总体运行成功。

当前阶段不要实现：

- Blender
- OpenDSS
- DINOv2
- Transformer
- PatchTST
- Structured Latent
- World Dynamics
- IDM
- Counterfactual Neural Model

Step 2通过以后再进入Step 3统一场景参数和视觉能源联合生成。