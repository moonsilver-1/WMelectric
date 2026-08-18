# PGWM-v2.1 Step 2 报告：EnergyPlus 最小建筑仿真闭环

日期：2026-08-18 ｜ 规范：`08_Step2_EnergyPlus实施规范.md`（PGWM-v2.1 §68）
结论：**九项验收全部 PASS，Step 2 完成，可进入 Step 3（统一场景参数 + Blender 视觉联合生成）。**

---

## 1. 环境信息

| 项 | 值 |
|---|---|
| OS | Windows 11 (win32 10.0.26200 x64) |
| Python | 3.12.4（uv 管理，`uv.lock` 锁定，清华 PyPI 镜像） |
| EnergyPlus | 26.1.0-6f2e40d102（官方安装器，`D:\EnergyPlusV26-1-0`） |
| 仿真入口 | 官方 CLI `energyplus.exe`（subprocess 调用；未绑定第三方封装） |
| eppy | 0.6.3（已装入环境作备用 IDF 编辑器；当前管线用模板+token 替换，不依赖 eppy） |
| pandas / pydantic / pyyaml | 3.0.5 / 2.13.4 / 6.x |
| 单场景仿真耗时 | 约 2.5–3.3 秒（全年 8760 小时，含输出提取） |

## 2. 最小场景（scene_000001）

```text
building_type: office    footprint: 30m x 20m (600 m2)    height: 12m
orientation: 0deg    WWR: 0.30    roof: flat
HVAC: ideal_loads (ZoneHVAC:IdealLoadsAirSystem, DualSetpoint 24/20 C)
weather: USA_IL_Chicago-OHare TMY3 (climate_chicago)
period: 全年 1/1-12/31    timestep: 输出 Hourly（内部 4/h）
内扰: 18.6 m2/人, 灯 10 W/m2, 设备 12 W/m2（工作日/周末 schedule）
```

工程结构：`src/scene_config.py`（统一 SceneConfig）、`src/idf_builder.py`（模板参数化）、`src/run_energyplus.py`（调用+err 分级）、`src/extract_outputs.py`（trajectory 提取）、`src/batch_runner.py`（批量+汇总）、`templates/base_building.idf`（参数化模板）、`configs/`（场景 YAML + weather_registry）、`tests/test_pipeline.py`（验收测试）。

## 3. 输出变量映射（EnergyPlus → x_t / w_t）

| PGWM 字段 | EnergyPlus 来源 | 单位 |
|---|---|---|
| total_load_kw | Electricity:Facility + DistrictCooling:Facility + DistrictHeatingWater:Facility（J/h → kW） | kW |
| hvac_load_kw | DistrictCooling:Facility + DistrictHeatingWater:Facility | kW |
| pv_generation_kw | Step 2A 恒 0（Step 2B 接 Generator:PVWatts） | kW |
| net_load_kw | total_load_kw − pv_generation_kw | kW |
| indoor_temperature_c | Zone Mean Air Temperature | °C |
| outdoor_temperature_c / relative_humidity_pct / wind_speed_ms | Site Outdoor Air Drybulb / RH / Wind Speed | °C / % / m/s |
| solar_irradiance_wm2 | Site Direct + Diffuse Solar Radiation Rate per Area | W/m² |
| hvac_cooling/heating_setpoint_c | SceneConfig 回填 | °C |

保存绝对物理单位，无逐建筑归一化（规范 §30/§31）。时间戳已处理 E+ 的 `24:00:00` → 次日 `00:00:00`。

## 4. 九项验收（tests/test_pipeline.py 输出）

| 验收项 | 状态 | 证据 |
|---|---|---|
| A1 Python 修改建筑参数 | **PASS** | SceneConfig 加载/校验/copy_with 点路径；非法 wwr=1.5 被拒 |
| A2 批量调用 EnergyPlus | **PASS** | batch_summary.csv：3 场景全部 success，~3s/场景 |
| A3 小时级负荷 | **PASS** | 8760 行，total_load_kw 均值 10.98 kW（含基础电负荷） |
| A4 HVAC 负荷 | **PASS** | 年 HVAC 52.0 MWh（DistrictCooling+Heating 表计） |
| A5 室内温度 | **PASS** | 20.0–24.0 °C，严格落在双设定点带内 |
| A6 天气同步 | **PASS** | T_out/RH/G/W 逐小时与能源状态同表保存 |
| A7 Scene ID 关联 | **PASS** | 每场景目录含 config.yaml/model.idf/eplusout.csv/trajectory.csv/metadata.json |
| A8 参数修改重仿真 | **PASS** | WWR 0.3→0.5：96→109 MWh（+）；setpoint 24→27：52→42 MWh（−）；原场景未被覆盖 |
| A9 Blender 接口可复用 | **PASS** | 几何字段为纯数值（无 E+ 对象泄漏），朝向经 Building North Axis 单字段控制 |

## 5. 三类干预自动重仿真实验（v2.1 §28 三分法验证）

| 干预类型 | 实验 | 年总能耗 | 年 HVAC | Δ | 方向 |
|---|---|---|---|---|---|
| 基准 | WWR=0.30, SP=24°C, Chicago | 96.2 MWh | 52.0 MWh | — | — |
| Context | WWR 0.30→0.50 | 108.6 MWh | 64.5 MWh | **+12.5** | ✅ 窗墙比增大→负荷升 |
| Driver | Cooling SP 24→27°C | 86.1 MWh | 42.0 MWh | **−10.0** | ✅ 设定点上移→冷量降（Rule 3） |
| Exogenous | Chicago→Tampa | 124.3 MWh | 80.2 MWh | **+28.1** | ✅ 炎热气候→HVAC 大幅升 |

三个方向均与物理规律一致；天气文件经 SceneConfig 字段切换（Cross-Weather 接口已就绪，weather_registry.yaml 已含 5 个 EPW 的 train/val/test 分组）。

## 6. 调试记录（EnergyPlus 26.1 与旧文档的差异，Step 3+ 会再遇到）

1. `BuildingSurface:Detailed` 在 Zone Name 后新增 **Space Name** 字段；
2. `People` 对象已无 CO2 Generation Rate 字段（Sensible Heat Fraction 后直接是 Activity Schedule）；
3. `WindowMaterial:Glazing` 字段序为 Name→OpticalType→SpectralSet→**Thickness→SolarT→FrontSolarR→BackSolarR→VisT→FrontVisR→BackVisR→IRT→FrontEmiss→BackEmiss→Conductivity**（无成对透射）；
4. `Lights`/`ElectricEquipment` 的 `Watts/Area` 数值必须放第 6 字段（第 5 是 Design Level），错位会静默把负荷变成几瓦；
5. `ZoneControl:Thermostat` 的 control_type_schedule_name 为必填（用常值 4 = DualSetpoint）；
6. 太阳分布 `FullInteriorAndExterior` 对简单盒式几何报 CHKBKS severe，按提示用 `FullExterior`；
7. 输出变量名以 `eplusout.rdd` 为准（如 Site Direct/Diffuse Solar Radiation **Rate per Area**）；
8. IdealLoads 的冷热能耗在 DistrictCooling/DistrictHeatingWater 表计，不在电表。

## 7. 遗留问题（真实未解决项）

1. **PV 未实现**（Step 2B）：`pv.capacity_kw>0` 会显式抛 NotImplementedError；pv_generation_kw 恒 0；
2. **Level 2 参数未生效**：building_type / envelope_type / occupancy_profile 字段已存在于 SceneConfig 但尚未改变 IDF 生成（模板当前只有一种墙体构造和 office 内扰 schedule）；
3. **roof_type 未参数化**（Level 3）：视觉字段已预留，IDF 恒为平屋顶；
4. **HVAC 为 ideal loads**：报告的是 zone 需热量/冷量（district meter），不是真实空气系统电耗——Step 2A 设计如此，接 OpenDSS 前需决定是否换算 COP；
5. **4 个无害 Warning**（Schedule type "Any Number" 未校验类）与 eppy 未实际使用（备用）；
6. 单机串行批量：1000+ 场景 × 3s ≈ 1 小时可行，但 Step 3 起建议多进程并行。

## 8. 与 v2.1 §68 验收条款的对应

九项逐条 PASS（§34/§35 表格见上）；规范 §40 的 20 条执行指令中，第 11（PV 置 0）与第 16-17（多 EPW 字段）按设计执行，其余全部落实。九项验收证据均可由 `tests/test_pipeline.py` 复现。
