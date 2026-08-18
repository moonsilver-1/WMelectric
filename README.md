# energyplus_minimal — PGWM-v2.1 Step 2

EnergyPlus 参数化仿真闭环：`SceneConfig → IDF → energyplus.exe → trajectory.csv`。
完整验收与调试记录见 `STEP2_REPORT.md`（9/9 PASS）。

## 快速使用

```bash
# 单场景
uv run python -m src.run_energyplus --config configs/scene_000001.yaml

# 提取（run 已自动调用，手动补跑用）
uv run python -m src.extract_outputs --scene-dir outputs/scene_000001

# 批量
uv run python -m src.batch_runner --config_dir configs/

# 九项验收测试
uv run python -m tests.test_pipeline
```

## 结构

```
configs/          scene_*.yaml + weather_registry.yaml（5 EPW 的 train/val/test 分组）
templates/        base_building.idf 参数化模板（token 由 idf_builder 填充）
src/
  scene_config.py 统一 SceneConfig（几何字段为纯数值，供 Blender/OpenDSS 复用）
  idf_builder.py  SceneConfig → IDF（几何/朝向/WWR/设定点）
  run_energyplus.py 调用仿真 + eplusout.err 分级（Fatal=0 才算成功）
  extract_outputs.py eplusout.csv → trajectory.csv（绝对物理单位）
  batch_runner.py 批量 + batch_summary.csv
tests/test_pipeline.py 九项验收
outputs/<scene_id>/ config.yaml, model.idf, eplusout.*, trajectory.csv, metadata.json
```

EnergyPlus 26.1.0 安装于 `D:\EnergyPlusV26-1-0`（路径在 `src/run_energyplus.py` 顶部可改）。

## 约束（规范规定）

- 数据层只存真实物理单位（kW/°C/W·m⁻²），禁止逐建筑归一化；
- 数据划分必须 Building-Level Split；
- Step 2 不实现：PV（2B 接 Generator:PVWatts）、Blender、OpenDSS、任何模型网络。
