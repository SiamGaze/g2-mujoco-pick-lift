# 智元 G2 × MuJoCo 抓取放入托盘

把智元精灵 G2（`g2_crsB_swiftpicker`）放进 MuJoCo 4.2，跑通右臂抓取方块并放入托盘；同时输出官方三路 RGB 相机、外部主视角，以及工厂房间示例。

## 视频

四视角（主视角 + head + 双腕；点击打开 MP4）：

[![四视角抓取](results/factory_room/four_view.gif)](results/factory_room/four_view_720.mp4)

## 一键安装 / 运行

```bash
./install.sh
./run.sh --factory   # 工厂房间示例（上面的视频）
./run.sh             # 原来的简单桌面场景
```

`./install.sh` 会创建或复用 `.venv`，安装 `pyproject.toml` 中的依赖和 `g2-pick-lift` 命令（优先用 `uv`，否则用 pip）。需要 Python 3.12（当前验证版本）。

主要参数：`--scene` 选择场景，`--out-dir` 指定输出目录，`--no-render` 只跑物理，`--no-views` 只输出主视角。

工厂场景里 G2 已移动到房间的 **handoff table**，桌面有 6 个物理方块。默认抓红色方块；其他目标用 `--target`（全部已验证可抓取并放入托盘）。视觉上补回了工具箱、锤子、螺丝刀、扳手、库存箱和标签，并增加了工位顶光阴影；G2 的调试 site 标记已隐藏。VisualDelivery 的大规模库存约 62 万三角形，本次没有加回，以控制包体。

```bash
./run.sh --factory --target prop_blue
```

可选：`cube`、`prop_blue`、`prop_green`、`prop_yellow`、`prop_purple`、`prop_orange`。

## 结果

| 项目 | 结果 |
|---|---|
| 任务 | `success=true`（`pick_and_place`） |
| 放入托盘 | `in_tray=true` |
| 峰值高度 | 约 0.218 m |
| 仿真时长 | 10.35 s |
| 场景 | 原桌面场景（带托盘）、工厂 handoff table 场景（6 个可抓取方块 + 托盘） |

当前 [`results/`](results/) 只保留最新的工厂房间这一份结果；指标见 [`results/factory_room/pick_lift_metrics.json`](results/factory_room/pick_lift_metrics.json)。

## 目录与扩展

- 主任务：[`tasks/pick_lift.py`](tasks/pick_lift.py)
- 控制器/相机：[`g2task/`](g2task/)
- 工厂房间资产与提取说明：[`assets/factory_room/README.md`](assets/factory_room/README.md)
- 技术细节（相机、碰撞、控制器、已知限制）：[`docs/TECHNICAL.md`](docs/TECHNICAL.md)

## 许可证

- 本仓库自有代码：MIT，见 [`LICENSE`](LICENSE)。
- G2 官方模型：Apache-2.0，见 [`vendor/LICENSE.genie_sim_robot_model`](vendor/LICENSE.genie_sim_robot_model)；来源与改动见 [`vendor/PROVENANCE.md`](vendor/PROVENANCE.md)。
- 相机标定：来自官方 Genie Sim 示例，按上游条款使用。
- 工厂房间资产：来自 ESEnv-2k，截至 2026-12-21 项目 hub 仍标注许可为 `To be announced`，**不在 MIT 范围内**。本仓库按现状公开并保留这些派生资产；这不表示已获得上游授权，使用/再分发前请自行确认 ESEnv-2k 的许可条款，详见 [`assets/factory_room/README.md`](assets/factory_room/README.md)。
