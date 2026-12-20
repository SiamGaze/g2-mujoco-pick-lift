# Technical details

This file preserves the detailed notes that used to live in the main README.

## 三视角/四视角相机（head / hand_left / hand_right + main）

G2 有 3 个 RGB-D 相机：头部 1 个、左右腕各 1 个。官方 Genie Sim 的 `rgb_camera_calibration` 正好把这三路记为 `head`、`hand_left`、`hand_right`，本目录直接使用该标定：

| 相机 | mount frame（官方标定） | 在 MuJoCo 中的父 body | 视频分辨率 | intrinsics 原分辨率 | 竖直 FOV |
|---|---|---|---:|---:|---:|
| `head` | `head_link3` | `head_link3` | 640×400 | 640×400 | 66.24° |
| `hand_left` | `arm_l_end_link` | `arm_l_link7` | 640×528 | 1280×1056 | 94.75° |
| `hand_right` | `arm_r_end_link` | `arm_r_link7` | 640×528 | 1280×1056 | 97.26° |

- **外参**：`assets/camera_calibration.json` 保存官方 `camera_to_mount`（相机在 mount frame 中的位姿；相机轴 x=right、y=up、z=backward，与 MuJoCo 相机一致）。腕部相机在官方标定里以 `arm_{l,r}_end_link` 为 mount frame；本模型的 MJCF 已把该固定 link 融合进 `arm_{l,r}_link7`，所以构建场景时用官方 URDF 的固定关节 `xyz="0.09 0 0", rpy="pi -pi/2 0"` 做了复合。
- **内参**：官方 OpenCV pinhole 参数（`fx/fy/cx/cy` 及 `k1..k6, p1, p2`）原样保存在 JSON 里；MuJoCo 渲染是**无畸变 pinhole**，主点位于图像中心，`fovy` 由 `height/fy` 换算。下游需要投影时请用 JSON 中的官方内参（渲染图不含镜头畸变）。
- **来源**：`AgibotTech/genie_sim` 的 `source/agent2act/examples/g2_llm_recipe.json`（commit `a2bbec0c0e2d05f7cb5c13c9a75bcbc16ea229be`，2026-10-31）中的 `rgb_camera_calibration`。该文件标注的是 `G2_omnipicker` 例子；本模型是 `crsB/swiftpicker`，腕部相机仍挂在同一个 `arm_{l,r}_end_link` 上。**标定和分辨率属于官方示例/单元级，不是本机真机标定**；若要对齐真机或 SDK，请替换 `assets/camera_calibration.json`（格式保持不变）并重建场景。
- **产品手册 vs. 示例**：G2 产品手册标称头部 RGB-D 1280×800、腕部 RGB-D 1920×1080、FOV 105°H×85°V；Genie Sim 示例的标定内参对应 640×400 / 1280×1056。这里保留官方示例的格式，方便和 Genie Sim/Agent2Act 的输入对齐；需要原生规格时改标定即可。
- **头部姿态**：为了让头部相机看到桌面工作区，`home` 关键帧把头设为 `head_joint1=-0.35 rad`（yaw，看向右侧方块）、`head_joint3=0.47 rad`（pitch，约 27° 下俯，仍在官方 0–27° 范围内）。任务过程中头部保持该视角。
- **左腕视角**：左臂当前保持 home（闲置），所以 `hand_left` 看到的是机器人自己的左臂/胸口；相机随左臂运动，左臂一旦参与任务就会跟着看过去。`hand_right` 与 `head` 能看到右臂的抓取。
- **输出**：三路独立 MP4、三视角合成 MP4/GIF、**四视角（主视角 + head + 双腕）合成 MP4/GIF**、`grasp`/`final` 静帧（静帧为 intrinsics 原分辨率，单路视频采用 Genie Sim 常用输入尺寸）。合成图使用白色描边相机名标签，无黑底；单路视频是原始视角、无叠加。四视角布局：上方为外部主视角 `front`（1280×720）；中间单独一行 `head`（全宽 1280×720，由 640×400 等比放大 2× 后上下各裁约 5% 适配 16:9）；最下方为 `hand_left` / `hand_right` 左右拼接（各 640×528）。整体 **1280×1968（竖版）@30 fps，所有行填满宽度、无黑边**；三视角合成同样填满各行，头部同样居中裁切。单路 `head` 视频仍保持原始 640×400，不裁切。
- 目前**只输出 RGB**，不输出深度/分割；控制器也还不读取相机图像（无视觉伺服）。

## 模型与场景

- **机器人**：智元 G2，`crsB` 双臂（7 DoF × 2）、`swiftpicker` 双指夹爪（每侧 1 个主动关节 + 5 个 mimic 四连杆）、3 DoF 头部、5 DoF 躯干、四轮舵轮底盘（4 个转向 + 4 个驱动关节）。基础惯量、质量、阻尼、摩擦来自官方 URDF；**armature** 来自官方 sysid overlay，因为 URDF 表达不了它（无 armature 时腕关节过轻，显式位置伺服在 2 ms 步长下会发散）。
- **碰撞**：躯干/手臂使用官方 `collision_type=fine` 的凸包 STL；夹爪自带 fine。
- **外观**：官方视觉是 COLLADA（`.dae`），MuJoCo 4.2.0 不支持直接解码；构建脚本用 `trimesh` 把它转成逐材质 OBJ，并回填 `<material><color>`。官方机器人的视觉是**白/黑机身 + 胸口两侧少量黄/橙色装饰条**（与产品图一致）。**碰撞几何体放在 group 3**，MuJoCo 默认隐藏 group 3（默认 `geomgroup = [1,1,1,0,0,0]`）；此前如果把碰撞 hull 也画出来，会看到躯干/底座/头部的大片橙黄区域——那是碰撞网格继承了最后一个 visual 的橙色，不是本体颜色。当前视频与截图均已按“隐藏碰撞、只显示 visual”重新生成。
- **URDF → MJCF**：MuJoCo 的 URDF 解析器默认把根 link 当静态并丢弃 visual；构建脚本给它加 `root` free joint、补 `meshdir` 相对路径、打开 visual、开启 `balanceinertia`（`body_link4` 的惯量不满足三角不等式），并解析 `<mimic>` 为 10 条关节等式约束。
- **任务场景**：地面 + 0.75 m 高桌面 + 5 cm 方块（0.15 kg）+ 3 个外部相机 + 3 路官方 G2 RGB 相机。`home` 关键帧为躯干直立、头部下俯的姿态，底盘轮子落在地面（base z = 0.04 = 轮半径 0.07 − 轮轴高度 0.03）。
- **资产来源与改动**：见 [`vendor/PROVENANCE.md`](../vendor/PROVENANCE.md)；机器人模型许可证 Apache-2.0（`vendor/LICENSE.genie_sim_robot_model`）；相机标定来源见上。

## 控制器说明

任务在 [`tasks/pick_lift.py`](../tasks/pick_lift.py)，IK 在 [`g2task/ik.py`](../g2task/ik.py)，相机与合成在 [`g2task/cameras.py`](../g2task/cameras.py)，参数集中在 [`g2task/config.py`](../g2task/config.py)。

### 时序

| 阶段 | 时长 (s) | 内容 |
|---|---:|---|
| settle | 1.0 | 保持 home |
| move_to_pre | 2.0 | TCP 从 home 平滑移动到方块上方 12 cm |
| hold_pre | 0.35 | 稳定 |
| descend | 0.85 | 下降到抓取高度（方块中心上方 1.5 cm） |
| hold_grasp | 0.35 | 稳定（此处保存 `*_grasp.png`） |
| close_gripper | 0.7 | 夹爪 master 从 0 → −0.55 rad |
| hold_grip | 0.35 | 夹紧 |
| lift | 1.0 | 竖直抬起 15 cm |
| move_to_tray | 1.3 | 平移到托盘上方投放点 |
| hold_tray | 0.25 | 稳定 |
| open_gripper | 0.6 | 张开夹爪 |
| release | 0.4 | 等待方块落入托盘 |
| retract | 0.8 | 从托盘上方抬起 |
| hold_end | 0.4 | 保持并判定成功（末尾保存 `*_final.png`） |
| **合计** | **10.35** | |

TCP 路径用五次平滑插值；姿态固定为“夹爪朝下、两指沿世界 x 方向开合”（`R_GRASP`）。

### 关节伺服

- 32 个位置执行器：躯干 5、头 3、臂 14、夹爪主动关节 2、舵轮转向 4、轮驱动 4。力矩上限取自官方 URDF（躯干 50 Nm、肩 110 Nm、腕 19 Nm、底盘转向 15 Nm、轮 8 Nm）。
- 增益（kp, kv）：躯干 (3000, 150)、头 (100, 10)、臂 (500, 30)、夹爪 (50, 5)、转向/轮 (200, 20)。
- 夹爪 10 条 mimic 等式约束的 `solref` 从默认 0.02 收紧到 **0.005**；否则四连杆从动指会明显滞后主动指，夹取时机会错。
- 手臂加 `qfrc_applied = qfrc_bias`（仅手臂 dof）做重力/科氏前馈；没有它，肩关节静态误差约 0.03 rad（TCP 数厘米）。躯干没有做该前馈（其静态下沉 < 0.01 rad），因此没有绕过躯干 50 Nm 的力矩上限。
- 轮子用位置伺服目标 0 当作刹车；这是静止操作任务，不涉及底盘行驶。

### IK

- 7 DoF 阻尼最小二乘，6D 位姿任务（位置权重 1、姿态权重 0.6），每 5 ms 更新一次，关节增量限幅。
- **种子使用上一次 IK 目标而不是当前测量关节角**。否则 7 DoF 的零空间会随伺服滞后漂移，臂会在“保持 home”时慢慢折叠，TCP 越来越偏。
- home 姿态在构建场景时用随机重启 IK 求解（120 次，避开自碰并尽量小关节范数），结果写入 `home` 关键帧；头部 home 姿态额外设为看向工作区。

### 碰撞过滤（重要）

官方 fine 碰撞网格里有固有过盈：轮子圆柱在底盘盒子里（约 9 cm 过盈）、`arm_link5` 与 `arm_link7` 在所有测试姿态下都重叠、夹爪四连杆内部相邻件也有约 1 cm 过盈。MuJoCo 的 `filterparent` 只过滤父子，不够用。因此：

- **机器人自身碰撞关闭**（机器人碰撞 geom `contype=1, conaffinity=0`）；
- **环境碰撞保留**（地面/桌面 `contype=2, conaffinity=3`；方块 `contype=2, conaffinity=1`）。

这样机器人-方块、机器人-地面/桌面接触仍然正常，任务里也确实用到了夹爪-方块接触（接触力约 24 N）。但这意味着**手臂穿过躯干不会被检测**；做接触丰富的任务（双臂、全身操作）前，应改为显式 `<exclude>` 掉上述固定对，或修官方碰撞网格后再打开选择性自碰。

## 工厂房间变体（当前）

`model/scene_pick_factory.xml` 由 `build/build_factory_scene.py` 从原始
`scene_pick.xml` 生成，新增内容：

- G2 从原点移动到房间 handoff table 北侧：base `(0, -0.95, 0.04)`，
  yaw `-90°`；原来的 standalone 任务桌被隐藏且关闭碰撞。
- handoff table 位于 `(0, -1.7)`，台面高度 `0.76 m`；视觉来自紧凑房间，
  另加一个隐藏 collision box（`handoff_table_top`）。
- 6 个自由方块：主目标 `cube`（5 cm 红）以及 `prop_blue` / `prop_green` /
  `prop_yellow` / `prop_purple`（4.5 cm）/ `prop_orange`（5 cm）。
  全部六个都通过 `--target <name>` 实测抓取并放入托盘成功。
- 托盘使用房间原有的 `uncertain_box` 外观，新增底部、四面墙和中间隔板的
  隐藏碰撞；默认投放到右侧隔间。原 simple 桌面场景也加了一个带碰撞和
  `tray_center` / `tray_drop` sites 的小托盘。
- 任务的目标位置现在从场景实际的 home TCP 和目标方块初始位置推导，
  不再硬编码旧桌面的世界坐标（见 `tasks/pick_lift.py::build_phases`）。
- 外部 `front` / `closeup` / `side` 相机重新对准 handoff table；
  G2 自带 head/hand 相机随机身移动。
- 工厂场景使用 2048² 的 `room_concrete_hd.png` 和
  `room_ceiling_hd.png`，增加 3 盏室内点光和 1 盏带 shadow 的顶光（spot），
  并提高 headlight；房间墙/家具仍然是 visual-only，只有 handoff table 台面
  和托盘参与碰撞。调试 site marker 设为透明，不影响 IK/任务。
- 额外视觉资产来自 RetainedBay 中被紧凑提取删除的 `RichnessPreview`
  （工具箱/锤子/螺丝刀）、`VisualAccents`（螺丝刀/扳手）、`UpgradeStock`
  （库存箱）和 `Labels`（标签）：24 个材质组、49,170 triangles、19 张贴图，
  约 15 MB；对任务无碰撞。`VisualDelivery/Stock` 的约 62 万三角形没有加回。
  提取脚本：`tools/extract_factory_extras.py`。

## 已知限制 / 下一步

- 目前是**抓取并放入托盘**；一次运行放一个目标（用 `--target` 选择），放置后不回 home，也不做多物体连续搬运。
- 底盘未驱动；换向 + 定速需要把轮子执行器改成速度/力矩控制并加底盘导航。G2 是四轮舵轮底盘（4 转向 + 4 驱动），模型里这 8 个关节都在。
- 自碰被关闭（见上），夹爪/手臂/躯干之间的碰撞不能作为安全约束。
- 夹爪夹持存在滑移（见上）；更稳的抓取可以降低抬升加速度、增大夹爪摩擦/接触刚度、或把 TCP 目标再调低 5 mm。
- 只用了右臂；左臂、躯干保持 home，头部固定在看向工作区的 home 姿态。左腕相机因此看到闲置左臂；左臂参与任务时相机自动跟随。
- 三路相机已输出，但**控制器仍不使用相机图像**（无视觉伺服）；方块位姿是已知的。接入头部/手腕相机的位姿估计或视觉伺服是自然的下一步。
- 相机标定来自官方 Genie Sim 示例（`G2_omnipicker` 例子），不是本机真机单元标定；渲染为无畸变 pinhole、主点居中，未模拟镜头畸变。需要严格对齐真机/SDK 时请替换标定。
- MuJoCo 版本要求 4.2.0：URDF 解析器对 `<mimic>` 的支持、`<mujoco>` 扩展块的行为都以该版本为准。

## 参考

- 官方模型仓库：<https://github.com/AgibotTech/genie_sim_robot_model>
- 智元精灵 G2 用户手册：<https://www.agibot.com/DOCS/OS/g2-user-manual> · 中文手册：<https://www.agibot.com.cn/support/manuals/genie/g2/user-manual>
- 官方 Genie Sim（本仓库只借其机器人描述与三路相机标定示例）：<https://github.com/AgibotTech/genie_sim>
- 相机标定示例（`rgb_camera_calibration`）：<https://github.com/AgibotTech/genie_sim/blob/a2bbec0c0e2d05f7cb5c13c9a75bcbc16ea229be/source/agent2act/examples/g2_llm_recipe.json>
- Genie Sim 相机标定字段说明：<https://gitee.com/mirrors/genie-sim/blob/main/source/agent2act/docs/configuration-reference.md>
- ESEnv-2k 项目页：<https://embodiedsmith.github.io/esenv-2k/>
- ESEnv-2k 数据集：<https://huggingface.co/datasets/ES-Lab/ESEnv-2k>
- ESEnv-2k 项目 hub：<https://github.com/EmbodiedSmith/embodiedsmith-project>
- EmbodiedSmith 论文：<https://arxiv.org/abs/2610.07969>
