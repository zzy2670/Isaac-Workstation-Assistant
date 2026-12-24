# Isaac-Workstation-Assistant · 语言引导的移动操作工位系统

[English](README.en.md) · [项目主页](https://zzy2670.github.io/Isaac-Workstation-Assistant/) · [三视角回放](https://zzy2670.github.io/Isaac-Workstation-Assistant/viewer/) · [全景视频](media/demo.mp4)

Isaac-Workstation-Assistant 是一套运行于 NVIDIA Isaac Sim 5.1 的语言引导移动操作工位系统。Clearpath Ridgeback 全向底盘搭载 7 自由度 Franka Emika Panda 机械臂，根据语音或文本指令在取物桌和交付桌之间运送物品。

系统以 60 Hz 推进物理仿真。六组闭环试验均通过放置与撤离检查，其中四组带杯运输的杯身峰值倾角为 0.360°–0.373°。

[![房间全景与局部操作同步显示取物、绕行和清障过程](media/hero_isaac_hri_zh.gif)](media/demo.mp4)

## 系统架构与工位全景布局

视觉语言模型（VLM）根据指令和相机画面确定操作对象、容器和目的地。对话模块保留待执行订单，控制器在发车前核对修订号，再将目标映射到标定好的抓取位姿。

底盘规划器从场景碰撞几何构建地图。机械臂控制器按当前底座位姿求解逆运动学。评测器从仿真中读取刚体位姿、夹爪开度和接触状态，独立判定交付结果。

[![图 1 工位全景与控制流程。主图为 T4 L02，白板插图取自 T5](media/fig1_embodied_workstation_architecture_zh.png)](media/fig1_embodied_workstation_architecture_zh.svg)

### 场景文件与相机

[场景目录](scenes/README.md)包含四套布局的 USDA 文本文件、相机参数和机器人资产挂载说明。带相机的场景保留录制时的入口文件名。

| 布局 | 基础场景 | 带相机的入口 | 主要用途 |
|---|---|---|---|
| L01 | `L01_cart.usda` | `L01_with_cameras.usda` | T4 推车绕行 |
| L02 | `L02_chair.usda` | `scene_with_cameras.usda` | 推车与办公椅，T1、T2、T4 及 T3 运行入口 |
| L03 | `L03_blocked.usda` | `L03_with_cameras.usda` | T5 白板阻断与清障 |
| L04 | `L04_plated.usda` | `L04_with_cameras.usda` | 香蕉已在盘内，用于单独检查带盘运输 |

T3 的原始记录以任务名索引。复现完整操作时从香蕉与蓝盘分离的状态开始，装盘后才进入带载运输阶段。

| 相机 | 观测范围 | 用途 |
|---|---|---|
| `overview` | 房间全景 | 比较底盘路径、障碍物位置与两端停靠点 |
| `front` | 台面斜俯视 | 区分同类物体的颜色，观察放置位置 |
| `wrist` | 随末端移动的正交视图 | 观察夹指、杯柄和盘沿的相对位置 |

腕部虚拟相机位于工具中心点（TCP）上方 0.50 m，视场覆盖 0.45 m × 0.3375 m。三路图像按仿真步配对，语言模型读取其中的台面与腕部 RGB 图像。

### 五项任务的全景与操作关键帧

[![图 6 T1 蓝杯消歧送达、T2 改取粉色荧光笔、T3 香蕉装盘与整盘送达、T4 两种布局绕行、T5 白板清障](media/fig6_five_scenarios_panoramic_matrix_zh.png)](media/fig6_five_scenarios_panoramic_matrix_zh.svg)

## 对话消歧与发车前订单版本控制

文本指令直接进入对话模块。语音输入由 [faster-whisper 接口](src/workstation_assistant/asr.py)在本地转写，参数 `zh` 和 `en` 分别指定中文和英文。基准试验使用预录普通话。

每一轮请求包含最新指令、对话历史、上一轮待执行订单和当前两幅图像。[决策格式](configs/decision.schema.json)规定以下九个必填字段，尚未确定的字符串槽位留空。

| JSON 字段 | 类型 | 含义 |
|---|---|---|
| `status` | string | `needs_clarification`、`ready`、`not_found`、`wait` 或 `cancelled` |
| `intent` | string | 直接送达或先装盘再送达 |
| `target_kind` | string | 杯子、荧光笔或香蕉等目标类别 |
| `target_color` | string | 目标物颜色 |
| `container_color` | string | T3 所选盘子的颜色 |
| `destination` | string | 桌边标记交付区 `D` |
| `revision` | integer | 待执行订单的非负修订号 |
| `assistant_message` | string | 追问或确认语句 |
| `should_execute` | boolean | 是否允许下发本轮指令 |

### T1 颜色消歧与记忆复用

蓝杯和白杯同时出现在台面上。首轮决策保留目的地 `D`，并追问杯子颜色。用户补充蓝色后，系统在修订号 0 下填入 `target_color`。

随后询问杯子颜色时，系统从当前对话中读出 `blue`，该次查询的 `should_execute` 为 `false`。

### T2 发车前改单

黄色荧光笔已满足发车条件。用户改选粉色时，订单更新为 `revision: 0 → 1`。[下发函数](src/workstation_assistant/dialogue.py)在同一把锁内比较修订号，检查 `ready`、执行许可和必需槽位，再锁定订单。此时持有修订号 0 的请求会被拒绝。

![T2 改单后夹爪抓取粉色荧光笔](media/revision_guard_pickup_zh.gif)

60 Hz 位置记录显示，粉色笔峰值抬升 **176.17 mm**。以黄色笔初始位置为基准，其最大位移与最终残余位移均为 **0.0003424 mm**，低于 0.001 mm。

[![图 2 订单状态转移、粉色笔轨迹与黄色笔位移](media/fig2_dialogue_revision_and_zero_disturbance_zh.png)](media/fig2_dialogue_revision_and_zero_disturbance_zh.svg)

## 构型空间栅格导航与受阻恢复

[导航器](src/workstation_assistant/navigation.py)按障碍物的高度区间筛选与其重叠的机器人连杆包围盒，将这些包围盒的水平范围和 25 mm 安全余量计入障碍物膨胀距离。

[A* 规划器](src/workstation_assistant/grid.py)在分辨率为 5 cm 的八邻域占据栅格上搜索。连接路径点时，规划器检查整段直线是否与膨胀后的矩形相交。

### T4 空载去程与带载返程

L01 中，底盘绕过推车前往取物桌。L02 增加办公椅后，可通行区域随之缩小。两套布局均分别规划空载去程和带杯返程，返程终点由交付时机械臂的工作位置决定。

![推车和办公椅绕行与白板移开时的在线重规划](media/panorama_navigation_recovery_zh.gif)

### T5 白板清障时序

仿真脚本模拟人员沿 X 轴移开白板。底盘等待期间，控制器反复更新白板的碰撞边界并重新搜索路径。

| 物理步 | 观测与控制动作 |
|---:|---|
| 12 | 白板封堵通道，初次搜索无可行路径 |
| 32 | 助手语音求助，底盘继续等待 |
| 219 | 白板已平移约 3.117 m，栅格重检找到可行路径 |
| 223 | 底盘开始沿新路径移动 |
| 236 | 白板停稳 |

[![图 3 两套 T4 地图的往返路径与 T5 通道恢复过程](media/fig3_grid_astar_navigation_and_recovery_zh.png)](media/fig3_grid_astar_navigation_and_recovery_zh.svg)

## 多阶段操作与三视角运动对齐

### 杯柄抓取与带载控制

[接触记录器](src/workstation_assistant/manipulation_contacts.py)按碰撞体名称区分杯柄和杯身，过滤冲量接近零的接触点。杯柄抓取检查要求左右夹指同时接触杯柄至少连续 18 步，带载行驶期间的双指接触覆盖率至少为 95%，夹持时不得接触杯身。

固定安装处的碰撞过滤单独处理。程序先验证底盘和机械臂基座间的固定关节链，再为这对刚体设置过滤关系，保留夹指与物体之间的接触。

机械臂根据目标位姿求解关节角。五次多项式插值使轨迹两端的速度和加速度均为零。底盘分段运动时，控制器按速度和加速度上限确定每段时长，减小起停时杯身的倾斜。

### T3 香蕉装盘与整盘交付

| 阶段 | 物理步 | 观测 |
|---|---:|---|
| `initial_separated` | 6 | 香蕉与蓝盘分开放置 |
| `banana_place` | 1275 | 夹爪已抓起香蕉，开始向盘内放置 |
| `assembly_verified` | 3313 | 夹爪撤离，香蕉在盘内获得稳定支撑 |
| `plate_grasp` | 3319 | 机械臂转向盘沿 |
| `loaded_room_transport` | 5249 | 底盘准备带盘返程 |
| `workstation_docked` | 6531 | 机器人停靠交付桌 |

放置时，控制器用香蕉相对 TCP 的实测偏移修正目标位置。评测器结合盘坐标系下的香蕉轮廓、底面间距及接触记录判断香蕉是否稳定落在盘内。

香蕉单独抬升 **160.17 mm**，装盘后蓝盘连同香蕉抬升 **201.54 mm**。前者取装盘前的香蕉高度峰值，后者取蓝盘原点相对初始高度的最大增量。

### 相机曝光与物理步

![T4 L02 三视角画面、底盘路径与杯身倾角](media/tricamera_navigation_delivery_zh.gif)

T4 L02 的动画按物理步更新底盘轨迹与杯身倾角。两次曝光之间，画面保留上一组三视角图像。图像和曲线分别标注采样步。

图 4 选取 T1 L02 的四个时刻。第 429 步腕部视野受遮挡，第 1916 步可见夹指间的杯柄。第 2813 步底盘仍在取物桌旁，第 6296 步蓝杯已落在交付区。

[![图 4 三路图像与 60 Hz 杯身高度、底盘速度曲线](media/fig4_tricamera_kinematics_alignment_zh.png)](media/fig4_tricamera_kinematics_alignment_zh.svg)

## 60 Hz 物理基准评测与放置校验

### 六组闭环试验的分阶段耗时

下表以秒为单位，分界点取首次场景观测、带载行驶开始及底盘停靠。取物阶段包含空载去程、等待清障和抓取等操作，停靠后阶段包含放置、撤爪及后续检查。

| 试验 | 初始化 | 取物 | 带载行驶 | 停靠后 | 总实耗 |
|---|---:|---:|---:|---:|---:|
| T1 L02 | 17.766 | 46.375 | 24.562 | 43.032 | 131.735 |
| T2 L02 | 19.094 | 26.562 | 16.594 | 37.109 | 99.359 |
| T3 | 19.688 | 110.391 | 23.250 | 44.828 | 198.157 |
| T4 L01 | 23.563 | 58.406 | 19.985 | 42.781 | 144.735 |
| T4 L02 | 24.719 | 49.390 | 27.781 | 45.672 | 147.562 |
| T5 L03 | 25.969 | 68.000 | 21.406 | 42.781 | 158.156 |

六组试验总实耗的中位数为 **146.1485 s**，其中已计入初始化和当次模型等待时间。各阶段按实时时钟计算，物理步数除以 60 得到的是仿真时间。

### 模型调用与物理指标

| 试验 | 新增 VLM 调用 | 等待 (s) | 最大抬升 (mm) | 带杯峰值倾角 |
|---|---:|---:|---:|---:|
| T1 L02 | 1 | 5.625 | 157.76 | 0.363° |
| T2 L02 | 1 | 19.359 | 176.17 | — |
| T3 | 2 | 24.125 | 201.54 | — |
| T4 L01 | 1 | 5.218 | 144.23 | 0.360° |
| T4 L02 | 1 | 5.640 | 157.76 | 0.363° |
| T5 L03 | 3 | 15.813 | 143.88 | 0.373° |

9 次新增调用共等待 **75.780 s**。复用的历史对话不计入当次调用。T3 的抬升列取蓝盘高度，倾角列仅统计带杯行驶期间的连续 60 Hz 样本。

[![图 5 分阶段实耗时间、带载倾角及放置后的采样点](media/fig5_benchmark_timing_and_cup_stability_zh.png)](media/fig5_benchmark_timing_and_cup_stability_zh.svg)

### 交付区与稳定性判据

[评测器](src/workstation_assistant/evaluation.py)每 6 个物理步采样一次。最后 120 步覆盖 2 s，以 10 Hz 采样并包含首尾两个时刻，共 21 次观测。以下条件须在整个窗口内成立。

| 检查项 | 判据 |
|---|---|
| 交付位置 | 物体包围盒的水平投影完全落在世界坐标 X ∈ [−1.51, −1.19] m、Y ∈ [1.20, 1.52] m 内 |
| 桌面支撑 | 包围盒底部高度为 0.744–0.775 m |
| 夹爪撤离 | 开度至少 75 mm，TCP 高于物体顶部至少 60 mm |
| 姿态与位置 | 相对终态的位置变化不超过 5 mm，转角不超过 0.05 rad |
| 杯子 | 杯轴与竖直方向夹角不超过 10° |
| T3 | 香蕉保持在盘内并受支撑，香蕉和蓝盘分别通过位姿检查 |

## 工程结构与运行指南

### 三视角离线回放

直接打开[本地回放器](viewer/index.html)。六次试验共 51 组三视角关键帧，合计 153 张图像。回放器每秒显示 5 组，原始仿真步间隔随阶段而变化。

- 切换到 T2，比较两轮颜色选择对应的 `revision` 与 `target_color`。
- 在 T3 时间轴选择 `assembly_verified`，查看抓盘前香蕉和夹指的位置。
- 在 T5 对照通道受阻和恢复去程的全景图，查看白板相对取物桌的位置。

### 离线校验与路径检查

在仓库根目录使用 Git 和 Python 3.11 或 3.12。校验脚本运行单元测试、重算归档指标并核对媒体与站点文件。

```sh
python -m pip install numpy scipy Pillow
python scripts/verify_repo.py
python scripts/run_episode.py --scene L02 --task T1 --dry-run
python scripts/run_episode.py --scene L02 --task T2 --dry-run
python scripts/run_episode.py --scene L02 --task T3 --dry-run
python scripts/run_episode.py --scene L01 --task T4 --dry-run
python scripts/run_episode.py --scene L02 --task T4 --dry-run
python scripts/run_episode.py --scene L03 --task T5 --dry-run
```

`--dry-run` 读取归档决策和地图，检查任务与布局是否匹配，并输出目标和规划路径。T3 从取物桌开始，T5 同时检查白板移位前的阻断状态。

启动本地站点后，在浏览器打开 [localhost:8000](http://localhost:8000/)。

```sh
python -m http.server 8000 --directory docs
```

### Isaac Sim 5.1 实时运行

按[场景说明](scenes/README.md)挂载 NVIDIA 官方资产，保留机器人 USD 及其依赖目录。入口文件应位于以下相对路径。

```text
scenes/official_assets/Isaac/Robots/Clearpath/RidgebackFranka/ridgeback_franka.usd
```

下列命令中的 `python` 指 Isaac Sim 5.1 的 Python 环境，需提供 NumPy、SciPy、Pillow 和 OpenCV。运行器复用归档语言决策，在当前场景内重新执行物理仿真。每次指定一个新的输出目录。

```sh
python scripts/run_episode.py --scene L02 --task T3 --output runs/plate
python scripts/run_episode.py --scene L03 --task T5 --output runs/board
```

运行结束后，查看 `result.json` 中的完成状态及 `navigation.json` 中的规划记录。将 `state_every_tick.json` 与 `physics_samples.json` 对照，可分别检查逐步运动和放置采样。

若要使用新指令，按[模型接入示例](configs/README.md)实现 `complete_json`，通过 `Dialogue.turn` 传入文本与两幅当前图像。语音输入另需安装 `faster-whisper` 并指定本地模型目录。

### 底盘速度与加速度扫描

在 PowerShell 中将 `src` 加入搜索路径。以下命令组合两档速度（m/s）和两档加速度（m/s²），以杯身倾角评估溢出风险。

```powershell
$env:PYTHONPATH = "$((Resolve-Path src).Path);$env:PYTHONPATH"
python -m workstation_assistant.speed_sweep --mode cup --layout L02 --speed 0.5 0.8 --acceleration 1.0 2.0 --out runs/sweep
```

### 代码与数据目录

```text
Isaac-Workstation-Assistant/
├── src/workstation_assistant/
│   ├── __init__.py                 软件包入口
│   ├── asr.py                      本地语音转写
│   ├── banana_plate_geometry.py    香蕉轮廓与盘内支撑几何
│   ├── bridge.py                   相机观测与机械臂控制
│   ├── contact_diagnostics.py      碰撞体接触与冲量记录
│   ├── dialogue.py                 对话记忆与订单锁
│   ├── dynamic_obstacles.py        白板移动与通行复检
│   ├── episode_runner.py           任务调度与物理执行
│   ├── evaluation.py               抓取、装盘与放置判定
│   ├── grid.py                     八邻域栅格搜索
│   ├── manipulation_contacts.py    安装面过滤与抓取接触分析
│   ├── metrics.py                  倾角与终态稳定性计算
│   ├── navigation.py               构型空间与底盘控制
│   ├── planner.py                  视觉语言模型决策接口
│   ├── scene_runtime.py            场景加载、物理步进与相机
│   ├── skills.py                   抓放与移动动作序列
│   ├── speed_sweep.py              带载速度与加速度扫描
│   ├── timestamped_camera.py       相机曝光时刻记录
│   ├── types.py                    观测与动作数据类型
│   └── validation.py               决策字段校验
├── scenes/
│   ├── *.usda
│   └── README.md
├── configs/
│   ├── decision.schema.json
│   └── README.md
├── scripts/
│   ├── run_episode.py
│   ├── verify_repo.py
│   ├── verify_hri_trials.py
│   ├── build_publication_figures.py
│   ├── build_scenario_matrix.py
│   └── build_animations.py
├── benchmarks/
│   ├── README.md
│   ├── trials.csv
│   ├── trials.json
│   ├── motion.csv
│   ├── kinematics.csv
│   └── maps.json
├── tests/
├── media/
├── viewer/
└── docs/
```

[试验汇总](benchmarks/trials.csv)按试验编号对应[对话和放置观测](benchmarks/trials.json)。[物体轨迹](benchmarks/motion.csv)中的四元数采用 WXYZ 顺序。[底盘和荧光笔轨迹](benchmarks/kinematics.csv)按试验编号和物理步与物体轨迹关联。[地图](benchmarks/maps.json)保存障碍物边界和路径点。

### 重建图件与动画

构建脚本读取仓库中的视频、回放图像与轨迹。字体使用微软雅黑、Arial 和 DejaVu Sans。动画脚本可通过 `FONT_DIR` 指定字体目录。

```sh
python -m pip install matplotlib numpy "Pillow>=9.1" opencv-python
python scripts/build_publication_figures.py
python scripts/build_scenario_matrix.py
python scripts/build_animations.py
```

## 许可与来源

本项目由 zzy2670 维护。原创代码采用 [MIT 许可证](LICENSE)。早期基线采用 [Show-Harness](https://github.com/showlab/Show-Harness)，演示录制于 [NVIDIA Isaac Sim](https://developer.nvidia.com/isaac/sim)。上游软件、场景资产与录制素材适用各自的许可条款。
