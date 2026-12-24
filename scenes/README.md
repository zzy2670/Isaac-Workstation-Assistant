# Workstation scenes · 工位场景

场景采用米制、Z 轴向上。基础层保留房间、桌面物体和碰撞几何。运行任务时打开右侧的完整场景，控制器在 USD 会话层中设置机器人基座约束、抓取位置和相机，原始文件保持不变。

Each camera entry is a complete stage with a robot reference and an overview camera. The runtime adds the two close views in a session layer. Stage coordinates use metres with Z up.

| Layout | Initial state | Room geometry | Camera entry |
|---|---|---|---|
| L01 | 推车 · Cart on the T4 route | [L01_cart.usda](L01_cart.usda) | [L01_with_cameras.usda](L01_with_cameras.usda) |
| L02 | 推车和办公椅 · Cart and chair for T1–T4 | [L02_chair.usda](L02_chair.usda) | [scene_with_cameras.usda](scene_with_cameras.usda) |
| L03 | 白板封路 · T5 starts with the aisle blocked | [L03_blocked.usda](L03_blocked.usda) | [L03_with_cameras.usda](L03_with_cameras.usda) |
| L04 | 香蕉已装盘 · Preloaded plate for inspection | [L04_plated.usda](L04_plated.usda) | [L04_with_cameras.usda](L04_with_cameras.usda) |

T3 从 L02 开始，先把香蕉放入蓝盘。L04 可在 Isaac Sim 中单独打开，检查装盘后的初始接触。
T3 uses L02 so the controller must place the banana before transporting the plate. Open L04 separately in Isaac Sim to inspect a preloaded plate.

## 挂载机器人资产 · Robot assets

将 NVIDIA Isaac Sim 5.1 资产包中包含 `Isaac/` 的目录挂载到 `scenes/official_assets/`，保留 Clearpath Ridgeback 与 Franka Panda 的相对依赖路径。
Set `ISAAC_ASSETS_ROOT` to the directory containing `Isaac/` in your local NVIDIA Isaac Sim 5.1 assets. Keep the referenced layers, meshes and materials together. From the repository root on an NTFS volume, use PowerShell to create a directory junction.

```powershell
New-Item -ItemType Junction -Path scenes/official_assets -Target $env:ISAAC_ASSETS_ROOT
Test-Path scenes/official_assets/Isaac/Robots/Clearpath/RidgebackFranka/ridgeback_franka.usd
```

On Linux, use `ln -s "$ISAAC_ASSETS_ROOT" scenes/official_assets`. For volumes without link support, place the camera file beside an existing `official_assets/` directory on a writable volume and pass its full file path to `--scene`.

机器人引用解析后，舞台中应包含 `/World/OfficialRobot/world`。运行时固定该虚拟根连杆，底盘通过平面关节运动。
The referenced articulation must expose `/World/OfficialRobot/world`. The controller anchors this link and drives the planar joints at 60 Hz.

## 相机与坐标 · Camera calibration

| Stream | Projection and intrinsics | Pose in metres |
|---|---|---|
| `overview` 房间全景 | Perspective, USD focalLength 35, clip 0.01–1000, 640 × 540 | Fixed at (9, −12, 10), looking toward (0, 0, 0.25) with world Z up. The exact transform is on `/World/Cameras/Overview`. |
| `front` 台面俯视 | Perspective, USD focalLength 18, 640 × 480 | For table center (x, y), eye (x, y + 0.90, 2.35), target (x, y, 0.78). Pickup uses (2.30, 1.60) and delivery uses (−1.35, 1.36). |
| `wrist` 腕部手眼 | Orthographic, 0.450 × 0.3375 m field, 640 × 480, clip 0.46–1000 | At calibration the eye is 0.50 m above the TCP along world Z and looks down world −Z. The camera then follows `panda_hand`. |

USD cameras look along local −Z with +Y up. The perspective focal lengths use USD tenths of a stage unit. The wrist near plane clips the palm in the rendered image while the physics solver still evaluates finger contacts.

三路图像按同一仿真步对齐。回放器中的 153 张图像对应 51 组三视角关键帧，阶段间隔随动作变化。
The [replay](../viewer/index.html?lang=en) pairs 51 sets of three images by phase. See [scene_runtime.py](../src/workstation_assistant/scene_runtime.py) for calibration and [episode_runner.py](../src/workstation_assistant/episode_runner.py) for capture timing.
