# 夜间迭代计划（2026-12-08 22:30 → 12-09 07:00）

> 依据：小组群里 12-08 的反馈（截图 7 张 + 3 段录屏）与 `V7_261202VirtualPiano-Windows-x64-TapFix` 源码。
> 本文既是计划，也是过程日志；明早的《晨报》见 `docs/晨报-20261209.md`。

## 0. 现状（开局判断）

- 仓库拿到的是 V7 便携版**完整源码**（`src/`、`tests/`、`scripts/`），共 36 个单元测试，基线全绿（8+9+4+15）。
- GitHub 仓库 `shu0308/virtual-piano` 在本机不可读（匿名 API 返回 404，带 ghfast 代理的 fetch 返回 403），
  因此**所有改动都落在本地工作副本**（独立 git 仓库），明早由用户决定怎么合并。
- 现有链路：`CameraCapture → HandTracker(MediaPipe) → VisionSmoother → PianoSession(单应性 → 键位) → TapDetector → PianoSound`。

## 1. 群里提的三件事 → 本夜三个目标

| 群里的原话 | 本质问题 | 交付 |
|---|---|---|
| 「斜摄像头影响第一指关节幅度识别，所以要动作特别夸张」 | 下压深度只用**指尖图像 y** 相对基线；它测的其实是"纸面投影位移"，随俯角变化 6.6 倍 | 3D 世界坐标掌面法向口径 + 旧口径回退，含角度扫描与对照实验 |
| 「只让两个角入镜就够了 / 四角是方方正正的平面」 | 两角在几何上**足够**（8 点 16 方程 > 8 自由度），代价是噪声放大 | 角标子集实验（误差表）+ `partial.py` 兜底标定 + App 接线 |
| 「选曲/模式放侧边栏；回首页摄像头就关」「上下两组键盘干脆合并」 | 摄像头线程随页面启停；虚拟键盘与俯视重投影键盘重复占屏 | 摄像头常驻 + 播放页侧边栏 + 合并视图（纸键盘当主键盘） |

## 2. 夜间任务分解（与 task 工具 T1–T6 对应）

- T1 现状评估 → 晨报 §2
- T2 离线验证台：`tools/night/`（合成相机、无头渲染、角度扫描）
- T3 敲击判定对角度不敏感 → `src/core/vision/depth.py` 等
- T4 部分角标标定 → `src/core/vision/partial.py` + 实验脚本
- T5 前端：摄像头常驻 + 侧边栏 + 合并视图
- T6 回归 + 文档 + 晨报

## 3. 过程日志（含证据路径）

- 22:32 本机时间确认；`V7...rar` 解出完整源码；工作副本 `vp-night/` 建立并 git 基线提交 `f09327c`。
- 22:45 基线测试（便携运行时 Python 3.13.15 + 自带 cv2 5.0/numpy 2.5.5/mediapipe 1.1.0）：36 项全绿。
- 23:10 针孔相机+三段指骨模型 `tools/night/tilt_model.py`：量化"旧口径随俯角变化 6.6 倍、且有符号翻转"。
- 23:55 3D 深度口径落地（`vision/depth.py`、`schema.world`、`hands` 透出世界坐标、`session` 写 `press_mm`、`tap_detector` 双口径）；
  对照实验 15°/25° 下旧口径悬停 2 秒误触发 5/3 次、新口径 0 次；新增 6 项测试。
- 00:40 合并视图 + 侧边栏 + 摄像头常驻落地；无头渲染出 7 张页面图；新增 7 项测试。
- 01:10 用群里录屏的**真实相机画面**跑真 MediaPipe：`hand_world_landmarks` 157/157 帧有值、掌长 60.8–102.2mm、59.4fps。
- 02:10 子代理并行完成"角标子集"实验（`partial_calib_study.py`），独立复跑一致：45° 键中心误差 同侧 4.81 / 对角 2.10 / 三角 1.06 / 四角 0.35 mm。
- 02:50 `partial.py` 接入 App（缺角标兜底）+ 修正"重投影残差"单位（其实是毫米不是像素）+ 新增 5 项接线测试。
- 03:20 测试合计 59 项全绿；晨报成稿。
- 23:12 **发现并修正一个把整组数字带偏的建模错误**：合成相机原本对准纸的左上角（透视被极端放大），
  且"悬停→按压"是靠整手平移实现的（指尖横扫 80mm，等于在模拟划音）。改成"对准纸心 + 指尖始终落在同一键上"后
  重测，得到自洽结论：同一次 43mm 下落，旧口径 90° 读 1.6mm（漏检）、15° 读 351.7mm；3D 口径恒为 47.9mm。
- 23:20 试过三条"改进"，**主动回退两条**：①落键改用最深帧、②提前结算改成"压到底才结算"——
  它们在合成数据上收益不确定，且有回归"识别落定已经可以"的风险，按"别改没报错的部分"原则撤回；
  ③"按 tan(仰角) 几何校正图像口径"实测在俯视机位放大抖动（悬停误触 0→6 次），默认关闭、留作可选项。
- 23:45 新增 F2 现场 A/B 切口径；合并视图去掉调试外框；测试增至 60 项。

## 4. 边界与限制（写给明早的自己）

- 本机**没有真实摄像头输入**，三份录屏都是 App 录屏/手绘示意，仅其中的摄像头预览区含真实相机画面（已用于验证世界坐标可用性）。
- 精度类结论分两类：(a) 单元测试 + 合成相机模型（可复算，但不是真机）；(b) 无头渲染与代码走查。真机验证清单见晨报 §6。
- 不动 `_v7_extract/`（原始解压件），所有改动只在 `vp-night/`。

## 5. 改动清单（基线 `f09327c` 之后）

| 文件 | 类型 | 行为变化 |
| --- | --- | --- |
| `src/core/vision/depth.py` | 新增 | 手部 3D 世界坐标 → 五指下压深度（掌面法向投影 + 符号自适应 + 掌长门控 + 轻量平滑） |
| `src/core/vision/schema.py` | 改 | `Hand` 增加 `world`（21×3 米制手心坐标） |
| `src/core/vision/hands.py` | 改 | 透出 `hand_world_landmarks`；无则留 `None` |
| `src/core/vision/partial.py` | 新增 | 任意角标子集标定 + 质量判级（留一 + 误差传播） |
| `src/core/session.py` | 改 | 逐指尖写 `Landmark.press_mm`；`last_depths/last_depth_channel` 供界面显示 |
| `src/core/tap_detector.py` | 改 | 深度抽象成 world/image 双口径；口径切换强制重置基线；其余判定逻辑不变 |
| `src/core/detector_types.py` | 改 | `Landmark.press_mm` |
| `src/app/camera_play.py` | 改 | 缺角标兜底标定；状态带用的 depth/channel；`keybed_crop()` 供合并视图 |
| `src/app/game_window.py` | 改 | 合并视图、常驻侧边栏、摄像头常驻、状态带；`poll_camera`/`switch_mode` 提到 GameView |
| `src/app/render.py` | 改 | `key_rect()`、`tint_region()` |
| `src/app/teaching.py` | 改 | `hint` 开关（合并视图下不画那行指引） |
| `config/dev.json` | 改 | `vision.world_depth_smoothing/world_depth_gap_s`、`detector.depth_source` |
| `scripts/vision_demo.py` | 改 | 残差单位文案改 mm |
| `src/core/vision/aruco.py` | 改 | 残差单位说明纠正 + `reproj_err_mm` 属性 |
| `tests/test_tap_detector_world.py` | 新增 | 6 项：角度扫描、悬停误触、口径回退、口径切换 |
| `tests/test_merged_view.py` | 新增 | 7 项：合并视图几何、侧边栏、摄像头常驻 |
| `tests/test_partial.py` | 新增 | 5 项：角标子集实验数字 |
| `tests/test_calibration_fallback.py` | 新增 | 5 项：App 兜底标定接线 |
| `tools/night/*` | 新增 | 合成相机/无头渲染/角度模型/对照实验/真实帧检查/角标子集实验 |
| `docs/晨报-20261209.md` | 新增 | 晨报 |
