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
- 23:52 加真机采集/指标工具（`collect_taps.py` + `tap_metrics.py`），并把配对口径用测试锁死。
- 23:56 纯几何复核（`geometry_check.py`）：只用一个点验证"投影位移 ∝ cot(俯角)"，小高度处与理论差 ≤5%，
  说明这条结论与手模型无关。
- 00:00 把"同侧两角"做成**半键盘模式**：只信任靠近角标的那一半触床，带外直接不响应
  （依据是实测误差沿"离角标行"方向 1.26mm → 4.84mm 的梯度）。
- 00:05 稳定性收尾：50 秒浸泡（3000 帧，含丢手/手别翻转/世界坐标时有时无）、退化角标输入 6 项、
  headless 真 Tk 事件循环 1200 帧（内存峰值 8.2MB 不增长）。
- 00:10 发布候选：21 个补丁在**原始 V7 源码**上全部干净应用，84 项测试全绿。
- 00:20 半键盘模式加可视化（不可信的一半变暗）+ 状态带补标定残差/机位仰角；
  侧边栏点击逻辑提到 GameView 并加测试；采集器支持 --save-video（录一次、离线反复调参）。
- 00:25 收尾：86 项测试全绿；编号补丁 + ll-in-one.patch 在原始源码上全部干净应用；
  新增 docs/配置说明.md、根目录 README、给队友的一页交接。
- 05:30 **第 5 轮：收掉第 4 轮留下的两个隐患**（滞回下界过松 / 读数过期不可见）。

  | 隐患 | 改动 | 依据 |
  | --- | --- | --- |
  | 已接受后的滞回下界 38.25mm，距“0.4× 崩坏手”（90mm→36mm）只有 2mm 余量 | 缩短因子 0.85→**0.90**（下界 40.5mm）；新增帧间掌长跳变门 `max_palm_jump=0.30`，超限帧按 `bad_shape` 拒掉并清掉该手滞回状态 | 合成手：90→50mm（跳 44%）必拒；5~10% 抖动不误杀；门槛是构造参数 + 配置键 |
  | 手离开画面时 `depths()` 不被调用，滑窗冻结在旧数据上，状态带长期显示几秒前的 `3D xx%` | 新增 `PalmDepthEstimator.advance(ts)`（每帧调，含无手帧）+ `world_use_rate` 时效判断 `stale_after_s=1.5`；过期时返回 None，界面画 `3D —`（灰） | 时间全用调用方传入的 `ts`；边界取严格大于（恰好 1.5s 仍算新鲜） |

  证据：`tests/test_depth_gate_stale.py`（16 项，含渲染层像素对照）；全量 **143 项全绿**。
  回放（同一段录屏 20s）：`world_rate 100.0%（887/887）`、`depth_rate 97.1%（861/887）`——
  **比上一轮的 100% 少 26 只**，逐帧查过全部来自两段"掌长一帧内 90→125~136mm"的抖动
  （帧 530–537 与 591–618，用 `_output/diag_window.py` 打帧号上下文定位），正是这道门要挡的
  东西，不是正常手势被误杀。要保持 100% 得把门槛放到 50% 以上，那就挡不住 90→50 的崩坏，
  故保留 0.30，并留 `vision.world_depth_max_jump` 供现场调（0.40 → 99.4%）。
- 05:45 **第 6 轮：跳变门阈值按实测分位数重定（0.30 → 0.45），并把“分布”本身变成可观测指标。**
  第 5 轮那句“不是正常手势被误杀”被本轮的分位数推翻了——它只是**没量过分布**的判断。

  | 问题 | 改动 | 依据 |
  | --- | --- | --- |
  | `max_palm_jump=0.30` 切在实测 p95 与 p99 **之间**，把 26/887 = 2.9% 的手判成不可信（`depth_rate` 100% → 97.1%）；A/B 显示这 26 只里只有 2 只是真崩坏，其余 24 只在 0.45 下全部放行 | 默认值改 **0.45**；`depth.py` 注释写清依据与“一跳 >45% 基本可认定 3D 崩了/换了只手”。`config/dev.json` 的 `vision.world_depth_max_jump` 同步 0.45 | 回放实测 `palm_jump`：p50 2.5 / p90 23.3 / p95 26.9 / p99 **35.2** / max 51.6%（n=882）；0.45 = p99 × 1.28，留约 28% 余量 |
  | 门槛只能靠“感觉”调，因为**没人看得到分布** | `tools/night/live_check.py` 新增 `palm_jump{p50,p90,p95,p99,max,n}`：同一 side 相邻帧掌长变化率，只在两次都有 world 且间隔 ≤ `world_depth_gap_s` 时计；摘要表新增“掌长跳变 p95/p99”行（带当前门限） | 只聚合数字、不落帧，隐私约束照旧（`tests/test_live_check_stats.py` 静态守着） |

  证据：`_output/live_check.json`（门 0.45）、`_output/ab030/live_check.json`（A/B 对照 0.30——
  同一份代码、只把阈值改回 0.30，用 `--config _output/cfg_jump030.json` 跑同一段录屏）。
  同一段录屏 20s：

  | 指标 | 改前（门 0.30） | 改后（门 0.45） |
  | --- | --- | --- |
  | `world_rate` | 100.0%（887/887） | 100.0%（887/887） |
  | `depth_rate` | 97.1%（861/887） | **99.8%（885/887）** |
  | `palm_jump` p50/p90/p95/p99 | 2.5 / 23.3 / 26.9 / 35.2（n=882） | 2.5 / 23.3 / 26.9 / 35.2（n=882） |

  两次 `palm_jump` **完全一致**——这正是这条指标的意义：它是门的**输入**，不是门的产物，
  所以可以拿它去定门槛，而不会陷入“用结果验证参数”的循环。
  `_output/diag_jump6.py` 逐帧复核改后被拒的 2 只：帧 532 / 533、Left、89.7→136.0mm（跳 51.6%）、
  91.8→133.9mm（跳 45.9%），原因都是 `bad_shape`——就是第 5 轮定位的那段 90→136mm 突变。
  顺带更正第 5 轮的说法：那 26 只里绝大多数是**正常手**，只有这段突变才是真崩坏。
  测试 143 → **150 项全绿**（`test_depth_gate_stale.py` +4：25% 放行 / 60% 必拒 / 44.4% 现在必须放行 /
  配置键与默认值不漂移；`test_live_check_stats.py` +3：`palm_jump` 配对口径、nan 不成跳变、百分比单位与空数据为 null）。

  边界（下一步的入口）：p99 是**单段录屏**的统计量，不能当常数。这段录屏的 p99=35.2%，而改后仍被拒的
  那一帧跳 45.9%——只比 45% 高 0.9 个百分点，说明 0.45 在这段数据上余量其实不宽。换摄像头/光线/机位后
  p99 会整体漂移，若多段录屏的 p99 差异大，正确做法是**启动时用前几秒的 `palm_jump` 在线估 p99 再乘系数**，
  而不是继续手调常数（本轮不做，先把证据留全）。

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

## 6. 第 9 轮（夜间自主迭代）：打包/发布物 + 版本与构建信息 + 启动自检

> 前 8 轮把"能不能用、准不准"做完了，但**交付形态**一直是个缺口：仓库里没有 `runtime/`
> 与 `models/`（内嵌 Python 与 7.8MB 手部模型都在原始便携版里，`models/` 被 .gitignore 排除），
> 所以 `Start-Piano.bat` 在工作副本里双击**必然失败**；用户报障时也没有"这是哪个版本"可问。

### 6.1 版本号为什么定 1.1.0

原始包是 V7（内部标签），而 8 轮改动已经明显超出它的能力（3D 世界坐标深度口径、部分角标标定、
半键盘模式、合并视图、教练提示、槽位化状态记忆……），**但也不是重写**——入口、判定主干、
界面骨架都还是 V7 那一套。语义化版本里"新增能力、不改既有接口"对应次版本号，故 `1.1.0`：
比 V7 的原始行为高一层，又明确不是 2.x（没有换架构、没有换依赖）。

### 6.2 做了什么

| 文件 | 类型 | 行为变化 |
| --- | --- | --- |
| `src/core/build_info.py` | 新增 | 版本常量 `1.1.0`；`read_build_info()` 先读发布目录 `build_info.json`，读不到回落 dev 信息（git 短哈希/脏标记，**所有异常都吞掉**）；`describe()` 输出一行摘要 |
| `src/app/selfcheck.py` | 新增 | `Check(name/ok/detail)` + `collect_checks(root, *, probe_camera=False)` 纯函数自检表（Python 版本、numpy/cv2/mediapipe 版本、模型大小、配置可解析、曲谱用项目自己的 `midi.load` 试载、中文字体走 `render.chinese_font`、可选摄像头探测）；`check_camera()` 的 opener/clock 可注入 |
| `src/app/main.py` | 改 | 新增 `--version` / `--selfcheck` / `--camera`，与启动模式放进同一个互斥组；两条命令**不开窗口、不初始化摄像头**，退出码 0 全通过 / 1 有失败；GUI 相关 import 移到启动分支里 |
| `Start-Piano.bat` | 改 | 参数透传：`"%~dp0runtime\python.exe" -E -s -B -m src.app.main %*`（原来 `%*` 丢失，用户加不了任何参数）；保留 `pushd`/`if errorlevel 1 pause`/`popd` |
| `SelfCheck.bat` | 新增 | 直接调 python 跑 `--selfcheck` 再 `pause`（不走 `Start-Piano.bat`，避免它那个条件 pause 卡住非交互调用） |
| `tools/night/make_release.py` | 新增 | 组装可发布目录：`--base`（默认自动探测原始便携版）/`--out`/`--zip`/`--no-runtime`/`--force`；写 `build_info.json`（实算文件数与字节数）；三道校验（关键文件、无字节码残留、数字对得上），任一不过就删掉半成品并非零退出 |
| `tests/test_build_info.py` | 新增 | 14 项：三种 `build_info.json` 形态（有/无/坏）、git 探测注入、`describe()` 不出现 `None`、`probe_git` 在非 git 目录不抛 |
| `tests/test_release.py` | 新增 | 29 项：组装/统计/排除项/覆盖策略/半成品清理、`.bat` 的 `%*`+ASCII+CRLF、自检表在"干净根/空根"下的通过失败分布、假相机三条失败路径、退出码、`--version` 输出 |
| `README.md` / `README.txt` / `tools/night/README.md` | 改 | 写清两条诊断命令、`Start-Piano.bat` 的参数透传、以及"工作副本要自己组发布目录" |

### 6.3 依据

- **自检项从哪儿来**：全部对应真机上确实会出现的失败——便携版最怕"双击没反应"，成因就那几处
  （Python 版本、依赖缺失、模型没拷全、配置被改坏、系统缺中文字体）。所以每一项都写成
  "失败时告诉用户下一步干什么"，而不是打印 traceback。
- **曲谱检查复用 `src/core/audio/midi.py` 的 `load()`**：那份载入代码里有 velocity 0 的 note_on、
  变速点、伴奏轨取舍等坑，自检要验的是"项目这套代码在这台机器上能不能跑"，不是自己写个解析器。
- **字体检查复用 `src/app/render.py:chinese_font()`**：界面渲染就靠它，缺字体是真会崩。
- **摄像头沿用 `CameraCapture`**（与 App 同一套"多分辨率多后端依次试"的打开逻辑），但只
  `read()` 一帧就 `close()`，5s 上限，不落盘、不推理。
- **`.bat` 只写 ASCII + CRLF**：cmd 里 UTF-8 中文会乱码，LF 行尾会让 `if errorlevel` 失灵；
  中文提示一律由 Python 打印。

### 6.4 结果（都是本轮实跑，数字为实算）

> 数字口径：①②的数字是**各次组装那一刻的快照**（含当时 `docs/` 里的文档正文，所以本节的
> 文档字数一变，`docs` 那一栏就会差几十字节）。复跑命令在下面每一小节里，数字应能对上——
> 对不上就是有了新改动，按新输出更新本节。

**① `--no-runtime` 组装（`_output/release/VirtualPiano-1.1.0-win64`）**

载荷 **93 个文件 / 1,423,212 字节**；目录合计 **94 个文件 / 1,423,458 字节**（含 `build_info.json` 246 字节）。
顶层条目：assets 6/136,611、config 1/3,363、docs 6/573,346、fixtures 2/725、README.md 1/2,870、
README.txt 1/543、scripts 9/59,792、SelfCheck.bat 1/282、src 43/409,499、Start-Piano.bat 1/244、tests 22/235,937。
独立复核（PowerShell 直接数文件）：`files=94 bytes=1423458`，与工具自报一致。
`build_info.json`：

```json
{"app": "纸上虚拟钢琴", "version": "1.1.0", "channel": "release", "platform": "win64",
 "commit": "f43f666", "dirty": true, "built_at": "2026-12-09T02:13:51Z",
 "file_count": 93, "bytes": 1423212, "with_runtime": false}
```

**② 完整组装（`--base` 指向 391MB 原始便携版 → `_output/release_full/VirtualPiano-1.1.0-win64`）**

用时 **365.9s**。载荷 **7,279 个文件 / 409,594,649 字节**，目录合计 **7,280 / 409,594,898**。
其中 `runtime` **7,185 个文件 / 400,352,332 字节**、`models` 1 / 7,819,105 —— 与原始便携版的
`runtime/`（同样 7,185 / 400,352,332）**逐字节数目相等**，`runtime/python.exe` 与
`models/hand_landmarker.task` 都在输出目录里。

**③ 发布目录里真跑自检（用发布物自己的 `runtime\python.exe`，`-E` 屏蔽外部 PYTHONPATH）**

```
> cd _output\release_full\VirtualPiano-1.1.0-win64
> .\runtime\python.exe -E -s -B -m src.app.main --version
纸上虚拟钢琴 1.1.0 (release, commit f43f666, dirty, built 2026-12-09T02:19:32Z)
仓库根：...\_output\release_full\VirtualPiano-1.1.0-win64
配置：...\config\dev.json（存在）
模型：...\models\hand_landmarker.task（存在，7.5 MB）   exit=0

> cmd /c "Start-Piano.bat --selfcheck"      # 真跑批处理，验证 %* 透传
纸上虚拟钢琴 1.1.0 (release, commit f43f666, dirty, built 2026-12-09T02:19:32Z)
[OK]   Python 版本 —— 3.13.15（需要 ≥3.10）
[OK]   numpy —— 2.5.5
[OK]   cv2 —— 5.0.0
[OK]   mediapipe —— 1.1.0
[OK]   手部模型 —— models\hand_landmarker.task 7,819,105 字节
[OK]   配置文件 —— config/dev.json 12 个顶层键
[OK]   曲谱 —— 4 份 .mid 全部载入，共 364 个音符
[OK]   中文字体 —— msyh.ttc
自检通过：8 项全部 OK。      exit=0（耗时 6.35s）
```

**④ "没有 models/" 形态下的失败分支（退出码 1）**

任务书假设开发副本里没有 `models/`；**实测并非如此**——`vp-night/models/hand_landmarker.task`
存在（7,819,105 字节，前几轮跑真 MediaPipe 时留下的副本，gitignore 挡住不入库）。所以
`vp-night` 里 8 项全通过、退出 0（耗时 2.8s）。失败分支改用 `--no-runtime` 组装出来的目录实测
（它就是"有代码、没有 models/"的形态）：

```
> cd _output\release\VirtualPiano-1.1.0-win64
> <便携版 python> -X utf8 -m src.app.main --selfcheck
[OK]   Python 版本 / numpy / cv2 / mediapipe ...（同上一屏）
[失败] 手部模型 —— models\hand_landmarker.task 缺失。目录里没有 models/hand_landmarker.task：
       工作副本不含它（.gitignore 排除 models/），发布目录也不能用 make_release --no-runtime 组装；
       或先跑 scripts/fetch_models.py
[OK]   配置文件 / 曲谱 / 中文字体
自检未通过：1 项失败 / 共 8 项，逐项见上。
摄像头这一项默认跳过；要真探一次加 --camera（会读到一帧就释放，不落盘）。   exit=1
```

> **修订（主 Agent 验收时）**：上面这段是当时的原文。验收时发现那句提示语把
> "全新克隆的仓库没有 models/" 说成了"工作副本不含它"——与本轮自己的实测结论（④ 开头那句）
> 自相矛盾，已改为"全新克隆的仓库不含它（.gitignore 排除 models/），用 `make_release --no-runtime`
> 组装的目录也没有；先跑 `scripts/fetch_models.py`，或直接用 `make_release` 从原始便携版拷贝模型"。
> 原文保留在此，便于对照。

**⑤ 一个被实测推翻的取舍：`runtime/` 里的 `.pyc` 不能删**

最初按"排除 `__pycache__`/`*.pyc`"一刀切，连内嵌运行时的 526 个 `.pyc`（14,232,713 字节）也删了。
同一条 import 微基准（`import json, logging, numpy, cv2, mediapipe`，本机前后相邻两分钟、同一份代码）：

| 运行时 | 耗时 |
| --- | --- |
| 原始（带 `.pyc`） | **2.04s** |
| 删掉 `.pyc` 后 | **3.79s** |

批处理用的是 `-B`（永不写回字节码缓存），所以这笔钱每次启动都要重付。同一发布目录里
`--selfcheck` 的墙钟时间也从 15.6s（删过 `.pyc` 的那次）降到 6.35s（原样带 `.pyc`）——
15.6s→6.35s 里还混着首次冷读磁盘，只能算量级；上面 2.04/3.79 是受控对照。
现行规则：**只删本仓库源码的字节码，运行时目录原样拷**；校验函数也据此放过 `runtime/`。

**⑥ 全量测试**：22 个文件 / **227 项全绿**（基线 184 + 新增 43：`test_build_info.py` 14 项、
`test_release.py` 29 项），逐文件 `Ran N ... OK` 汇总，无一失败。

### 6.5 边界（下一步的入口）

- **摄像头探测只做了注入式验证**：`--camera` 的默认实现（真开一次 `CameraCapture`）**没有在本机真跑**
  ——用户就在机器旁边，夜间任务不许点亮摄像头。三条失败路径（读不到帧/打不开/超 5s）与成功路径都用
  假相机 + 假时钟钉住了，但"真机能打开并读到一帧"**待真机复验**。
- **真实 GUI 没有起过**：`--version`/`--selfcheck` 都是无窗口命令；发布目录里双击 `Start-Piano.bat`
  （不带参数）会开窗口+摄像头，本轮没做，属于"待真机复验"。
- **`--zip` 只在代码量级跑过**：`--no-runtime --zip`（→ `_output/release_zip/`）实跑通过，
  zip 里 94 个条目、535,504 字节，解压后顶层目录是 `VirtualPiano-1.1.0-win64/`；
  390MB 那份完整 zip 没打（要再压几分钟，且本机没有第二台机器可验证"解压即用"）。
- **`--base` 自动探测只验证了默认那一条路径**：`BASE_CANDIDATES` 里第一个是相对工作副本的
  `../_v7_extract/...`，本机恰好命中；换机器要显式传 `--base`（探测不到时给的就是这条中文提示）。
- **`build_info.json` 里 `dirty: true` 是如实记录**：本轮改动按要求没有提交，工作区确实是脏的；
  主 Agent 提交后重跑一次组装即可得到 `dirty: false`。
- **`_output/release_full/`（约 391MB）暂时留在盘上**：它是"能双击的发布物"证据，`_output/` 已 gitignore，
  随时可删（删掉后重跑 `python -m tools.night.make_release --out _output\release_full` 约 7 分钟）。

### 6.6 下一步（按优先级）

1. 真机跑一次 `SelfCheck.bat`（含 `--camera`），确认摄像头那一行的真实输出与 5s 上限是否合适；
2. 双击 `Start-Piano.bat` 验一次 GUI 冷启动（这轮只验了无窗口命令）；
3. 打一次 zip 并在**另一台机器**上解压运行（验证"没有 Python 环境也能跑"这条承诺）；
4. 把 `build_info.json` 的 `commit/dirty` 接到界面的"关于"里，让用户截图时自带版本信息。

## 7. 第 10 轮（收尾）：一键复跑、补丁重生成与双路径验证、文档口径统一

> 这一轮的目标不是加功能，而是让前面九轮的东西**能被别人独立验证一遍**。判断标准很简单：
> 一个没参与的人，拿到 `docs/patches/` 和一个空仓库，能不能在十分钟内把改动装上、并且自己
> 跑出同样的结论。这一轮之前答案是不能——一键复跑脚本还停在"13 个测试文件 / 7 页 / 6 组实验"，
> 补丁清单漏了根目录文件，合并说明里的测试数有 77/59 两个互相矛盾的口径。

### 7.1 十轮清单（一句话 + 当时的测试数）

| 轮 | 做了什么 | 关键数字 | 测试数 |
| --- | --- | --- | --- |
| 1 | 摄像头打不开时按 首选分辨率 → fallback → DSHOW 依次重试，每种真读到一帧才算成功，失败给可操作中文提示 | 3 条打开路径 | 92 |
| 2 | `live_check.py` 真机体检（帧率/检出率/世界坐标可用率/掌长分布/各段耗时），不落盘 | 真机 1280×720@30fps、打开 992ms、检测 10.6ms/帧 | 103 |
| 3 | 掌长门控上界按实测放宽 130→160mm，拒绝原因计数接到状态带 | 掌长 p95=116.4mm；回放 depth_rate 99.66%→100% | 111 |
| 4 | 门控改滑窗统计、`world_use_rate` 分母改正、掌长滞回、单指异常不连坐 | 窗口 240 次调用 | 127 |
| 5 | 滞回因子 0.85→0.90、帧间掌长跳变门、`world_use_rate` 1.5s 时效（过期显示 `3D —`） | 时效 1.5s | 143 |
| 6 | 跳变门按实测分位数重定 0.30→0.45；`palm_jump` 分位数成为 live_check 正式指标 | p99=34.8%；depth_rate 97.1%→99.8% | 150 |
| 7 | **手别冲突修复**：MediaPipe 手别极不稳定，改用帧内槽位 `Hand.slot` 解耦所有"按手记忆"的状态 | 单手 20s 内手别翻 22 次 | 166 |
| 8 | 掉手引导 `coach_hint`：未标定/从未见手/2s 无手/3D 使用率<60% 四规则，压到状态带首行 + 练习页键盘上方 | 4 条规则 | 184 |
| 9 | 版本与构建信息 `build_info`、`--version`/`--selfcheck` 两条无窗口命令、`SelfCheck.bat`、`make_release.py` 发布组装 | 发布目录 7,280 文件 / 409,594,898 字节 | 227 |
| 10 | 本轮：`run_all` 重写、补丁重生成、双路径验证、文档口径统一 | 8/8 步骤 88.4s；补丁数=提交数−1 | 227 |

### 7.2 `run_all.py` 重写

原脚本是第 2 夜早期写的，之后六轮新增的工具一个都没进去：`live_check`、`collect_taps`、`tap_metrics`、
`make_release` 全都不在流程里；摘要还写着"渲染 7 页"，而实际已经是 10 页。更实际的问题是
**它会静默跳过发布物那一行**——`make_release` 会在 `--out` 下面再套一层
`VirtualPiano-<版本>-<平台>/`，而摘要直接读 `RELEASE_CHECK / "build_info.json"`，读不到就静默不打印
（`if release.is_file()` 分支进去就没了），看起来像"一切都好"。

改法：

- 步骤表变成 8 项（测试单独统计 + 6 组实验 + 真实画面体检 + 渲染 + 发布物组装），
  其中"真实画面体检"在找不到录屏时**跳过而不是失败**（没录屏不代表代码坏了）；
- 发布物改用 `_release_build_info()` 递归找 `*/build_info.json` 并按 mtime 取最新，
  找不到就明说"没找到"，不再静默；
- 摘要里每个数字都是现读 `_output/` 下的 JSON 现算，不缓存中间值——"数字能指回文件"这条规矩
  在这一层也成立。

实测（本机，冷跑两次）：

| 项目 | 结果 |
| --- | --- |
| 步骤 | **8/8 通过** |
| 测试 | **22 个文件 / 227 项全绿** |
| 总耗时 | 88.4s / 90.0s |
| 摘要里的关键数字 | 旧口径 90°=1.6mm、15°=351.7mm；3D 口径 15°/90° 都=47.9mm；端到端 3D 敲响 7/7、旧口径 6/7、悬停误触发 0 次；角标子集 45° 四角 0.36mm；录屏回放 world_rate 100%、depth_rate 99.74%、掌长 p50=90.9mm、跳变 p99=22.2%、检测 14.8ms/帧；渲染 10 张全部 984×900、重投影 0.1083px；发布物 93 个文件（体量随文档增长，实测值看 _output/release_check/<版本>/build_info.json） |

### 7.3 补丁重生成（踩到三个坑）

| 坑 | 现象 | 处理 |
| --- | --- | --- |
| 路径过滤漏根目录 | `-- src tests tools docs config scripts` 会漏掉只改了 `README.md` 和 `.gitignore` 的两个提交 | 路径里补上 `README.md README.txt Start-Piano.bat SelfCheck.bat .gitignore` → **44 个**补丁 |
| 模型被带进补丁 | 早期有一版把 7.8MB 的 `models/hand_landmarker.task` 提交过，不排除会让补丁从 636KB 涨到 16.5MB | 不把 `models/` 放进路径；校验 `a/models/` 匹配数为 0 |
| PowerShell 写补丁 | `Out-File -NoNewline` 把整个补丁压成**一行**（0 个换行），`Out-File -Encoding utf8` 又加 BOM | 用 `[IO.File]::WriteAllText(path, ($lines -join "`n") + "`n", UTF8Encoding($false))`，即 LF + 无 BOM |

现状：`docs/patches/` 下是连续编号补丁 + `all-in-one.patch`（均无 BOM、LF 行尾）。
体量不写死：补丁要在提交之后生成，而文档本身也在提交里，写死必然立刻过期；个数是稳定的（= 基线以来的提交数），体量按 §7.3 的命令重新生成时看实测。

### 7.4 双路径验证（这是本轮唯一"必须真跑"的事）

不看输出好不好看，只看两件事：**能不能干净装上**、**装上之后内容是不是一模一样**。

| 路径 | 方法 | 结果 |
| --- | --- | --- |
| 方式 A（全部编号补丁） | 从 `f09327c` 克隆干净仓库 → 逐个 `git am --3way` | **全部干净应用**，无冲突、无 `git am --abort` |
| 内容等价 | 比对两侧 `git ls-tree -r` 的 blob 哈希清单 | **109 项全部一致**（逐 blob 哈希相等，不是"看着对"） |
| 能不能跑 | 在克隆里逐文件跑测试 | **227 项全绿** |
| all-in-one | 干净基线上 `git apply --check` → `git apply` → `git write-tree` | `--check` 通过；应用后树哈希 `28af12ac…` 与主仓库 `master^{tree}` **完全相同** |

复跑命令与那个 `GIT_CONFIG_*` 环境变量的原因（这份副本所在盘符不记录文件属主，
`safe.directory` 传不进 `git clone` 拉起的子进程）都写进了 `docs/如何合并-20261209.md`。

### 7.5 文档口径更正（都是实测推翻了旧说法）

| 文档 | 原来的说法 | 现在 |
| --- | --- | --- |
| `docs/如何合并-20261209.md` | "77 项单元测试全绿"、"应为 59 项全绿"（同一文档两个口径）、"补丁 43 个"、"配置 4 个键"、"本机没有摄像头" | 227 项 / 22 个文件、补丁数=提交数−1、8 个配置键、**有**摄像头（1280×720@30fps）并区分"真机实测的打开耗时"与"仍未真机验证的精度" |
| `tools/night/README.md` | 渲染"7 页"；工具表里 `tilt_model.py`/`real_hand_check.py`/`tap_metrics.py` 写成真实 TAB/CR，文件名丢了首字母（`ilt_model.py`）；产物行混着 `\t`/`\n`/`\r` | 10 页 + 三张提示页；控制字符清零（实测剩余控制字符数 = 0）；补 `run_all.py` 一行 |
| `src/app/selfcheck.py` | 注释说"开发副本里模型检查必然失败" | 改为"全新克隆的仓库不含 models/"，并点明当前 `vp-night/models` 其实是有的（这句原来与它自己 5 行后的实测结论矛盾） |
| `docs/NIGHT_SHIFT_20261208.md` §6.4④ | 引用了上面那句错误提示语 | 保留原文 + 加"修订"说明，不删历史 |

### 7.6 边界

- `run_all` 的真实画面体检用的是**录屏回放**（`_output/taps_*.mp4`，460×252），不是真机摄像头；
  真机那一档的数字来自第 2 轮（1280×720@30fps、打开 992ms、检测 10.6ms/帧），两者不能混着引用。
- 本轮**没有**新增任何判定/门控参数，`tap_detector.py` 与 `depth.py` 的门限一个都没动。
- 补丁验证只覆盖"干净基线 + 我们的全部编号补丁"这一种组合；队友仓库若已有别的改动，仍需
  `git am --3way` 后自己看冲突（方法 A 命令里已经带 `--3way`）。
- `docs/patches/` 不入库（`.gitignore` 里），换机器要按文档里的命令重新生成。

### 7.7 下一步（按优先级）

1. 真机跑 `SelfCheck.bat --camera`，确认摄像头那一行与 5s 上限；
2. 双击 `Start-Piano.bat` 验 GUI 冷启动（本轮仍只验了无窗口命令）；
3. 用 `collect_taps.py --camera 0 --save-video` 录 5 段带标注的真人敲击，跑 `tap_metrics.py`
   补上"真阳性率/误触率/混淆矩阵"——这是课程报告里唯一还缺的硬数据；
4. 把这个"手别不稳定"的发现整理成一小节（20s 翻 22 次、槽位化解耦）写进报告的问题分析。
