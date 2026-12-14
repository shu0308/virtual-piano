# tools/night · 无头渲染 / 截图验证台

不接摄像头、不开窗口、不开声卡，就能把 App 的各页面连摄像头预览一起渲成 PNG，
用来做夜间改造的可视化证据与回归对照。

只读 `src/`、`config/`，不修改、不写回任何已有文件。

## 文件

| 文件 | 作用 |
| --- | --- |
| `fake_camera.py` | 合成“手机拍到的 A3 键盘纸”画面；用**真实检测链路**标定回来；按 App 同路径生成 `CameraSnapshot` |
| `render_pages.py` | 用 `GameView` 无头渲染 16 个页面到 `_output/pages/`，并打印一张 JSON 汇总（`--only 08,09` 只重渲指定前缀的几页，不覆盖 `summary.json`） |
| `threshold_curve.py` | **入阈阈值的代价曲线（第 24 轮）**：`press_depth_enter` 从 6 扫到 14 × `min_down_velocity` 三档，共 21 格，每格跑完整录屏，记事件数 / 峰值深度分位数 / 事件间隔。用来回答"抬阈值能不能治'没碰到就响'"——**答案是不能**：抬到 10/14 事件数反而从 19 涨到 21/22（按压变短后被拆成两条）。写 `_output/threshold_curve.json` | python -m tools.night.threshold_curve --video <mp4> |
| `baseline_study.py` | **深度自适应零点的手术式验证（第 23 轮）**：7 个**合成**场景（静态蜷曲 / 渐变蜷曲+抖一下 / 整手下沉 / 正常敲击 / 长按不动 / 悬停抖动 / 快速换姿态），每个都把零点层关一遍、开一遍，比事件数与伪触发。证明的机制是"悬停深度常驻偏高 → 状态机空响一次后再也不响"（S1b 关 0 次 / 开 10 次）。写 `_output/baseline_study.json` | python -m tools.night.baseline_study |
| `thumb_study.py` | **拇指专项（第 31 轮）**：逐指统计"尝试 / 接受 / 中断"，并把拇指的失败拆到三个可测的原因上（落点出键床、边缘容忍、增益）；带合成场景矩阵。写 `_output/thumb_study.json` | python -m tools.night.thumb_study --video <mp4> |
| `thumb_motion_axes.py` | **拇指运动轴分解**：把相邻帧的指尖位移按掌面法向 / 掌面内分解，比五指的 `normal/inplane`。用来判"拇指下压小"是几何事实还是模型问题——实测拇指 0.724，与其余四指（0.682~0.801）一致。写 `_output/thumb_motion_axes.json` | python -m tools.night.thumb_motion_axes |
| `thumb_anchor_compare.py` | **拇指参照点对比**：同一批帧上分别用 MCP(2) / CMC(1) / 腕 当参照算下压量，比 p50 与越阈比例。实测 MCP p50 11.77mm → CMC **22.18mm**（越 6mm 阈值），这是把拇指参照点改成 CMC 的依据。写 `_output/thumb_anchor_compare.json` | python -m tools.night.thumb_anchor_compare |
| `thumb_landmark_quality.py` | **拇指关键点质量**：用"骨长是常量"这个物理约束反推模型准不准——逐指算三段骨长的变异系数 CV。实测拇指 CV **0.165**，是五指里最稳的 ⇒ 排除"模型不认识拇指"。写 `_output/thumb_landmark_quality.json` | python -m tools.night.thumb_landmark_quality |
| `shadow_probe.py` | **阴影证据的阳性率**：把**每一个**指尖样本（不只是敲出事件的那些）都喂给 `shadow_veto.shadow_separates`，统计它说"悬空"的比例，顺手记指尖周围纸面亮度。回答"否决 0 条"是"手确实没悬空误响"还是"这套判据在 460×252 上根本不可能成立"。**只吃 `--video`，没有 `--camera`**。写 `_output/shadow_probe.json` | python -m tools.night.shadow_probe --video <mp4> |
| `layout_sweep.py` | **多分辨率扫描（第 32 轮）**：四个窗口尺寸各跑一遍 `render_pages`（另补 2 张它没有的页），用矩形数学量每页的**溢出/重叠**、用墨迹量像素余量、按客户区折算最小字号，写 `_output/layout_sweep.json`（`--no-render` 只算数、`--sizes` 换尺寸、`--json` 换输出） |
| `README.md` | 本文件 |

`fake_camera.py` 对外三个入口：

- `paper_frame(size=(1280,720), tilt=35.0, noise=4.0, seed=7)` → BGR 图。
  深色桌面 + 透视梯形白纸（`getPerspectiveTransform`+`warpPerspective`）+ 四个 ArUco 角标
  + 按 `keybed_mm` / `white_key_ids` / `black_key_ids_by_gap` / `black_key_width_ratio` /
  `black_key_height_ratio` 画的黑白琴键 + 失焦/暗角/噪声。`seed` 固定 ⇒ 截图可复现。
- `synthetic_camera(size=(1280,720), tilt_deg=35.0)` → `(frame, Calibration)`。
  标定走 `detect_markers` + `calibration_from_marker_corners`（参数全取 `config/dev.json`
  的 `keyboard_paper`），`reproj_err_px ≥ 2.0` 直接断言失败。
- `fake_snapshot(calibration, paper, frame, calibrated=True, hover=12, message="已标定")`
  → `CameraSnapshot`。已标定走 `draw_overlay` → `rectify_preview`；未标定走
  `draw_overlay` → `fit_preview` → `_preview_notice`，与 `CameraPlay._frames` 一致。

## 三条命令

先设解释器与路径（PowerShell）：

```powershell
$py = "E:\大二上\pyhton小组作业\_v7_extract\V2_261202VirtualPiano-Windows-x64-TapFix\VirtualPiano\runtime\python.exe"
$env:PYTHONPATH = "E:\大二上\pyhton小组作业\vp-night"
Set-Location "E:\大二上\pyhton小组作业\vp-night"
```

1）合成相机自检（重投影误差 / 角标数 / 预览尺寸，顺带存一张 `_output/fake_camera_probe.png`）：

```powershell
& $py -X utf8 tools\night\fake_camera.py
```

2）渲染全部 15 页到 `_output/pages/`（同时写 `summary.json`）：

```powershell
& $py -X utf8 tools\night\render_pages.py
```

3）换角度/换画幅再渲一套（对照 `tilt` 是否真的影响成像）：

```powershell
& $py -X utf8 tools\night\render_pages.py --window 1440x900 --tilt 55 --out _output/pages_tilt55
```

两个脚本都是一次跑通、退出码 0。实测（本机冷启动）：`fake_camera.py` 约 3.6s、
`render_pages.py` 内部耗时 2.86s（第 18 轮加了第 15 页之后实测；含诊断页那两次**真自检**：
冷 1.53s + 热 0.19s；含解释器启动的墙钟会更长）。首次字体缓存/机器有别的负载时会偏慢。

## 产物

`_output/pages/` 下 15 张图，命名 `NN_页面.png`，尺寸 = `Viewport.fit(1440, 900)` = **984×900**：

| 文件 | 页面 | 相机 |
| --- | --- | --- |
| `01_home.png` | `home`（主页，Tab 焦点在“跟灯教学”） | 无 |
| `02_library_practice.png` | `library` + `lesson_mode="practice"` | 无 |
| `03_library_teaching.png` | `library` + `lesson_mode="teaching"` | 无 |
| `04_free_未标定.png` | `free` | 有，未标定（`fit_preview` + 顶部提示条） |
| `05_free_已标定.png` | `free` | 有，已标定（`rectify_preview`，悬停 C5） |
| `06_practice.png` | `practice`（小星星，已弹对 3 音，第 4 音按下中） | 有，已标定 |
| `07_teaching.png` | `teaching`（小星星，目标 C4 亮起） | 有，已标定 |
| `08_hint_nohand.png` | `free` + 教练提示「手还没进画面」 | 有，已标定 |
| `09_hint_handlost.png` | `practice` + 教练提示「手离开画面了」 | 有，已标定 |
| `10_hint_low3d.png` | `free` + 教练提示「3D 跟踪不稳」 | 有，已标定（`world_use_rate` 调低） |
| `11_latency_ok.png` | `practice` + 「对齐节拍」成功态（8 下、系统晚 38ms、抖动 6ms） | 有，已标定 |
| `12_latency_fail.png` | `practice` + 「对齐节拍」样本不足态（只敲 3 下） | 有，已标定 |
| `13_diagnostics.png` | `diagnostics`（诊断/关于页，**本机真实自检** 8/8 通过） | 无 |
| `14_diagnostics_fail.png` | `diagnostics` + 在真结果上注入一条「手部模型缺失」 | 无 |
| `15_practice_metronome.png` | `practice` + 节拍器开（100 拍/分）+ A-B 循环第 4~7 音的第 2 轮 | 有，已标定 |

`summary.json` 每张图都带：尺寸、`std`、`camera_preview_rect()`、`renderer_box`
（`left/right/top/bottom`，其中 `top` 取 `src.app.render.TOP`，因为 `PianoRenderer`
本身没有 `top` 属性）、`rect_vs_keyboard_px`（按预览矩形定义算，恒 0）、
`preview_border_px`（图里黄框的**实际像素列** vs 键盘左右边界）。

本次实测（tilt=35°）：`reproj_err_px = 0.108`，4 个角标全检出，
`preview_border_px.diff = [+1, -2] px`，与 `tests/test_camera_alignment.py`
的 ±2px 容差一致；`min_std = 21.7`（远大于 5，非全黑）。
换成 `--tilt 55` 复跑：`reproj_err_px = 0.452`、`min_std = 21.7`、
`preview_border_px.diff = [+1, -2]`，倾斜变大后误差仍在 2px 以内。

## 已知限制

1. **画面里没有手**。合成图只有纸和桌面，`draw_overlay` 不会画 MediaPipe 骨架，也不会画
   黄色指尖光圈。主键盘上的“相机悬停高亮”是把 `snapshot.hover`（固定 12 = C5）直接喂给
   `hover_key()` 得到的——它验证的是“hover 能从预览传到主键盘”这条接线，不是从像素里检测出来的。
2. **重投影误差只代表几何自洽**。0.1~0.5px 说明合成投影与标定模型一致，不代表真机现场的误差；
   真实设备还要看反光、纸张翘曲、角标被手指遮挡。
3. **`tilt` 是建模参数，不是某台相机的真实姿态**。用的是“针孔 + 纸绕水平轴倾斜”的简化模型
   （焦距 900、物距 900mm），只保证“纸的远边更窄更靠上”这个定性事实；`noise`/暗角/暖白平衡
   同样是经验值。
4. **只认 `config/dev.json`**。改 `keyboard_paper` 的参数后重跑即可，脚本不写回配置；
   换别的 config 需要自己调 `fake_camera.load_config(path)`。
5. **渲染依赖系统中文字体**。`src/app/render.py` 找 `C:\Windows\Fonts\msyh.ttc` 等，缺字体直接抛错；
   这是 App 本身的既有依赖，不是本工具引入的。
6. **`GameView.frame()` 只有 home 页按 viewport 出图**，其余页面返回 1120×1024 的舞台；
   缩放到 Viewport 是 App 里 `tick()` 干的活，`render_pages.py` 里自己补了这一步
   （INTER_AREA / INTER_CUBIC，与 `tick()` 同规则）。
7. **未标定预览的顶部提示条是重画的**。`draw_overlay` 的 banner 用 `cv2.putText` 画，中文会变成
   `???`；App 的做法是传 `banner=""` 再用 `_preview_notice` 按预览尺寸重画一遍，本工具照抄。
8. **不验证音频链路**。`StubSound` 只是接口替身（`error=False`、`play()` 只记录、`stream=None`），
   声卡相关验证请看 `tests/test_game_pipeline.py`。
9. **只读数据永远是只读**。本目录只新增加文件；导入 `src/` 会顺带刷新 `__pycache__` 字节码，
   不改任何源码。`_output/` 是产物目录，可以随时重跑覆盖。


---

# 其余夜间工具（同一目录，各自独立可跑）

| 文件 | 作用 | 命令 |
| --- | --- | --- |
| `tilt_model.py` | 针孔相机 + 三段指骨手模型，扫描相机俯角，量“旧口径 vs 3D 口径”的读数 | python -m tools.night.tilt_model |
| sensitivity.py | 按“指尖实际下落 4/8/12/20mm”分档，看两种口径各读多少 | python -m tools.night.sensitivity |
| geometry_check.py | 只用一个点复核“投影位移 ∝ cot(俯角)”，不依赖手模型 | python -m tools.night.geometry_check |
| measure_session.py | 端到端对照：悬停 2 秒的误触发 + 敲击是否命中（含平滑器） | python -m tools.night.measure_session |
| partial_calib_study.py | 角标子集（同侧/对角/三角/四角）× 俯角的键中心误差实验 | python -m tools.night.partial_calib_study |
| `keymap_audit.py` | 全键位映射审计：25 个键 × 7 种机位 × 3 档角点噪声，逐键量“会不会错到别的键”（含部分角标退化） | python -m tools.night.keymap_audit |
| `real_hand_check.py` | 用录屏里的**真实相机画面**跑真 MediaPipe，查世界坐标可用性与掌长 | python -m tools.night.real_hand_check --video <mp4> --seconds 6,12,18 |
| collect_taps.py | 真机敲击采集：敲的同时按空格标注，落盘 JSON；--save-video 可同时录原始帧供离线复算 | python -m tools.night.collect_taps --camera 0 --seconds 60 --save-video |
| `tap_metrics.py` | 把采集结果算成 TP / 漏检 / 错键 / 误触 | python -m tools.night.tap_metrics --latest |
| `tap_protocol.py` | 悬停/敲击**分段**采集协议：按秒自动分段（hover 5s → 敲 10 下 20s → hover 5s → 敲 10 下 20s），标签由程序生成、不用手按键；不存帧、不落视频、不出声；出每段事件率与峰值/速度分位数。**FP 能被证明（hover 段内的事件就是误响），TPR 不能**（没有逐次真值，只报“最多能命中几成”）。`--video` 走 `offline_eval` 的会话管线离线重放，`--json-only` / `--no-window` 供批量用，写 `_output/tap_protocol.json`。需人配合，**不进 `run_all`** | python -m tools.night.tap_protocol --camera 0 |
| `latency_study.py` | 离线评估“对齐节拍”的偏移估计器：回收精度 / 人类抖动 / 离群鲁棒性 / 少样本，四组各 200 次试验，固定种子 | python -m tools.night.latency_study |
| `offline_eval.py` | 录屏端到端评测：跑完整 `PianoSession`，出规模与解码 / 帧层 / 槽位稳定性 / 事件 / 帧预算五组数字，写 `_output/offline_eval.json` | python -m tools.night.offline_eval |
| `mic_study.py` | 麦克风辅助敲击的离线标定：**合成音频块**喂 `OnsetAnalyzer`，四组数字（不同 SNR 的检出率 / 底噪升高自动停用与恢复 / 两下敲击的最小可分间隔 / 自己琴声是否被当敲击），写 `_output/mic_study.json`。**全程不开输入输出流**（`source=offline`），固定种子可复算 | python -m tools.night.mic_study |
| `frame_profile.py` | 每帧开销剖析：按 App 的帧循环拆 9 个阶段分别计时（`read`/`pre`/`infer`/`post`/`smooth`/`depth`/`other`/`overlay`/`preview`），背靠背多次取中位数，出 p50/p95/p99 与占比、前 3 热点，写 `_output/frame_profile.json`；`--fingerprint A B` 对账两份 `offline_eval.json` 的行为指纹；`--tradeoff`（默认不开）另跑「缩小推理 / 隔帧推理 vs 现状」的时延–质量实验，写 `_output/frame_tradeoff.json` | python -m tools.night.frame_profile |
| `smooth_check.py` | 平滑器两个最小实验：**静态手 30 帧后 x 是否收敛到输入**、**单点突变是否只影响自己**。输入是 `fixtures/real_hand_frame.json`（录屏第 695 帧的真实 21 点），偏差同时换算成 px / mm / 白键，写 `_output/smooth_check.json`。判据只看因果明确的真值，不看抖动统计 | python -m tools.night.smooth_check |
| `median_study.py` | x 方向中值窗口取多少：`median_window ∈ {1,2,3,5}` 四档各跑一遍，量 **A 录屏事件/键位吻合率（含成对"救回/弄坏"）、B 单点尖峰衰减与恢复帧数 + 真实数据尖峰普查、C 7 机位悬停误触、D 移动手稳态滞后**，按预置规则给出决策，写 `_output/median_study.json` | python -m tools.night.median_study |
| smoke_launch.py | 隐藏窗口跑一遍 run_game 的初始化与贴图路径 | python -m tools.night.smoke_launch |
| `soak.py` | **长时浸泡与资源泄漏（第 16 轮）**：回放录屏、按 30fps 墙钟节奏驱动 App 自己的 `CameraPlay._frames`，每 `--interval-s` 秒采一次 tracemalloc / RSS / gc 对象数 / 线程数 / 句柄数 / **每张状态表的 len 与代码上限**；周期性发「切曲」「重标定」命令；对时间做最小二乘，按"斜率>0 且 t≥2 且单调 且超过量级门槛"判无界。写 `_output/soak.json`（半路被打断也留 `soak.partial.json`）。默认 10 分钟，**不进 `run_all`** | python -m tools.night.soak --minutes 10 |
| make_release.py | 组装"解压即可双击"的发布目录：拷 runtime/models + 源码，写 build_info.json，三道校验；`--no-runtime` 只组装代码 | python -m tools.night.make_release --no-runtime |
| `run_all.py` | 一键复跑：45 个测试文件 + 11 组实验/构建步骤（机位扫描、灵敏度分档、纯几何复核、新旧口径对照、角标子集、键位映射审计、时延标定、麦克风离线、无头渲染、发布物组装、发布物校验）+ 录屏端到端评测 + 每帧开销剖析 = **13 步**（后两步需要录屏），最后打印可对账的摘要；**任何一步红都会在摘要里点名**。完整 393MB 的发布物组装不在这里跑（`--no-runtime` 足够验证流程） | python -m tools.night.run_all |
| `layout_sweep.py` | **多分辨率扫描（第 32 轮）**：1280×720 / 1366×768 / 1440×900 / 1920×1080 各跑一遍出图，再按矩形量每页的**溢出像素**（stage px 与 viewport px）、关键矩形（键盘/侧边栏/得分盒/按钮行/逐音表）的**重叠与余量**、最小字号在屏幕上剩几个像素、以及 `layout_guard` 的判定，写 `_output/layout_sweep.json`。`--no-render` 复用已有图（5s）、`--sizes 1024x768` 换尺寸 | python -m tools.night.layout_sweep |

产物都在 `_output/`：`tilt_sweep.json`、`sensitivity.json`、`geometry_check.json`、
`session_compare.json`、`partial_calib.json`、`keymap_audit.json`、`real_hand_check.json`、
`live_check.json`、`offline_eval.json`、`frame_profile.json`、`latency_study.json`、
`smooth_check.json`、`median_study.json`、`mic_study.json`、`pages/*.png`、`taps_*.json`、
`layout_sweep.json`（+ `pages_<W>x<H>/` 四套图）、`soak.json`（+ `soak.partial.json`）、
`threshold_curve.json`、`baseline_study.json`、`shadow_probe.json`、`tap_protocol.json`、
`thumb_study.json`、`thumb_motion_axes.json`、`thumb_anchor_compare.json`、
`thumb_landmark_quality.json`、`frame_tradeoff.json`、
`release/VirtualPiano-<版本>-win64/`（发布目录，含 `MANIFEST.sha256` 与 `RELEASE_NOTES.md`）。

> 每个实验的**数字、口径与复跑命令**汇总在 `docs/附录-实验汇总.md`（34 行表）；
> 哪些数字不能当结论引用，见那份文档的 §3。

## `median_study.py` 的口径（数字进报告前先看这段）

| 项目 | 定义 |
| --- | --- |
| 自变量 | `median_window ∈ {1, 2, 3, 5}`；`thumb_median_window` 固定 1 不动，`tap_detector` / `depth` 一行不改 |
| 键位真值 | 按压窗口 `[t_down, t_down+0.25s]` 内、**平滑前**指尖经同一份标定/布局（`key_at_stable`，无滞回、无记忆）映射出的键的多数票（与第 15 轮 `smooth_event_diff` 同一套）。窗口锚在**这条管线自己报的** `t_down` 上，所以滞后不会被算成"错键"，但真值仍然结构上偏向无滞后的窗口——只能用来证明"中值没把键读错" |
| 成对比较（决策依据） | 各档事件按 (手指, 时间差 ≤0.3s) 对齐到 1 档：`only_other_right` = 基线错、这一档对（**中值救回的键**），`only_base_right` = 基线对、这一档错 |
| 尖峰衰减 | 1 − 探针点输出峰值偏差 / 输入突跳 0.1。注意 One-Euro 自己也会吃掉一部分（窗口 1 时就有 41.8%），所以看的是**增量** |
| 恢复帧数 | 突跳后输出回到 0.1px 以内且之后不再超出的帧数 |
| 尖峰普查 | 平滑前 x、非拇指点、连续三帧「跳出去又跳回来」。**关键点·帧** 与**发生实例**（一帧一只手）分开记；并按同帧几个点一起跳分类（1 点 = 中值能治，一片点 = 关联/重捕获，中值治不了）；只有指尖 4/8/12/16/20 的 x 进键位判定 |
| 悬停误触 | 复用 `measure_session` 的合成场景，7 个机位 × 悬停 60 帧（2 s），另外附带"敲一下是否命中 12 号键"当阳性对照 |
| 滞后 | 已知匀速横向轨迹（1 / 3 键每秒），输出与"输入延迟 k 帧"误差最小的 k，抛物线插值到小数帧；毫米与白键按这段录屏自己的标定换算 |
| 确定性 | 无随机数（合成噪声固定种子 20261209）；标定只算一次、四档共用同一份深拷贝；计数与几何字段逐位可复现 |

## `smooth_check.py` 的口径（数字进报告前先看这段）

| 项目 | 定义 |
| --- | --- |
| 输入 | `fixtures/real_hand_frame.json` = 录屏 `taps_20261209-000321.mp4` 第 695 帧的真实 21 点（score 0.9998、visibility 全 0.9998）。不用合成手，是为了"输入真值"本身没有建模假设 |
| 实验 A | 同一组点连喂 30 帧。静止输入 ⇒ 输出必须收敛到输入。判据：非拇指点 \|Δx\| < 0.1px（0.1px = 2.17e-4 归一化）。拇指按 `thumb_median_window=1` 不做中值，不参与判据 |
| 实验 B | 30 帧静止喂到收敛 → 只让 5 号点 x 跳 0.1（1 帧）→ 再 10 帧静止。判据：4/6 号邻居与其余无关点的 max\|Δx\| < 1e-6。**这一条没有"手姿依赖"，是纯粹的"窗口里装的是不是同一个点"** |
| px | = 归一化 x × 460（输入那帧录屏的宽度） |
| mm / 键 | 走这段录屏自己的标定：键床纸面宽 352.5mm，在 460×252 里横向占 171.447px ⇒ 0.48637 px/mm。白键 23.5mm、黑键 13.7mm（`config/dev.json` 的 `keyboard_paper`）。标定由 `offline_eval.calibrate_from_video` 给出（四角标、残差 2.365mm），`_check_scale()` 每次跑都把这条换算再验一遍（不一致会写进 `scale.consistency`） |
| 退出码 | 两个实验都过才 0。所以它可以直接当"中值历史必须按点分"的回归门 |


## `frame_profile.py` 的口径（数字进报告前先看这段）

| 项目 | 定义 |
| --- | --- |
| 跑的是哪条路径 | `camera_play._frames` 的每帧动作：读帧 → 检测（含 `pre`/`infer`/`post`）→ 平滑 → 会话（深度门 + 判定）→ 悬停/记账 → `frame.copy()`+`draw_overlay` → `rectify_preview`+状态条。**不是** `offline_eval` 的"会话管线"，所以两边的整帧数字不能互相替代 |
| `pre` / `infer` / `post` | 颜色转换 + `mp.Image` 构造 / `detect_for_video` / 把 21 点搬成 `Hand`。靠 `HandTracker.detect(marks=StageMarks(...))` 这条旁路分开；**不传就一次时钟都不读** |
| 占比 | 阶段累计毫秒 / 整帧累计毫秒（对整段录屏求和）。不用"p50 除 p50"：两段的中位数不在同一帧上 |
| 多次取中位数 | 默认背靠背 3 次，每个 p50/p95/p99/占比都取三次的中位数。单次结果随负载能漂 10%，不能当基线 |
| 热点排名 | 只排**叶子阶段**。`detect`/`draw` 是合并项（80% 的 `detect` 会把内部真正的头名 `infer` 挤掉），所以不进排名 |
| 能引用什么 | 只有同一台机器、同一份录屏、背靠背三次的中位数，以及**占比**。绝对毫秒不可跨机/跨时段引用（同一份代码实测在 17.6~38.9ms 两档之间跳过） |
| `--start-frame N` | 先空读 N 帧再开始计时。这份录屏前 300 帧只有 12.3% 有手，从第 0 帧截会得到比实际便宜的样片；`run_all` 里那一步就是 `--start-frame 300 --max-frames 200 --rounds 2`（约 19s，只回答"谁占大头"） |
| `--tradeoff` | 默认**不开**。同一份录屏上跑 baseline / 降分辨率 0.75×、0.5× / 隔帧四条臂，输出 **耗时 / 手部检出率 / 世界坐标 / 掌长 / 事件数 / 槽位抖动 / 手别翻转** 七列，写 `_output/frame_tradeoff.json`。它是"不能白拿的速度"的证据，不改默认行为 |
| `--fingerprint A B` | 逐项对账两份 `offline_eval.json` 的 20 个行为指纹（事件数/槽位抖动/手别翻转/检出率/掌长分位/丢弃计数…），不相等就返回非 0 |

## `keymap_audit.py` 的口径（数字进报告前先看这段）

| 项目 | 定义 |
| --- | --- |
| 两个口径 | `stateless` = `Calibration.key_at` → `KeyLayout.hit_test`（严格边界，黑键优先）；`stateful` = `KeyboardLayout.key_at_stable(mm, last_key_id=真值键, hysteresis_mm=3.0)`——**会话 `session._map_key` 真正调用的那条**，多出"上一个键外扩 3mm 滞回 + 键床外保持"。每个数字都给两列，差异用 `saved / broken` 计数解释 |
| `neighbour` 口径 | 同 `stateful`，但上一个键取**物理相邻键**（用户刚从邻键移过来）。这是滞回最吃亏的方向；`_last_tip_key` 每帧更新，所以它衡量的是换键那一两帧的滞后，不是"永远弹不出邻键" |
| “对不对” | 同一个物理落点：真值单应性算出的键 vs 带噪标定算出的键。两边都走同一份键位几何，变的只有单应性——不是两套键位数学互相对照 |
| 误判 | 返回别的键**或返回 None**（没落在任何键上）都算。用户的“没响”和“响错键”一样是失败 |
| 键中心 | 白键取整列多边形的中心（`Key.center`），黑键取黑键矩形的中心 |
| 安全落点带 | 某条横线上“明确属于本键”的 x 区间：`hit_test` 回本键、离本键边界 > 0.5mm、且离所有**优先级更高**的键（黑键排在白键前面）都 > 0.5mm。白键中段被两侧黑键各吃掉 6.85mm，带宽因此只剩 8.80mm |
| 沿键宽取点 | 在 `[中心 ± (半宽 − 0.5mm)] ∩ 安全带` 里均匀取 x，y 固定在键中心高度（白键另有一组落在它最宽的那条横线上） |
| A 组 | 四角标定、零噪声、25 个键的中心回投，两口径都要 100%——错一个就是键位几何本身的 bug |
| B1 / B2 / C 的试验数 | B1 键中心：1.0px 主档 **120** 种子、0.5/2.0px 参考档 **60**；B2 边缘取点：1.0 与 2.0px 各 **120** 种子（×7 机位）；C 部分角标：每个 (俯角, 子集, 噪声) **120** 种子 |
| C 组 | 同侧两角 / 对角两角 / 三角，σ=0 与 0.5/1.0px。拟合前先核对与 `partial.calibrate_partial` 的 H 逐项相同（`path_checks.same_homography`），保证审的是同一条路径 |

只读 `config/dev.json` 与 `src/`，不接摄像头、不出声、不落图；耗时约 63~65s
（约 13 万个落点 × `hit_test` 单点 0.4~0.6ms 就是下限，机器负载能把它拉到 90s）。

## `offline_eval.py` 的口径（数字进报告前先看这段）

| 指标 | 定义 |
| --- | --- |
| `hand_rate` / `world_rate` / 掌长 | 与 `live_check.py` **同一份累加器**（直接 import `LiveStats`），所以两边可以逐位对账 |
| `slot_churn_per_s` | 以 `hand_key(hand)`（槽位优先，无槽位退回手别）为键；同一键连续出现的帧算一段，键消失后再出现记 1 次重建；除以"处理过的视频秒数" |
| `handedness_flips_per_s` | 相邻两帧都出现的同一键，手别变了记 1 次（跨中断的手别变化归 churn，不重复计） |
| 事件 | `PianoSession.process()` 真正返回的事件；同时用一层透明包装记下检测器里的"手掌合并 / 放弃 / 结算拒收"，用来分清"没动"和"动了但被拦" |
| `geometry.on_keybed_rate` | 指尖落在键床矩形内的手占比。0 事件时必须看它：它区分"手没动"和"手根本不在键床上" |
| 帧预算 | 每帧端到端耗时（检测 → 平滑 → 帧层记账 → 会话）的 p50/p95/p99，超 `1000/30`ms 的帧占比（严格大于才算超） |

时间基是**按视频 pts 推进的假时钟**（`AudioClock` 被 tick 出来，不开声卡），
合成器是只记账不发声的替身。计数类字段跑两次逐位相同；`timing` 段逐次不同（测的是机器负载）。

## `thumb_study.py` 的口径（数字进报告前先看这段）

第 31 轮（拇指专项）的测量脚本。默认跑 `_output` 里最大的那份 `taps_*.mp4`，
写 `_output/thumb_study.json`：

```powershell
& $py -X utf8 -m tools.night.thumb_study                          # 真实录屏 + 合成场景
& $py -X utf8 -m tools.night.thumb_study --thumb-gain 2.3 --no-synthetic --out _output\thumb_gain_ab
& $py -X utf8 -m tools.night.thumb_study --max-frames 300          # 先看形状（快）
```

| 指标 | 定义 |
| --- | --- |
| 完整会话管线 | `HandTracker` → `VisionSmoother` → `PianoSession`（标定/单应性/键位滞回/3D 深度/状态机/判定/发声调用），与 `offline_eval.py` 同一套，不发一声、不点摄像头 |
| 事件 | `PianoSession.process()` 真正返回的事件（会走到发声那一份） |
| 按压尝试 | 拦检测器的 `_finish_press` / `_abort`（签名与返回值原样透传，只观察），**含被拒收与放弃的**——只看事件数会漏掉"动了但不响"的那部分 |
| 丢弃原因 | 接管检测器的 `_log` 按关键字归类（`没落在键上` / `键稳定性` / `同键冷却` / `时长不合` / `帧数不足` / `可信度低` / `横向漂移` / `按住超时` / `连续丢失`）。"没落在键上"= `_finish_press` 里那条"整次按压都没落在键上" |
| `peak_mm` | 每次按压的最大深度，**相对该指自己的静止基线**（就是判定用的那个量），不是解剖位 |
| `anatomical_mm` | `dot(tip−MCP, 掌面法向)` 的绝对值。它主要反映"这根手指平时就蜷多少"，**不能**拿来比"谁按得更深" |
| `excursion_mm` | 行程代理：解剖位减去自己最近 60 帧（2 秒）的"最抬起值"。与检测器"抬起当基线"同一套约定，但没有事件的指头也能看这一组 |
| 键床外 | 指尖的**桌面毫米坐标**落在 `keybed_mm` 矩形外；同时记四个方向与"到矩形的最近距离"。`thumb_snap_keys` 是"夹回最近边缘会归到哪个键" |
| `edge_mm`（按压行里） | 这一次按压**结算那一帧**指尖到键床的距离。用它回答"边缘容忍开 2mm 能不能救回来"，而不是拿全片帧数猜 |
| 合成场景 | `thumb_tap_frames` 造"拇指敲某个键"的序列（落点对齐的是**桌面毫米坐标**，因为单应性假设点在纸面上）；`synthetic_matrix` 一次只动一个自变量（落点 / 增益 / 边缘容忍） |

只读 `config/dev.json`、`src/`、`tools/night/tilt_model.py` 与一段已有录屏：
不接摄像头、不开麦克风、不写帧到磁盘。实测（本机）整片 915 帧约 **25s**（含解释器启动），
合成场景六行 **0.53s**。

## 一条容易踩的坑（写在这里免得再踩）

合成相机的 target 参数必须对准**纸面中心**。早先默认 target 在原点，纸偏在画面一角，
透视被极端放大，测出来的“旧口径随俯角放大 13 倍”会虚高成 200 倍——结论方向对，数字全错。
现在所有脚本都用 _paper_center(paper) 取中心。
