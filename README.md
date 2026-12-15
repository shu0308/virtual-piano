# 桌面虚拟钢琴

基于摄像头和 MediaPipe 识别桌面指尖敲击，按曲谱评价演奏正确率。

## V8 练习版

此分支提供源码。Windows 用户可以在仓库根目录运行以下命令，用 Python 3.13 创建独立环境。

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m scripts.fetch_models
.\.venv\Scripts\python.exe -m src.app.main
```

只用键盘或鼠标时可以跳过下载模型。使用纸键时，请先下载手部识别模型并按下方说明打印琴键纸。纸键默认开启多帧确认。免安装包中的 Python 运行环境没有纳入源码仓库。

### 打印纸键盘

首次打开时可选择 [A3 横向单页](docs/keyboard-a3.pdf) 或 [A4 纵向双页](docs/keyboard-a4.pdf)。请选择单面、实际大小（100%），关闭自动缩放。A4 版每页底部的标尺打印后应为 10 厘米。保留第 1 张，沿第 2 张左侧上下两条标线裁边，把裁好的左边缘叠到第 1 张右侧标线上，对齐琴键后从背面粘牢。四个角标都要完整保留。

只用键鼠可直接进入。勾选“我已打印，下次不再提醒”并关闭提示页后，本机当前用户不再收到启动提醒。主页按 F1 可重新打开提示并修改选择。

### 切换纸键演奏模式

每次启动后在任一模式开启纸键并标定一次。返回主页或选曲时，摄像头保持连接，暂停手部识别和麦克风辅助。切换跟灯教学、看谱练习、自由练习时自动沿用本次标定。点击“关闭纸键”或退出程序可释放摄像头。移动纸张或摄像头后请点击“重新标定”。关闭纸键后重新开启、画面尺寸改变或重启程序时需要重新标定。

### 指尖触纸模型

开启纸键时自动预热两个 CNN，切换模式时共用。拇指使用 12 月 14 日补训版（touch_detection_model.npz），其余手指使用 12 月 13 日压缩包对应的补训前权重（before-thumb-20261214.npz）。两个文件均由原 H5 导出，仅保留卷积和全连接层的数值权重。运行时使用 NumPy，无需安装 TensorFlow。

纸键默认在明确下压后等待至少 100 毫秒，检查同一键上的两帧下压和周围手指的动向。跟灯教学与看谱练习显示“多帧确认 · 单音”，同一组动作只选证据最充分的一个键，难区分时不发声。自由练习显示“多帧确认 · 和弦”，允许独立的多指和双手按键。极短按键、快速连按或手腕整体下沉可能被过滤。将 `config/dev.json` 的 `multi_frame_confirmation` 改为 `false` 并重启，可对照上一版。

较轻的下压会使用摄像头原始画面的 40×40 BGR 指尖区域判断触纸，模型分数达到 0.60 可作为支持证据。麦克风只提供敲击时间参考，不单独补音。仍需通过手指运动、同键落点、持续时间和去重检查。样本不写入磁盘，模型缺失或推理异常时继续按运动规则判断。

演奏页按 F3 查看触键 CNN 加载状态、调用次数和最近一次推理耗时。正常重敲时次数可能不变。需要对照时将 config/dev.json 的 paper_contact_ai 改为 false，再重启程序。

### 延迟诊断与测试

演奏时按 **F3** 显示或收起延迟面板。首次入镜时，让摄像头先看到悬停的手，再敲击。静止贴在纸上的手指需要先抬起再按。若启用低延迟输出后个别电脑出现杂音，可将 `config/dev.json` 的 `audio.prefer_wasapi` 设为 `false` 并重启。

- `python -m scripts.bench_taps` 在 8、9、10、15、30、60 FPS 下回放合成动作，检查首音和判定延迟。无需摄像头或声卡。
- `python -m pip install pytest` 后用 `python -m pytest tests -rs` 运行全部回归测试。变速集成测试需要 FFmpeg。
- [延迟指标、测试标准和实机复测方法](docs/latency.md)

[分工与实施计划](docs/分工与计划.md)

| 角色 | 目录 | 分支 |
| --- | --- | --- |
| A 感知与标定 | src/core/vision | feature/vision |
| B 判定引擎 | src/core/judge | feature/judge |
| C 音频与曲谱 | src/core/audio | feature/audio |
| D 游戏与 UI | src/app、src/backend | feature/game-ui |

各成员在模块分支开发，通过 Pull Request 合并到 main。提交示例：`feat(vision): 加入 ArUco 四角标定`。

共享数据结构位于 `src/core/types.py`。时间戳以秒为单位，使用音频时钟。开发配置统一放在 `config/dev.json`。

## W1 环境与验收

在仓库根目录打开 PowerShell。依赖清单以 Windows x64、Python 3.13 为基准。

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -c "import cv2, mediapipe, PIL; print(cv2.__version__, mediapipe.__version__, PIL.__version__)"
```

### A · 摄像头采集

```powershell
.\.venv\Scripts\python.exe -m src.core.vision.capture --seconds 10
.\.venv\Scripts\python.exe -m src.core.vision.capture --camera 1 --seconds 10
.\.venv\Scripts\python.exe -m src.core.vision.capture --fallback --seconds 10
```

第一条使用配置中的摄像头编号，第二条演示如何切换摄像头。脚本在预热后输出请求分辨率、实际分辨率、驱动报告帧率、实测帧率与读取失败次数。默认目标为 640×480、60 fps。实测低于 45 fps 时，按计划用 480×360 复测。此测试只覆盖摄像头采集，接入 MediaPipe 后还需测完整处理链路。退出码 `0` 表示达标，`1` 表示成功采集但未达标，`2` 表示摄像头打开或读取失败。

### D · 琴键纸与回放

直接打印 [A3 琴键纸](docs/keyboard-a3.pdf)，选择横向、实际大小 100%。C4–C6 共 25 键，键区总宽 352.5 毫米，白键节距 23.5 毫米、可见长度 150 毫米，黑键约宽 13.7 毫米、长 95 毫米。四角使用 `DICT_4X4_50`，左上、右上、右下、左下依次为 ID 0、1、2、3。标记中心和键区坐标都在配置中，以纸张左上角为原点，单位为毫米。黑键和白键区域重叠时，先判断黑键。

```powershell
.\.venv\Scripts\python.exe -m src.app.paper
.\.venv\Scripts\python.exe -m src.app.replay
```

生成脚本默认更新 `docs/keyboard-a3.pdf`。回放默认读取 `fixtures/tap-events.json`，按相对时间依次产生 C4、C4、G4、G4、E4 五个 `TapEvent`。界面可消费 `src.app.replay.replay(path)` 返回的事件。若用 GUI 主线程渲染，请在后台消费，或使用界面定时器按事件时间调度。

### D · 桌面练习

```powershell
.\.venv\Scripts\python.exe -m src.app.main
```

跟灯教学、看谱练习共用八首单声部主旋律。自由练习可直接演奏。

- 左侧按钮切换五线谱与简谱。每屏两小节，跟随练习位置翻页。结算时点左右箭头翻页。
- 蓝色为提示，绿色为命中，红色为错音。看谱模式仅标蓝谱面，自由练习亮绿表示已发声。
- 拖动上方音域滑条整体移调，默认 C4 至 C6。五线谱使用高音谱号，八度偏移标在谱面上方。简谱高八度加点。
- 节拍器默认关闭，点击开启，按减号或加号调速。6/8 拍每小节两大拍，其他按四分音符计拍。节拍器独立运行，不强制推进曲谱。
- 如麦克风拾取节拍声，请使用耳机。

可用鼠标点击或按琴键上标注的字母和数字。低音区白键对应 Z、X、C、V、B、N、M，黑键对应 S、D、G、H、J。高音区白键对应 Q、W、E、R、T、Y、U、I，黑键对应 2、3、5、6、7。各模式均通过默认音频输出设备播放合成琴音。

看谱练习中，每个目标音弹对加一分，错音可重试，跳过不加分。弹完自动结算，也可以提前点击「结束练习」。结算从连续一次弹对的音符间隔估计你的参考速度，再结合谱面拍数标记偏快、偏慢或稳定。重试和跳过会中断可比较间隔，样本不足时只显示得分。点「再弹一次」或按回车重练，点「返回选曲」换曲。

按 F11 切换全屏，画面保持比例。Esc 在全屏下先恢复窗口，在窗口模式下返回主页。可用 `--practice` 或 `--free` 直达对应模式。

替换背景时，将新图片保存为 `assets/piano-background.jpg` 后重新启动。背景会等比放大并居中裁剪，统一调暗以便阅读文字。图片缺失或无法读取时，程序使用深色纯色背景。

### 模块接口

- A 负责直接读取摄像头。其他模块使用 `HandFrame` 或 `TapEvent`。手部关键点为归一化图像坐标，桌面毫米坐标由标定映射得到。
- `HandFrame.ts` 是采集时刻，`TapEvent.ts` 是估计触桌时刻，`Note.ts` 是曲谱中应弹时刻。真实运行时使用 C 的单调音频时钟，单位为秒。曲谱时间与采集时间在开始演奏时对齐。帧率测量用单调计时器计算耗时，假数据回放用单调计时器调度相对时间。
- `finger` 从拇指到小指依次为 0–4。默认配置的 `key_id` 为 0–24，音名取 `config/dev.json` 的 `key_names`。`duration` 以秒为单位。`Judgement.delta_ms` 大于零表示晚弹，小于零表示早弹。

分工计划引用的原始 `docs/选题分析.md` 取得后可补入仓库。

### Integration branch

The integrated interface uses A's vision implementation, B's tap detector, and
`src.core.judge.Judge` for scoring. B's standalone diagnostic is `python BPart.py`.

- Key IDs 0–24 map chromatically from C4 to C6 (MIDI 60–84). D's printed
  key geometry is authoritative, including black-key precedence. C's legacy MIDI
  folding demo still targets C4–B4.
- Stamp A's frame with `PianoSession.capture_timestamp()` before inference.
  `PianoSession.process()` projects the normalized landmarks through A's
  calibration to millimeters and uses the printed 2D key geometry. Pass
  `mirrored=True` when tracker output is horizontally mirrored relative to the
  calibration image. Motion depth still uses image y, as B's thresholds expect.
- Start C's Synth before creating a PianoSession. Capture timestamps use audio
  seconds, and the session maps them to seconds from the same song epoch.
  Submit the resulting events to the UI on its own thread when wiring the live
  camera. The desktop entry point still supports its existing local controls.

Smoke checks:

```powershell
python -m src.app.main --help
python BPart.py
python -m scripts.m1_demo --backend null --fold --melody
python -m pytest
```

### Live camera and paper keyboard check

Print `docs/keyboard-a3.pdf` on A3 at 100% scale. Run these commands from the
integration repository:

```powershell
python -m scripts.fetch_models
python -m scripts.vision_demo --live-taps
```

Show all four markers, then press **C** in the preview. Tap a white key or a
black key to hear it and see the detected key ID and note name in the terminal.
Press **Q** or **Esc** to exit. Use **S** to save a calibration and
`--calibration config/calibration.json` to load it for the same camera setup.
Recalibrate if the camera or paper moves.

Capture, tracking, and marker detection use unmirrored frames. With
`--live-taps`, the camera stamps frames from the audio clock before tracking.
This diagnostic mode exercises real input and sound. The same input is available in all three desktop practice modes.

### 桌面交付演示

在集成仓库根目录安装依赖、下载 MediaPipe 模型，再启动桌面游戏。

```powershell
python -m pip install -r requirements.txt
python -m scripts.fetch_models
python -m src.app.main
```

1. 将 `docs/keyboard-a3.pdf` 按 A3、100% 比例打印。固定摄像头，让四个标记完整入镜。
2. 「跟灯教学」和「看谱练习」选曲后会询问是否开启摄像头。自由练习可直接点击右侧「开启纸键」。看到预览后，点击「标定琴键」。
3. 敲击琴键纸即可按该模式的规则弹奏。教学会推进提示，乐谱练习会计分，自由练习可直接弹奏。键盘和鼠标也可以继续用。
4. 移动纸或相机后重新标定。若摄像头无法打开，在关闭状态点击设备编号切换后重试。返回主页或选曲页时保留标定，点击“关闭纸键”或退出程序会释放摄像头。

纸键模式采用 25 键，默认音域为 C4–C6。正式演示前，应实测黑键、相邻键、同键连敲、悬停和遮挡，记录实际帧率、误触和漏判。

### 曲谱来源

以下公版旋律已按教学需要移调、简化节奏。

- 小星星 — 法国民歌，莫扎特 K.265 主题，18 世纪。
- 欢乐颂 — 贝多芬第九交响曲末乐章主题，1826 年 Schott 总谱。
- 玛丽有只小羊羔 — 19 世纪美国童谣，Lowell Mason 曲调。
- 生日快乐 — Hill 姐妹 Good Morning to All，1893 年 Song Stories for the Kindergarten。
- 划船歌 — E. O. Lyte 版本，1881 年 Franklin Square Song Collection。
- 友谊地久天长 — 苏格兰传统曲调，1799 年 Thomson 歌集。
- 伦敦桥 — 19 世纪英国传统童谣曲调。
- 平安夜 — Franz Xaver Gruber，1818 年曲调。
