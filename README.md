# 桌面虚拟钢琴

基于摄像头和 MediaPipe 识别桌面指尖敲击，按曲谱评价演奏正确率。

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

主页有三种模式。**跟灯教学**会点亮当前琴键，弹对后提示下一键，学完显示参考速度和逐段节拍分析。**看谱练习**显示音名和拍数，当前音会停留到弹对或手动跳过，结束后给出评分和节拍分析。两个模式共用曲库，包含《小星星》《欢乐颂》《玛丽有只小羊羔》《生日快乐》《划船歌》《友谊地久天长》《伦敦桥》《平安夜》八个入门片段。**自由练习**可直接弹奏。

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
This diagnostic mode exercises real input and sound. The desktop song screen
continues to use mouse and keyboard until it is wired to the live session.

### 桌面交付演示

在集成仓库根目录安装依赖、下载 MediaPipe 模型，再启动桌面游戏。

```powershell
python -m pip install -r requirements.txt
python -m scripts.fetch_models
python -m src.app.main
```

1. 将 `docs/keyboard-a3.pdf` 按 A3、100% 比例打印，固定摄像头，让四个标记完整入镜。
2. 在主页选「纸键演奏」，允许 Windows 使用摄像头。看到预览后点「标定琴键」。
3. 先自由弹奏，确认黑键和白键的亮键与声音一致。移动纸或相机后重新标定。
4. 选一首歌，点「开始 / 重弹」。跟随倒计时与目标音提示，结束后看命中、漏弹、未匹配敲击和节拍得分。「自由弹奏」可结束当前曲目并返回无评分模式。
5. 关闭摄像头或退出纸键窗口，返回主页继续原来的键鼠练习。摄像头读不到画面时先关闭摄像头，再切换设备编号后重新打开，并检查设备权限和其他应用占用；音频错误时检查默认输出设备。

纸键模式采用 25 键 C4–C6，并使用音频时钟和统一的判定引擎。正式演示前，应实测黑键、相邻键、同键连敲、悬停和遮挡，记录实际帧率、误触和漏判。软件测试里的合成画面不能替代这一步。
