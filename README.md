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

直接打印 [A3 琴键纸](docs/keyboard-a3.pdf)，选择横向、实际大小 100%。四角使用 `DICT_4X4_50`，左上、右上、右下、左下依次为 ID 0、1、2、3。标记中心和键区坐标都在配置中，以纸张左上角为原点，单位为毫米。黑键和白键区域重叠时，先判断黑键。

```powershell
.\.venv\Scripts\python.exe -m src.app.paper
.\.venv\Scripts\python.exe -m src.app.replay
```

生成脚本默认更新 `docs/keyboard-a3.pdf`。回放默认读取 `fixtures/tap-events.json`，按相对时间依次产生 C4、C4、G4、G4、E4 五个 `TapEvent`。界面可消费 `src.app.replay.replay(path)` 返回的事件。若用 GUI 主线程渲染，请在后台消费，或使用界面定时器按事件时间调度。

### C · 音频与曲谱

```powershell
.\\.venv\\Scripts\\python.exe -m src.core.audio.clock --seconds 3 --backend null
.\\.venv\\Scripts\\python.exe -m src.core.audio.synth --demo --seconds 6
.\\.venv\\Scripts\\python.exe -m src.core.audio.midi --stats fixtures/twinkle.mid
.\\.venv\\Scripts\\python.exe -m src.core.audio.tempo --verify
.\\.venv\\Scripts\\python.exe -m pytest tests -q
```

`--backend null` 不打开声卡，用于没有音频设备的机器与单元测试。音频时钟是全系统唯一时间源：其它模块记录时间时调用 `AudioClock.now()`，不要用 `time.time()`。

`fixtures/twinkle.mid` 由 `scripts/make_fixture_midi.py` 生成，含一次中途变速，用来验证 tempo map。真实钢琴采样可用 `SampleBank.from_wav_dir()` 替换，混音与时钟无需改动。

### 模块接口

- A 负责直接读取摄像头。其他模块使用 `HandFrame` 或 `TapEvent`。手部关键点为归一化图像坐标，桌面毫米坐标由标定映射得到。
- `HandFrame.ts` 是采集时刻，`TapEvent.ts` 是估计触桌时刻，`Note.ts` 是曲谱中应弹时刻。真实运行时使用 C 的单调音频时钟，单位为秒。曲谱时间与采集时间在开始演奏时对齐。帧率测量用单调计时器计算耗时，假数据回放用单调计时器调度相对时间。
- `finger` 从拇指到小指依次为 0–4。`key_id` 为 0–11，音名取 `config/dev.json` 的 `key_names`。`duration` 以秒为单位。`Judgement.delta_ms` 大于零表示晚弹，小于零表示早弹。

分工计划引用的原始 `docs/选题分析.md` 取得后可补入仓库。
