# 调研：角色 C —— 音频与曲谱

> 模块：`src/core/audio/` ｜ 分支：`feature/audio` ｜ 调研日期：2026-11-22
> 对应交付物：`clock.py`（音频时钟）、`synth.py`（采样合成）、`midi.py`（曲谱解析）、`tempo.py`（变速）
> 依据：`README.md`（W1 验收）、`src/core/types.py`（数据结构）、`docs/分工与计划.md`

---

## 0. 一句话结论

**整个模块的技术风险不在"能不能发声"，而在"时间基准是否可信"。** 三个决定：

1. 用 **sounddevice + RawOutputStream + 固定 blocksize**，不用 pygame/pyaudio（延迟高一个数量级）；
2. **音频时钟 = 回调里累计的采样帧数**，全系统唯一时间源，禁止 `time.time()`；
3. **变速离线预渲染**，不做实时时间拉伸（librosa 官方定位就是离线，实时会抖）。

---

## 1. 音频输出方案对比

| 方案 | 典型延迟 | 复音 | 控制粒度 | 结论 |
|---|---|---|---|---|
| **sounddevice（PortAudio）** | 低延迟模式 20–30 ms；小块 + 独占驱动可到毫秒级 | 自己混音，无限 | 采样级 | ✅ **选它** |
| pyaudio | 同样基于 PortAudio，但 API 原始、回调易踩坑 | 自己混音 | 采样级 | 可用，不选 |
| pygame.mixer | 社区实测 >300 ms，且有断续 | 有限 | 通道级 | ❌ 音游不可用 |
| simpleaudio | 无混音、无回调 | 单流叠加困难 | 块级 | ❌ |

**关键证据：**

- PortAudio 的 `latency='low'` 一般对应 20–30 ms；把 `blocksize` 设到 256–512（44.1 kHz）时，缓冲本身只有 **5.8–11.6 ms**。
- 有实测报告：Windows 下用 WDM-KS 驱动 + sounddevice，用示波器测到 **1–1.5 ms**（n=42，mean 1.2 ms，sd 0.10 ms）——说明瓶颈在驱动与缓冲策略，不在 Python。
- 反例：Stack Overflow 上有人反馈 sounddevice/pyaudio >0.5 s、pygame >0.3 s——绝大多数是**没有设 blocksize、用了阻塞式 write、或走了系统混音器的大缓冲**，不是库本身的问题。

**实施要点：**

```python
import sounddevice as sd
BLOCK = 256          # @44100 -> 5.8ms
stream = sd.OutputStream(
    samplerate=44100, channels=2, dtype='float32',
    blocksize=BLOCK, latency='low', callback=callback,
)
```

- 一定要用 **callback 模式**，不要用阻塞 `write()`（阻塞写的时间点不可控，抖动大）。
- Linux/PipeWire 下 `latency='low'` 会走较小 quantum；Windows 下建议 WASAPI 独占（exclusive）或 WDM-KS 以拿到最低延迟。
- **注意 Windows 的共享模式会叠加系统混音缓冲**，这也是很多"Python 音频延迟高"的真正原因。

---

## 2. 采样与复音

### 2.1 音源选择

| 音源 | 授权 | 体积 | 说明 |
|---|---|---|---|
| **Salamander Grand Piano**（Alexander Holm，Yamaha C5） | **CC-BY-3.0** | 394 MB（16bit/44.1k）｜1.18 GB（24bit/48k） | 16 层力度，音质标杆 |
| **Salamander C5 Light（SF2）** | 同源 CC-BY | **24.5 MB** | 从 Salamander 抽稀的 SF2，课程项目最合适的起点 |

**授权注意**：CC-BY-3.0 要求**署名**。必须在 `README.md` 或 `docs/credits.md` 里写明作者与许可，并在仓库保留原始 LICENSE 文本。这是"规范 10 分"里的送分项，也避免答辩被问"你音源哪来的、有授权吗"。

### 2.2 工程化策略（决定性能的关键）

- **只做 12 个音**（C4–B4，对应 `config/dev.json` 的 `key_names`）× **2–3 个力度层**；
- 每个音**裁剪到 2.5–3 s**、单声道、44.1 kHz、16 bit → 单文件 ~200 KB，全库 **1–3 MB**，可直接放进仓库；
- 力度层之间做**线性交叉淡化**（`velocity` 0–1 映射到相邻两层权重），避免"轻按和重按是同一段录音"的假感；
- **启动时全部解码进内存**（numpy float32），按键时零磁盘 I/O、零对象创建；
- 混音自己做：一个 `voices` 列表，每个 voice 记 `(sample_idx, pos, gain)`，回调里逐块累加，超过 32 个 voice 时优先砍最弱的。

**反例（一定要避免）**：每次按键 `sd.play()` 新建流、或每次 `wavfile.read()` 读磁盘——这是绝大多数"Python 弹琴延迟 200 ms"的真实原因。

### 2.3 为什么不用 pyfluidsynth

pyfluidsynth 能直接吃 SF2、自带复音与包络，省事；但它是 C 库的 Python 绑定，**核心逻辑不在你们代码里**，评分上"工程与代码量"吃亏，也不符合"不要 clone 整项目"的精神。建议自写混音器（约 120 行），SF2 只作为素材来源。

---

## 3. 音频时钟（全系统唯一时间源）

**为什么必须统一**：摄像头 60 fps → 每帧 16.7 ms，帧间抖动 ±5 ms 很常见；若判定用 `time.time()`，抖动会直接变成判定误差。而音频回调的采样计数是**硬件时钟驱动的、单调的、精确到采样点**的。

```python
class AudioClock:
    def __init__(self, sr):
        self.sr = sr
        self._frames = 0          # 只在回调里累加
    def tick(self, frames):        # 回调入口调用
        self._frames += frames
    def now(self) -> float:        # 全系统读这个
        return self._frames / self.sr
```

三条纪律：

1. **只有回调线程能写 `_frames`**，其他线程只读（Python 的 int 自增在 GIL 下是原子的，够用；要更稳可以用 `itertools.count` 或加锁）；
2. **流启动前的时间戳处理**：`stream.start()` 返回后才开始计时，`now()` 在启动前返回 0；
3. **需要"墙钟"时**用 `time.monotonic()`，但**绝不用它做判定**——只用于日志、超时、指标上报。

> 加分点：在报告里画一张"视频帧时间戳 vs 音频时钟"的抖动对比图（同一段 30 s 录制，两条曲线），说服力极强。

---

## 4. MIDI 曲谱解析

### 4.1 库选型

| 库 | 特点 | 结论 |
|---|---|---|
| **mido** | 纯 Python、无重依赖、直接给 tick 与 tempo 消息 | ✅ 选它（可控、可解释） |
| pretty_midi | 基于 mido，直接给**绝对秒**，自带 tempo map 处理 | 可用；但封装厚，学习价值低 |
| symusic | 快 100 倍以上（21 ms vs 5.7 s） | 性能过剩，课程项目不需要 |

### 4.2 必须处理的四个坑

1. **tempo map**：`set_tempo` 会中途改变速度，不能全曲用一个 BPM。要维护 `(tick, tempo)` 表，分段累加：
   ```python
   def ticks_to_seconds(ticks, tempo_map, ticks_per_beat):
       # 逐段累加：Δsec = Δtick / ticks_per_beat * tempo_us / 1e6
   ```
   自己写这 30 行，是报告里"时间轴处理"一节的实料。
2. **`note_on` 且 `velocity == 0` 等价于 `note_off`**——漏了会得到一堆永不结束的音符。
3. **多轨合并**：只取钢琴轨（通常 channel 0），其余轨（鼓、弦乐）丢弃，否则判定会被"幽灵音符"污染。
4. **running status / 元事件**：mido 已处理，但遍历时注意 `msg.is_meta`（拍号、调号、歌词）。

### 4.3 输出结构

按 `types.py` 的 `Note(ts, key_id, duration)` 输出，另外附带 `bpm`、`beats_per_bar`、`first_note_ts`：

```
NoteTrack = {
  "notes": [Note, ...],        # 按 ts 排序
  "bpm": 120.0,
  "beats_per_bar": 4,
  "duration": 42.5,
}
```

**曲目筛选标准**（3–5 首，难度递进）：

- 只选**公有领域**：古典（小星星、欢乐颂、致爱丽丝片段、卡农简化版）或 Mutopia / MuseScore 标 `Public Domain` 的编曲；
- 单声部或简单双声部，音域限制在 **C4–B4**（与 12 键琴键纸一致）；
- 时长 30–60 s，BPM 60–120（太快的话 12 键根本按不过来）；
- 每首都要有"简化版"备选（去掉装饰音、合并快速音型）。

---

## 5. 变速（0.5x / 0.75x / 1.0x）

**核心判断：不要实时做时间拉伸。**

- librosa 官方文档明确它是**离线分析**库（"Skip it for real-time work"），相位声码器是分帧迭代算法，CPU 抖动会直接造成爆音；
- 实时拉伸还要处理"播放中途改速度"的状态切换，复杂度陡增，收益为零。

**正确做法：构建期预渲染。**

| 方案 | 质量 | 依赖 | 建议 |
|---|---|---|---|
| `ffmpeg -af atempo=0.5` | 中上，够用 | ffmpeg（本机已有） | ✅ **首选，一行命令** |
| `librosa.effects.time_stretch` | 中（相位声码器有"金属感"） | librosa + numba，安装重 | 备选 |
| `pyrubberband`（Rubber Band） | 最好 | 需装 `rubberband` 二进制 | 有余力再加 |

**重要细节**：变速**不能改变音高**。`atempo` 和 `time_stretch` 都保音高；而 `asetrate`、改变播放采样率会把钢琴变成花栗鼠——这是新手最常见的错误。

预渲染产物：`assets/tempo/theme_1.0.wav`、`1.0` 的 `0.75`、`0.5` 三份，运行时只做文件切换，零计算。**同时 `NoteTrack` 的 ts 乘以 `1/rate`，判定基准跟着变**——这一步要和 B 对齐，否则变速后判定全错。

---

## 6. 延迟测量（报告里的"实验"章节）

音游项目的延迟必须**实测**，不能写"应该很快"。

**方法：chirp/MLS + 互相关**（业界标准做法）

1. 播放 200 ms 的 1 kHz→4 kHz 扫频（chirp），同时用麦克风录音；
2. 对录音与原始信号做互相关，峰值位置即往返延迟；
3. **相关性比（dB）> 18 dB 视为测量有效**（这是文献里经验阈值），否则重测；
4. 重复 20 次取中位数与标准差。

**要区分两个数字，报告里分两行写：**

| 指标 | 含义 | 预期量级 |
|---|---|---|
| `audio_roundtrip_ms` | 声卡输出 + 空气 + 麦克风输入 | 10–40 ms（外放）｜< 10 ms（耳机+内录） |
| `e2e_ms` | 摄像头曝光 → MediaPipe → 判定 → 发声 | 60–120 ms（含 60 fps 的 16.7 ms 量化） |

> 麦克风回录法会把"空气传播"算进去（1 m ≈ 2.9 ms），所以报告里要注明测量条件（距离、是否外放），否则数字没意义。

---

## 7. 与其它模块的接口契约

| 接口 | 提供者 | 消费方 | 约定 |
|---|---|---|---|
| `clock.now() -> float` | C | A、B、D | 秒，单调递增，启动后从 0 开始 |
| `synth.play(key_id, velocity, when=None)` | C | B、D | `when=None` 表示立即；`velocity` 0–1 |
| `synth.stop_all()` | C | D | 切换页面/退出时调用，防挂音 |
| `midi.load(path) -> NoteTrack` | C | B、D | 已排序、已含 bpm |
| `tempo.set_rate(rate)` | C | D | 0.5/0.75/1.0；内部切音轨并同步通知 B |

**两条铁律**（与 `docs/分工与计划.md` 一致）：

1. **任何模块不准 `time.time()`**——要时间就问 `clock.now()`；
2. **任何模块不准自己开音频流**——只有 `synth` 能持有 OutputStream。

---

## 8. 环境现状（本机实测，2026-11-22）

| 项 | 结果 |
|---|---|
| 音频服务 | PipeWire（`pactl` 可用，PulseAudio 协议 35） |
| 声卡 | `sof-hda-dsp`（Intel Meteor Lake 板载） |
| ffmpeg | ✅ 已有（`/usr/bin/ffmpeg`），`atempo` 可用 |
| Python | 系统 3.15（无 numpy 等）、3.12 可用；**仓库 README 以 Windows + 3.13 为基准** |
| 已装库（`~/.venvs/vp-audio`） | sounddevice **0.5.6**、numpy **2.5.5**、mido、soundfile |
| 注意 | 角色 C 不依赖 mediapipe，可在任意 Python 3.12+ 环境独立开发；但**合并前要在团队统一环境里跑一遍** |

### 8.1 一个必须先知道的坑：U 盘是 FAT32

```
/dev/sda1  vfat  121G  62G  54G  /run/media/yang_wenyu/MI USB
```

- **FAT32 不支持符号链接**，`python -m venv` 在盘上会直接失败：
  `Error: Operation not permitted: 'lib' -> '.venv/lib64'`
- 解决：**代码在 U 盘，venv 放家目录**。本项目统一用 `~/.venvs/vp-audio`，运行时用绝对路径调解释器：
  `~/.venvs/vp-audio/bin/python -m src.core.audio.demo`
- 另外 FAT32 **单文件上限 4 GB**（音源素材够用，但不要再往仓库塞大文件）。

### 8.2 实测数据（本机 PipeWire + 板载声卡，非静音录制）

| 指标 | 实测值 |
|---|---|
| 设备默认低延迟 | **8.7 ms** |
| blocksize=256 @44.1k 名义缓冲 | 5.8 ms |
| API 报告的流延迟 | **11.6 ms**（2 个 block） |
| 回调间隔 | mean **5.80 ms**，sd **1.51 ms**，max **11.02 ms** |
| 2 s 内回调次数 | 339（理论 344） |
| 欠载/爆音 | 无 |

**两个可直接写进报告的结论：**

1. **Python 完全能做出音游级低延迟**：11.6 ms 的流延迟 + 1.5 ms 回调抖动，远优于常见的 "Python 音频延迟 200 ms" 传闻——那些案例几乎都是没设 blocksize 或走了系统混音大缓冲。
2. **时钟对齐必须记录首帧时刻**：静音流 2 s 里，音频时钟比墙钟慢 **38 ms**，但这 38 ms 几乎全是"流启动晚于 `t0`"，不是晶振漂移。所以 `AudioClock` 必须提供 `start_epoch`（首块回调的 `time.monotonic()`），否则每轮测试都会系统性地差几十毫秒。

```python
# 正确做法
first_cb_monotonic: float | None = None

def cb(outdata, frames, t, status):
    global first_cb_monotonic
    if first_cb_monotonic is None:
        first_cb_monotonic = time.monotonic()
    clock.tick(frames)
```

---

## 9. 风险与后备

| 风险 | 触发信号 | 后备 |
|---|---|---|
| 外放延迟过大（>150 ms） | e2e 实测超标 | 判定窗口整体右移（offset 校准兜住）；报告里如实写"外放场景需校准" |
| 板载声卡爆音 | 回调里出现 underflow | 加大 blocksize 到 512；或降采样到 22050 |
| 音源体积超标 | 仓库 >50 MB | 只留 1 个力度层 + 单声道 + 2 s 裁剪 |
| MIDI 曲目找不到合规的 | 版权不明 | 用 `pretty_midi` 手写 3 首简单旋律的 NoteTrack（代码即证明），并在报告说明 |
| 变速后判定错乱 | 变速档位切换后 Miss 暴涨 | `NoteTrack.ts` 与判定窗口同步乘 `1/rate`，加单元测试锁死 |

---

## 10. W2–W3 任务清单（角色 C）

- [x] 建 venv（`~/.venvs/vp-audio`，FAT32 盘上不能建），已装 sounddevice/numpy/mido/soundfile
- [ ] `clock.py`：AudioClock + 单元测试（喂 1000 帧，断言 `now()` 精度）
- [ ] `synth.py`：加载 12 音 × 2 层，复音混音，`play(key_id, velocity)`
- [ ] **最小可听闭环**：跑一个 60 BPM 节拍器 30 s，用麦克风回录，测抖动（静音流已实测：回调 sd 1.51 ms）
- [ ] `midi.py`：解析一首公有领域 MIDI，打印前 10 个 Note 的 ts
- [ ] `tempo.py`：ffmpeg 批量渲染 0.5/0.75/1.0 三档，验证音高不变（用频谱峰值对比）
- [ ] 延迟测量脚本 `scripts/measure_latency.py`：chirp + 互相关，输出表格
- [ ] 写 `docs/credits.md`（Salamander 署名）

**验收标准**：`python -m src.core.audio.demo` 能连续弹 30 s 不爆音、不卡顿，且 `clock.now()` 与 `time.monotonic()` 的漂移 < 50 ms/min。

---

## 11. 参考

- python-sounddevice 文档（latency / blocksize 语义）：https://python-sounddevice.readthedocs.io/
- PortAudio + WDM-KS 实测 1–1.5 ms（PsychoPy 论坛）：https://discourse.psychopy.org/t/low-sound-latency-with-sounddevice-module-wdm-ks-driver/912
- Salamander Grand Piano（CC-BY-3.0）：https://sfzinstruments.github.io/pianos/salamander
- librosa `time_stretch`：https://librosa.org/doc/latest/generated/librosa.effects.time_stretch.html
- MLB/MLS 往返延迟测量（+18 dB 判据）：https://hal.science/hal-05154354v2
- mido 文档（tick2second / tempo）：https://mido.readthedocs.io/
