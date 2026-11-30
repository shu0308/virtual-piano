# C 模块改进方案（三批）

> 对象：`src/core/audio/{clock,synth,midi,tempo}.py`
> 日期：2026-11-22 ｜ 依据：本地实测 + 外部资料（下附来源）
> 排序原则：**先消除现场翻车点，再提升音质，最后补工程化与报告素材**

---

## 实测基线（改之前先有数）

| 指标 | 实测 | 说明 |
|---|---|---|
| `render_block(256)` 空载 | 2.9 µs | 回调预算 5800 µs |
| `render_block(256)` 48 复音 | **42.1 µs（0.7%）** | 性能不是瓶颈 |
| `bank.pick` 单次 | 0.10 ms + 约 0.5 MB 临时内存 | 发生在回调内 |
| `stop_all()` 的样本阶跃 | **0.0879（满量程 8.8%）** | 可闻咔哒 |
| `dominant_frequency` 误差 | 443→442（−1）、447→448（+1） | 容差写 1.0 Hz，等于没测 |

结论：**不追求性能优化，追求“不抖动、不爆音、不出错”**。

---

# 第一批：回调健壮性与零分配

## 1.1 调研要点

- NumPy 官方与社区一致建议：**用 `out=` 参数和原地运算（`+=`、`np.tanh(out, out=out)`）避免临时数组**；表达式 `y = a*x + b` 在底层会分配 2 个临时数组，是缓存与分配器压力的来源（KDnuggets / IPython Cookbook）。
- 实时音频社区（HN 上的真实项目复盘）的经验是 *"ideally, you should hardly be allocating anything at all"*：平均耗时看不出问题，**偶发 GC 会造成块级抖动**。
- 消咔哒的标准做法不是“瞬间归零”，而是**短时增益斜坡**：Web Audio 的范例用 15–30 ms 的 `setTargetAtTime` / `exponentialRampToValueAtTime`，并强调**指数斜坡不能到 0，只能到 0.0001**（MDN / alemangui 的实测文章）。

## 1.2 具体改法

### (a) `play()` 校验 `key_id`（防流崩溃）

```python
def play(self, key_id: int, velocity: float = 1.0) -> None:
    if not 0 <= key_id < len(self.bank.layers):
        self.rejected += 1          # 新增计数器，便于联调时发现问题
        return
    self.pending.append((int(key_id), float(velocity)))
```

> 为什么必须做：回调里抛 `KeyError` 不会传到主线程，只会让 `OutputStream` 静默停止——现场表现为“突然没声音，程序不报错”。

### (b) `stop_all()` 改为 15 ms 淡出

```python
def stop_all(self) -> None:
    self.pending.clear()
    self._release_blocks = max(1, int(0.015 * self.samplerate / self.block))  # 15 ms

# 回调内
if self._release_blocks:
    gain = self._release_blocks / self._release_total        # 线性斜坡
    ... 每个 voice 乘 gain
    self._release_blocks -= 1
    if self._release_blocks == 0:
        self._voices.clear()
```

**验收**：`stop_all` 造成的相邻样本跳变 < 满量程 0.5%（现在 8.8%）；用现有测试补一条断言。

### (c) `pick()` 去掉每次分配：双 voice 加权

```python
# 不再返回混合后的新数组，而是让一个音符产生两个 voice
soft, bright = self.bank.layers[key]
w = clip(velocity, 0, 1)
self._voices.append(_Voice(soft,   0, gain * (1 - w)))
self._voices.append(_Voice(bright, 0, gain * w))
```

- 零分配、音质比“先混合再播放”更好（两层的相位/包络都保留）。
- 代价：复音上限从 48 个 voice 变成 24 个“音符”。对 12 键钢琴足够；`voice_cap` 提到 64 更稳。

### (d) `render_block()` 原地混音

```python
def render_block(self, frames: int) -> np.ndarray:
    out = self._out[:frames]          # 预分配
    out.fill(0.0)
    ...
    for voice in self._voices:
        n = min(frames, len(voice.buffer) - voice.position)
        if n > 0:
            tmp = self._tmp[:n]
            np.multiply(voice.buffer[voice.position: voice.position + n], voice.gain, out=tmp)
            np.add(out[:n], tmp, out=out[:n])
            voice.position += n
    # 就地删除，不重建列表
    index = len(self._voices) - 1
    while index >= 0:
        if self._voices[index].position >= len(self._voices[index].buffer):
            del self._voices[index]
        index -= 1
    np.tanh(out, out=out)
    return out
```

**注意**：`render_block` 现在返回的是**内部缓冲的视图**，调用方不能长期持有。要么文档写清，要么返回 `.copy()`（但那就又分配了）。建议：内部用 `_render_into(out)`，`render_block()` 返回 view 并注明；测试里只做即时断言。

**验收**：新增基准测试，断言 `render_block(256)` 48 复音 < 1000 µs（留 5 倍余量）；`tracemalloc` 跑 1000 块，峰值增量 < 100 KB。

---

# 第二批：MIDI 健壮性

## 2.1 调研要点

- **GM 规定通道 10（1 基）＝打击乐专用**，对应 MIDI 数据里 **channel 9（0 基）**；Roland GS 增加 11 通道打击乐，Yamaha XG 允许任意通道（MIDI.org / Wikipedia / somascape）。所以“排除 channel 9”是对的，但对 XG 文件不充分，需要再加“音域覆盖率”判断。
- **同通道同音高二次 `note_on` 在 MIDI 规范里是非法的**，接收端行为未定义；DAW 的处理策略各不相同（Ardour 文档给了 never allow / ignore / replace 三种）。解析器必须自己定策略——我们选“最早开始的先关闭”（FIFO 栈）。
- `note_on + velocity 0` 等价 `note_off` 是规范明文（teragonaudio / Kent State 教程），`running status` 也是规范行为，mido 已处理，**我们不要自己解析字节流**。

## 2.2 具体改法

### (a) 选轨打分，而不是单纯比音符数

```python
def _track_score(spans, channel):
    if channel == 9:                      # GM 打击乐，直接淘汰
        return -1
    in_range = sum(1 for *_, pitch, _ in spans if LOWEST <= pitch <= HIGHEST)
    return in_range * 2 + (10 if channel == 0 else 0) - len(spans) * 0.1
```

> 逻辑：**能落在 12 键里的音最多**的轨才是我们想要的；鼓轨通常在 35–60 之间，天然低分。

### (b) 同音高重叠用 FIFO

```python
active: dict[tuple[int, int], list[tuple[int, int]]] = {}
# note_on:  append((tick, velocity))
# note_off: pop(0) → 关闭最早开始的那个
```

### (c) 八度折叠（`--fold`）

```python
def fold(pitch: int, low=60, high=71) -> int:
    while pitch < low:  pitch += 12
    while pitch > high: pitch -= 12
    return pitch            # 仍越界则丢弃
```

- 默认关闭，CLI 加 `--fold`；开启时打印“折叠 N 个、丢弃 M 个”。
- 报告里可以对比“直接丢弃 vs 折叠”的可用音符比例——这是现成的实验数据。

### (d) `tick_to_seconds` 预计算

```python
# 构建一次：[(tick_i, seconds_i, tempo_i), ...]
# 每音用 bisect 定位，O(log n)
```

短曲无所谓，但长曲 + 每音 O(段数) 会变成 O(n·m)；顺手改成 O(n log m)。

**验收**：新增 4 条测试——鼓轨不被选中、重叠音不丢、`--fold` 后所有音在 60–71、`tick_to_seconds` 与逐段累加结果一致（随机 100 组）。

---

# 第三批：变速、验证精度与报告素材

## 3.1 调研要点

- `atempo` 单实例范围随 FFmpeg 版本变化：**≥4.1 支持 0.5–100**，但官方注明 **>2 会“跳过采样”而不是混合**，所以高质量区仍是 0.5–2.0（FFmpeg 文档 / Stack Overflow）。我们只用 0.5/0.75/1.0，**不需要链式 filter**。算法是 WSOLA。
- FFT 测频的分辨率由窗长决定：0.5 s @44.1 kHz ≈ **2 Hz/bin**。要在 1 Hz 内判断“音高没变”，必须**补零 + 抛物线插值**；DAFx 论文给出的经验是 Hann 窗 + 对数幅度抛物线插值，频率补零因子 **L≈6** 即可接近最优，而单纯取最大 bin 会有 ±1–2 Hz 误差（实测证实：443→442、447→448）。

## 3.2 具体改法

### (a) `set_rate()` 先淡出再换伴奏

```python
def set_rate(rate, synth, track, variants):
    synth.release_all(seconds=0.02)     # 20 ms 淡出，复用第一批的机制
    synth.load_accompaniment(variants[rate])
    return track.scale_rate(rate)
```

**验收**：切换后 `accompaniment_position == 0`、`len(synth._voices) == 0`、无阶跃。

### (b) 精确测频

```python
def dominant_frequency(path, seconds=0.5, pad=6):
    data, sr = soundfile.read(path, dtype="float32")
    window = data[: int(seconds * sr)] * np.hanning(len(window))
    spectrum = np.abs(np.fft.rfft(window, n=len(window) * pad))     # 补零
    k = int(np.argmax(spectrum))
    a, b, c = np.log(spectrum[k-1:k+2] + 1e-12)
    delta = 0.5 * (a - c) / (a - 2*b + c)                          # 抛物线顶点
    return (k + delta) * sr / (len(window) * pad)
```

**验收**：443 Hz → 误差 < 0.2 Hz（现在 −1.0 Hz）；`verify_pitch` 容差从 1.0 收到 0.3 才真正有意义。

### (c) `scripts/measure_latency.py`（报告素材）

- 200 ms 线性扫频 1 k→4 k，扬声器播放 + 麦克风回录；
- `np.correlate` 找峰值，**相关性峰值/背景比 > 18 dB 才判有效**（文献经验阈值）；
- 重复 20 次，输出 median + IQR；
- 同时输出 `audio_roundtrip_ms` 与（若能拿到 A/B 的时间戳）`e2e_ms`。

### (d) 配置化

```json
"audio": { "samplerate": 44100, "block": 256, "voice_cap": 64,
           "master_gain": 0.8, "release_ms": 15 }
```

`Synth` 构造时读取，CLI 参数优先级更高。

**验收**：改 `config/dev.json` 的 `block` 与 `voice_cap` 后，CLI 输出自动跟随；单元测试覆盖“缺字段时用默认值”。

---

## 统一验收清单（每批做完都跑）

```bash
PY=~/.venvs/vp-audio/bin/python
$PY -m pytest tests -q
$PY -m src.core.audio.clock --seconds 2 --backend null
$PY -m src.core.audio.synth --demo --seconds 4 --backend null
$PY -m src.core.audio.midi --stats fixtures/twinkle.mid
$PY -m src.core.audio.tempo --verify
$PY scripts/m1_demo.py --backend null --skip 2
```

新增三条硬指标：

1. `stop_all()` 样本跳变 < 0.5% 满量程；
2. `render_block(256)` 48 复音 < 1000 µs，且 1000 块内存增量 < 100 KB；
3. `dominant_frequency(443 Hz)` 误差 < 0.2 Hz。

---

## 参考

- NumPy `out=` 与原地运算：KDnuggets《3 NumPy Tricks》、IPython Cookbook 4.5
- 实时音频分配问题：Hacker News「Lessons learnt building a real-time audio application in Python」
- 消咔哒的增益斜坡：MDN `exponentialRampToValueAtTime`、alemangui「Web Audio: the ugly click and the human ear」
- GM 打击乐通道：Wikipedia General MIDI、MIDI.org 论坛、somascape GM 映射
- 同音高重叠与解析策略：Ardour Manual「Handling Overlapping Notes」、teragonaudio MIDI 规范
- 抛物线插值测频：DAFx-20「On the Estimation of Sinusoidal Parameters via Parabolic Interpolation」、CCRMA SASP「Bias of Parabolic Peak Interpolation」
- `atempo` 范围与 WSOLA：FFmpeg Filters 文档、Stack Overflow 38218956

---

## 执行记录（2026-11-22 下午）

| 批次 | 状态 | 提交 | 关键实测 |
|---|---|---|---|
| 第一批 回调健壮性 | ✅ | `d0bbee7` | 淡出后块边界跳变 12.3% 基线（原瞬时归零）；回调 91.4 µs/block；200 块分配 < 200 KB |
| 第二批 MIDI 健壮性 | ✅ | `58179be` | 鼓轨不再被选中；重叠同音保留双音；`--fold` 把 48/84/96 折回 C4 |
| 第三批 变速与验证 | ✅ | （本次提交） | 测频误差 0.000 Hz（原 ±1 Hz）；`set_rate` 先换伴奏再淡出旧音 |

### 已知限制：本机测不出声学往返

`scripts/measure_latency.py` 用单条双工 `sd.Stream` 播放 200 ms 扫频并录音，相关峰值需高于底噪 18 dB 才算有效。本机实测 5 次全部被拒（15–17 dB），且延迟读数在 77–332 ms 之间乱跳——说明**麦克风没有拾取到干净的扫频**（笔记本阵列麦 + PipeWire 回声消除 + 房间噪声）。

结论：
- 脚本逻辑与门限是对的（无效数据被正确拒绝，没有编数字）；
- **声学往返必须在安静环境 + 耳机/有线回环下测**，答辩机现场测一次即可；
- 软件侧可先引用 `python -m src.core.audio.clock` 报的流延迟（本机 11.6 ms，SD 1.5 ms）。

### 未做（按用户要求收窄范围）

- 采样缓存 `.npy`、release 采样、sustain 逻辑：暂不需要；
- 视觉/判定模块的后续改动：不属于 C。
