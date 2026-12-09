# C 模块设计说明（音频与曲谱）

> 模块：`src/core/audio/` ｜ 角色 C ｜ 更新：2026-11-22
> 配套：`docs/调研_C_音频与曲谱.md`（选型依据）、`docs/C改进方案.md`（三批改进与执行记录）
> 用途：可直接改写为实验报告的"系统设计"与"实验与分析"两章

---

## 1. 职责边界

| 交付物 | 文件 | 对外能力 |
|---|---|---|
| 音频时钟 | `clock.py` | `AudioClock.now()` —— 全系统唯一时间源 |
| 采样合成 | `synth.py` | `play(key_id, velocity)`、`stop_all()`、`load_accompaniment()` |
| 曲谱解析 | `midi.py` | `load(path, fold, melody) -> NoteTrack` |
| 变速 | `tempo.py` | `render_variants()`、`set_rate()` |
| 素材管线 | `scripts/render_chart.py`、`scripts/fetch_samples.py`、`scripts/fetch_charts.py` | 离线渲染伴奏、下载 CC0 采样、下载公有领域曲谱 |

**不属于 C**：摄像头、MediaPipe、敲击判定、渲染 UI。C 只消费 `TapEvent`，只生产声音与时间。

---

## 2. 架构：一条流、一个时钟

```
玩家敲击 ──▶ TapEvent.ts ─────────────┐
                                      ├──▶ 判定（与 NoteTrack.ts 比较）
曲谱 NoteTrack ───────────────────────┘

音频回调线程：clock.tick(frames) ──▶ 混音 ──▶ 声卡
                    │
                    └──▶ now() 供全系统读
```

三条不可违反的约束：

1. **只有一条 `OutputStream`**。伴奏与击打音混进同一条流；两条流就有两个时钟，判定必然错位。
2. **回调里不分配、不加锁、不打印、不读盘**。所有采样在启动时解码进内存，`play()` 只往 `deque` 里追加。
3. **所有时间戳来自 `clock.now()`**。禁止 `time.time()`——帧率抖动会直接变成判定抖动。

---

## 3. 关键设计决策与取舍

### 3.1 音频后端：sounddevice（PortAudio）

| 方案 | 实测/已知延迟 | 结论 |
|---|---|---|
| sounddevice + `blocksize=256` + `latency="low"` | **11.6 ms**（本机 PipeWire） | 采用 |
| pyaudio | 同底层，API 更原始 | 不采用 |
| pygame.mixer | 社区实测 >300 ms，且有断续 | 音游不可用 |

> 网上常见的"Python 音频延迟 500 ms"多因未设 `blocksize` 或走了系统混音大缓冲，不是库本身的问题。

### 3.2 时钟：采样计数 + 首块里程碑

`now()` 只返回 `frames / samplerate`。首次回调记录 `time.monotonic()` 作为 epoch。

> **为什么要 epoch**：本机实测，音频时钟在 2 秒内比墙钟慢 **38 ms**，几乎全部来自"流启动晚于 t0"。不记首块时刻，每轮测试都会系统性偏移几十毫秒。

### 3.3 力度：一个音符两个 voice

早期实现按力度在两层采样间**混合出新数组**（每次按键约 0.5 MB 临时内存）。改为**两个 voice 分别带不同增益**同时播放：

```
gain = 0.25 + 0.75 * velocity^1.5
voice_soft.gain   = gain * (1 - velocity)
voice_bright.gain = gain * velocity
```

零分配，且两层的相位与包络都保留（听感优于先混合）。

### 3.4 停止：样本级 15 ms 淡出

直接清空 voice 会让波形从非零值瞬间归零，实测阶跃达**满量程 8.8%**，是可闻的"啪"声。

改为逐样本线性斜坡（16 ms 分块，块内 `linspace`），并在斜坡到 0 后再删除 voice：

```
停止前块边界最大跳变 0.188 → 淡出期 0.023（12.3% 基线）
```

同时用 `fading` 标记区分"该淡出的旧音"与"淡出期间新按下的音"，避免新音被误杀（评审发现的缺陷之一）。

### 3.5 混音：全原地运算

`render_block` 预分配 `_out/_tmp/_ramp`，全部使用 `np.multiply(..., out=)`、`np.add(..., out=)`、`np.tanh(out, out=)`；voice 列表用倒序 `del` 而不是列表推导重建。

- 实测 48 voice：**91.4 µs / 块**（预算 5800 µs，占 1.6%）
- 200 块累计分配 **< 200 KB**

> 性能并非瓶颈，做这件事是为了消除偶发 GC 抖动——实时音频的平均耗时说明不了问题，最坏情况才致命。

### 3.6 变速：预渲染，不做实时

`atempo` 是 WSOLA 类算法，实时运行会因 CPU 抖动产生爆音；librosa 官方定位也是离线分析。

方案：构建期用 `ffmpeg -af atempo` 渲染 0.5/0.75/1.0 三档，运行时只切文件；`NoteTrack.ts` 同步乘以 `1/rate`。

> `atempo` 单实例范围随版本变化（FFmpeg ≥4.1 支持 0.5–100），但 >2 会"跳过采样"而非混合，高质量区仍是 0.5–2.0。

### 3.7 测频：补零 + 对数幅度抛物线插值

0.5 s 窗的 FFT 分辨率约 2 Hz，直接用最大 bin 测频误差 ±1–2 Hz，而验证容差只写 1.0 Hz——等于没测。

改为 Hann 窗 + 6 倍补零 + QIFFT：

```
真实 443.0 Hz -> 估计 443.000（误差 0.000 Hz）
真实 447.0 Hz -> 估计 447.000（误差 0.000 Hz）
```

容差随之收紧到 0.3 Hz，此时"变速不改音高"才真正被验证。

### 3.8 MIDI：四个必处理的规范细节

| 细节 | 处理 |
|---|---|
| `set_tempo` 可出现在任意位置 | `TempoTable` 预计算累计秒数 + `bisect`，O(log n) |
| 首个 tempo 不在 tick 0 | 表头补 `(0, DEFAULT_TEMPO)`，避免反向外推出负数时间 |
| `note_on` 且 velocity=0 = note_off | 显式按 note_off 处理 |
| 同通道同音高二次 note_on（规范禁止但常见） | FIFO 栈，`note_off` 关最早的那个 |

另外两条产品层处理：

- **选轨打分**：GM 打击乐通道（channel 9）直接淘汰，按"能落进 C4–B4 的音数"给旋律轨打分；
- **`--fold` / `--melody`**：八度折叠把越界音拉回 12 键范围；skyline 提取只保留同一时刻的最高音，得到单声部旋律。

---

## 4. 实验数据（本机：Fedora / Intel Meteor Lake / PipeWire）

| 指标 | 数值 | 条件 |
|---|---|---|
| 音频流延迟 | **11.6 ms** | `blocksize=256`，`latency="low"` |
| 回调间隔抖动 | sd **1.51 ms**，max 11.0 ms | 静音流 3 s |
| 欠载次数 | 0 | 同上 |
| 混音耗时 | **91.4 µs/块** | 48 voice，空载 2.9 µs |
| 单块内存分配 | < 1 KB | 200 块峰值 < 200 KB |
| 测频误差 | **0.000 Hz** | 440/443/447/452 Hz |
| 变速音高偏移 | < 0.1 Hz | 0.5/0.75/1.0 三档 |
| 采样库 | 24 文件 / **5.0 MB** | VCSL Steinway B，CC0 |
| 曲库 | 4 首，0 dropped | Mutopia，Public Domain |

## 5. 接口契约（对其他模块）

| 调用 | 语义 |
|---|---|
| `clock.now() -> float` | 秒，单调递增，流启动为 0 |
| `synth.play(key_id, velocity)` | 线程安全；越界 key 丢弃并计入 `rejected` |
| `synth.stop_all()` | 15 ms 淡出，不打断新音 |
| `midi.load(path, fold=False, melody=False)` | 返回秒制 `NoteTrack` |
| `tempo.set_rate(rate, synth, track, variants)` | 换伴奏 + 返回缩放后的曲谱 |

**禁止**：`time.time()` 做时间戳；另开第二条音频流；在回调里做 IO。

---

## 6. 已知限制

1. **声学往返延迟无法在本机测量**：笔记本阵列麦 + PipeWire 回声消除下，扫频相关性不足 18 dB，5 次全部被门限拒绝（延迟读数 77–332 ms 乱跳）。脚本逻辑正确、无效数据被拒绝；需要在安静环境 + 耳机/有线回环下重测。
2. **采样为小三度录制**：VCSL 每八度只有 6 个录制音，其余 6 个半音由最近音重采样得到（最大移调 1 个半音），极高音区可能有轻微音色差异。
3. **12 键限制**：曲谱需 `--fold` + `--melody` 才适合单音演奏，和弦伴奏被丢弃。

---

## 7. 可复现命令

```bash
PY=~/.venvs/vp-audio/bin/python

$PY -m pytest tests -q                                  # 77 项测试
$PY -m src.core.audio.clock --seconds 3                 # 时钟自测
$PY -m src.core.audio.tempo --verify                    # 变速与音高验证
$PY scripts/render_chart.py --fold --melody --rates 0.5,0.75,1.0
$PY scripts/m1_demo.py --backend null --fold --melody
$PY scripts/m1_demo.py --backend sounddevice --fold --melody --rate 0.75
$PY scripts/m1_demo.py --backend sounddevice --fold --melody --rate 0.5 --loop-start 0 --loop-end 4
```
