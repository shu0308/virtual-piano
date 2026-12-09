"""把"跟着节拍器敲 8~12 下"变成这台机器该填的 ``offset_ms``。

判定器用的是 ``delta_ms = (event.ts - note.ts) * 1000 - offset_ms``
（见 :mod:`src.core.judge.rules`），也就是"音符该响的时刻"与"系统把敲击记下来
的时刻"之差，再减掉一个人工填的常数。这个常数偷懒不得，它吸收的是整条链路的
固定滞后：

* 摄像头那一侧：帧时间戳取的是"拿到这一帧"的时刻，而手指真正落下可能在这一帧
  内的任意一点（30fps 一帧 33ms，平均约半帧）；
* 判定侧的平滑滞后（One-Euro 会把下压沿拖后一两帧）。注意
  ``hold_commit_seconds`` 那种"按住多久先结算"的等待**不在**里面：摄像头线程
  用检测器给出的 ``t_down`` 把事件时刻回推到了落指那一帧；
* 声卡输出缓冲——节拍声与琴音走同一条输出流，所以"人跟着嘀声敲"时这部分
  也一并算了进去。

这些相加在不同机器上都不一样，手工填只能瞎猜，结果就是"明明敲得很准，评分却
系统性偏早或偏晚"。

本模块**不测**声卡往返延迟（那是 ``scripts/measure_latency.py`` 用 chirp +
互相关做的事，需要扬声器与麦克风，测的是"声音出去再回来"的物理时间）。它只回答
一个问题：让用户跟着嘀声敲几下，从"敲击被系统记下的时刻"与"嘀声该响的时刻"的
差里，估出这台机器该填多少。

估计方法就是节奏游戏校准的常规做法，但有两个细节决定了它到底能不能用：

1. **按最近的嘀声取残差，不按顺序配对。** 人会漏拍、多敲、手滑；一旦把第 i 下
   硬配给第 i 拍，中间漏一拍之后全错。见 :func:`nearest_residuals`。
2. **中位数定位 + MAD 剔除，不用均值和标准差。** 一个随机时刻的误触就能把均值
   拉偏十几毫秒，而均值本身不提供"这是离群点"的任何信号。见
   :func:`estimate_offset`。

``src/core/calibration.py`` 里的 ``OffsetCalibrator`` 做的是相邻但不同的事：它要
谱面音符和键号匹配（按 key 找音符），这里没有谱面，只有一串等距的嘀声，按时间
就近匹配才是可用的信息。
"""

from bisect import bisect_left
from dataclasses import dataclass
from math import isfinite
from statistics import median

# 一次对齐敲几下、隔多久：都写在模块顶部，界面与实验脚本共用同一套数。
# 8 下是"够估一个中位数、又不至于让人失去耐心"的折中（4 秒左右的仪式感）。
CLICKS = 8
# 500ms = 120 拍/分，与 ``src/core/midi.py`` 的 DEFAULT_TEMPO 一致，也是绝大多数
# 曲子最舒服的跟拍速度。
INTERVAL_MS = 500.0
# 第一声之前留一拍空拍，让人知道"要开始了"；最后一声之后再等 500ms 才收工，
# 否则"跟着最后一拍敲、但慢了一点点"的那一下会被关在门外。
LEAD_IN_MS = 500.0
TAIL_MS = 500.0

# --- 阈值：按物理意义定，不按"调出来好看"定 -------------------------------
#
# MATCH_WINDOW_MS：一次敲击离最近的嘀声超过这个距离，就判定它不是在跟这一拍。
# 取 170ms = 判定器的 GOOD 窗口（``judge/rules.py`` 的 DEFAULT_WINDOWS["GOOD"]）：
# 再远的敲击在游戏里根本不算命中，拿它当样本只会把"乱敲"读成"敲晚了"。
# 它还必须小于半个嘀声间隔（500/2 = 250ms），否则"最近的那一拍"会有歧义。
MATCH_WINDOW_MS = 170.0
# 人手对节拍的抖动、加上 30fps 一帧 33ms 的量化，再稳也稳不过 10ms。
# MAD 低于这个数时说明样本几乎完全一样，直接拿它当离群阈值会把所有样本都判成离群。
SPREAD_FLOOR_MS = 10.0
# 离群判定取 3σ，σ 由 MAD 换算（``MAD * 1.4826`` 是高斯下的一致估计）。
# 3σ 对高斯只丢 0.3% 的真样本，而对"抖 40ms + 误触在 150ms 外"这种明显不该在的
# 样本是 3 倍以上，两边都留得住余量。
OUTLIER_SIGMA_K = 3.0
MAD_TO_SIGMA = 1.4826
# 注意 spread 是**样本** MAD：只有 8 下时它系统性偏小（实测 0.88σ，n=12 时 0.93σ，
# 见 ``_output/latency_study.json`` 的 spread_calibration），所以下面两档换算成
# 真实抖动约为 28ms / 62ms——阈值是按这个换算定的，别拿 25/55 去和 σ 直接比。
# 可信度分档看的就是它（spread）：
# - ≤25ms（≈σ28ms）：n=8 时中位数的标准误约 11ms，只有 PERFECT 窗口（60ms）的
#   六分之一，对齐之后不会再"整体偏一个档次"；
# - ≤55ms（≈σ62ms）：标准误约 24ms，仍在 PERFECT 窗口一半以内，值得应用；
# - 更大：已经接近两帧（66ms）的量级，说不清是在补偿还是引入新偏差，宁可不出数字。
HIGH_SPREAD_MS = 25.0
OK_SPREAD_MS = 55.0
# 少于 6 下时中位数的标准误太大（n=5、σ=40ms 时约 18ms），而且分不清"敲错拍"
# 与"系统偏了"，所以默认至少要 6 下有效样本才给数字。
MIN_TAPS = 6

LOW, OK, HIGH = "low", "ok", "high"


@dataclass(frozen=True)
class OffsetEstimate:
    """一次对齐的结论。

    ``offset_ms is None`` 表示"这个数字不可用"：要么有效样本不够，要么抖动太大。
    调用方**必须**在这种情况下保持原有偏移不变——拿一个没有把握的数字去覆盖
    用户手里的值，比不校准更糟。
    """

    offset_ms: float | None
    n_used: int
    n_rejected: int
    spread_ms: float | None
    confidence: str
    reason: str = ""

    @property
    def usable(self) -> bool:
        """是否给出了可用的数字（``confidence`` 为 "low" 时恒为 False）。"""
        return self.offset_ms is not None and self.confidence in (OK, HIGH)


def _finite(values) -> list[float]:
    """只留下真正能参与计算的数：NaN/inf 与非数值一律跳过。

    这些数来自时钟和界面，出一次 NaN（时钟没起来、配置里写了字符串）就整段
    对齐失败太脆；跳过坏点比抛异常更符合"现场能继续用"的要求。
    """
    kept: list[float] = []
    for value in values:
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if isfinite(number):
            kept.append(number)
    return kept


def nearest_residuals(taps_ms, expected_ms, *, window_ms: float = MATCH_WINDOW_MS) -> list[float]:
    """每个敲击减去**最近的**那个嘀声时刻，返回毫秒残差（正值 = 系统记晚了）。

    按最近的嘀声匹配，而不是"第 i 下对第 i 拍"：漏拍、多敲、误触都会让下标错位，
    而"这一下离哪一拍最近"在任何情况下都还成立。等距时取较早的那一拍，保证
    同一组输入永远给出同一个答案。

    超出 ``window_ms`` 的敲击直接丢掉——它们不是在跟这一拍（用户敲错了 / 误触）。
    """
    events = sorted(_finite(expected_ms))
    if not events:
        return []
    residuals: list[float] = []
    for tap in _finite(taps_ms):
        index = bisect_left(events, tap)
        candidates = [events[i] for i in (index - 1, index) if 0 <= i < len(events)]
        nearest = min(candidates, key=lambda event: abs(tap - event))
        delta = tap - nearest
        if abs(delta) <= window_ms:
            residuals.append(delta)
    return residuals


def _unusable(reason: str, *, n_used: int = 0, n_rejected: int = 0) -> OffsetEstimate:
    return OffsetEstimate(None, n_used, n_rejected, None, LOW, reason)


def estimate_offset(taps_ms, expected_ms, *, min_taps: int = MIN_TAPS,
                    window_ms: float = MATCH_WINDOW_MS) -> OffsetEstimate:
    """从"敲击时刻"与"该响的时刻"两组毫秒时间戳估出系统偏移。

    返回值里的 ``offset_ms`` 正值表示**系统把敲击记晚了**，正好可以直接填进
    ``config/dev.json`` 的 ``offset_ms``（判定器会把它从 ``delta_ms`` 里减掉）。

    流程与每一步的理由：

    1. 取最近嘀声的残差（:func:`nearest_residuals`），窗口外的丢掉——那些敲击
       没有在跟拍；
    2. 用**中位数**做中心、**MAD** 做离散度，剔除 ``|残差 - 中心| > 3σ`` 的样本。
       中位数与 MAD 的崩溃点是 50%，一个随机时刻的误触动不了它；均值和标准差
       没有这个性质，一次误触就能把估计拉偏；
    3. 有效样本不足 ``min_taps`` 个，或剔除后抖动仍大于 :data:`OK_SPREAD_MS`，
       返回 ``confidence="low"`` 与中文原因，**不给数字**。
    """
    taps = _finite(taps_ms)
    events = _finite(expected_ms)
    if not events:
        return _unusable("没有节拍点：节拍器还没响过，没法对齐")
    if not taps:
        return _unusable(f"没收到敲击：请跟着嘀声敲 {min_taps} 下以上")
    residuals = nearest_residuals(taps, events, window_ms=window_ms)
    if not residuals:
        return _unusable(
            f"没有一下敲在嘀声附近（{window_ms:.0f}ms 内），请跟着嘀声敲",
            n_rejected=len(taps) - len(residuals))
    center = median(residuals)
    # 用 MAD 换算出的 σ 做阈值；样本几乎一样时退回 SPREAD_FLOOR_MS，
    # 否则 σ=0 会把"差异恰好为 0"以外的样本全部判成离群。
    sigma = max(median(abs(value - center) for value in residuals) * MAD_TO_SIGMA,
                SPREAD_FLOOR_MS)
    kept = [value for value in residuals if abs(value - center) <= OUTLIER_SIGMA_K * sigma]
    n_rejected = len(taps) - len(kept)
    if len(kept) < min_taps:
        usable = len(kept)
        return _unusable(
            f"只对上 {usable} 下（至少 {min_taps} 下），请再敲一轮，每下都跟着嘀声",
            n_used=usable, n_rejected=n_rejected)
    offset = median(kept)
    spread = median(abs(value - offset) for value in kept) * MAD_TO_SIGMA
    if spread > OK_SPREAD_MS:
        return OffsetEstimate(
            None, len(kept), n_rejected, spread, LOW,
            f"抖动 {spread:.0f}ms 太大（需 <{OK_SPREAD_MS:.0f}ms），请放稳手、每下都敲在嘀声上")
    confidence = HIGH if spread <= HIGH_SPREAD_MS else OK
    return OffsetEstimate(offset, len(kept), n_rejected, spread, confidence)


def format_estimate(estimate: OffsetEstimate, *, current_ms: float = 0.0,
                    saved: bool = True) -> tuple[str, ...]:
    """把估计结果压成界面上的两行中文（每行 ≤28 字，放得进 684px 的状态带）。

    两行的分工固定：第一行说结果，第二行说"接下来怎么办"——成功时说明这个值
    已经存进用户设置（`saved=False` 时明说这次没存下来），失败时明说原偏移
    没被动过（否则用户会以为已经改了）。
    """
    if estimate.offset_ms is None:
        return (estimate.reason, f"偏移未改动，仍为 {current_ms:+.0f}ms")
    grade = "可信" if estimate.confidence == HIGH else "勉强可用"
    first = (f"已对齐 {estimate.offset_ms:+.0f}ms"
             f"（{estimate.n_used} 下，抖动 {estimate.spread_ms:.0f}ms，{grade}）")
    return (first, "已保存，下次启动仍生效" if saved else "本次有效；没能存进 config/user.json")


class BeatAlignment:
    """一次"跟着嘀声敲"的对齐过程：排嘀声、收敲击、给结论。

    时间**不由这个类自己读时钟**，而是由调用方每帧推进
    （:meth:`advance`）。这样界面帧循环就是唯一的节拍来源，真机上不需要另起
    线程，测试里给个假时钟就能完整跑一遍。

    :meth:`advance` 记录的是**实际发声时刻**（调用方传进来的 now），不是标称网格
    时刻（``anchor + k * interval``）。原因是节拍声只能在帧边界上发出去（界面 24ms
    一帧），用标称时刻当基准，就会把这 ≤1 帧的量化误差算成"用户敲早了"；而用户
    反应的是实际听到的那一声，所以按实际发声时刻对齐才是量的同一件事。
    """

    def __init__(self, now_ms: float, *, clicks: int = CLICKS,
                 interval_ms: float = INTERVAL_MS, lead_in_ms: float = LEAD_IN_MS,
                 tail_ms: float = TAIL_MS, window_ms: float = MATCH_WINDOW_MS) -> None:
        self.clicks = int(clicks)
        self.interval_ms = float(interval_ms)
        self.tail_ms = float(tail_ms)
        self.window_ms = float(window_ms)
        self.anchor_ms = float(now_ms) + float(lead_in_ms)
        self.expected_ms: list[float] = []
        self.taps_ms: list[float] = []
        self.now_ms = float(now_ms)
        self._next = 0

    # -- 时间轴 -----------------------------------------------------------
    def click_at(self, index: int) -> float:
        """第 index 声的标称时刻（只在排期时用；记下来的仍是实际发声时刻）。"""
        return self.anchor_ms + index * self.interval_ms

    @property
    def finish_at_ms(self) -> float:
        """收工时刻：最后一声嘀 + TAIL_MS，之后不再收敲击。"""
        return self.click_at(self.clicks - 1) + self.tail_ms

    @property
    def done(self) -> bool:
        """嘀声都放完了、收尾时间也过了，可以出结论了。"""
        return self._next >= self.clicks and self.now_ms >= self.finish_at_ms

    def remaining_s(self, now_ms: float | None = None) -> float:
        """还要等多久（秒），给界面上的倒计时用。"""
        now = self.now_ms if now_ms is None else float(now_ms)
        return max(0.0, (self.finish_at_ms - now) / 1000.0)

    def advance(self, now_ms: float) -> list[float]:
        """推进到 ``now_ms``，返回这一帧该响的嘀声时刻（并记进 ``expected_ms``）。"""
        self.now_ms = float(now_ms)
        fired: list[float] = []
        while self._next < self.clicks and self.click_at(self._next) <= self.now_ms:
            self._next += 1
            self.expected_ms.append(self.now_ms)
            fired.append(self.now_ms)
        return fired

    # -- 敲击 -------------------------------------------------------------
    def collect(self, tap_ms: float) -> bool:
        """收一个敲击时刻；落在 [第一声 - 窗宽, 收工时刻] 之外的不算。

        早于第一声的敲击仍可能属于第一拍（人会抢拍），所以要往前留一个窗宽。
        第一声还没响时用**排期时刻** ``click_at(0)`` 当下界：不能因为
        ``expected_ms`` 还空着就把抢拍整批丢掉——那正是"往前留一个窗宽"要照顾的情形。
        """
        try:
            value = float(tap_ms)
        except (TypeError, ValueError):
            return False
        if not isfinite(value):
            return False
        first = self.expected_ms[0] if self.expected_ms else self.click_at(0)
        if value < first - self.window_ms or value > self.finish_at_ms:
            return False
        self.taps_ms.append(value)
        return True

    def estimate(self, *, min_taps: int = MIN_TAPS) -> OffsetEstimate:
        """出结论。没嘀过一声时按"没有节拍点"处理。"""
        return estimate_offset(self.taps_ms, self.expected_ms,
                               min_taps=min_taps, window_ms=self.window_ms)
