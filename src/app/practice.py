"""Self-paced score reading and rhythm feedback."""

from dataclasses import dataclass
from math import cos, exp, pi, sin, sqrt
from statistics import median

import cv2
import numpy as np

from src.app.render import (
    APP_BACKGROUND, DIVIDER, HOVER, MUTED, SURFACE, TAP, WHITE, blend, put_text, text_width,
)
from src.core.types import TapEvent

SCORE_TOP = 119
SCORE_HEIGHT = 156
# 乐谱格：9 列 × 2 行填满成绩带。内置 8 首最多 17 个音（两行就画得下），
# 而 MIDI 曲目有 66~107 个音——超过一页的走**滚动窗口**（见 `score_view`），
# 所以内置曲目的格子位置与改动前逐位一致。
SCORE_COLUMNS = 9
SCORE_ROWS = 2
SCORE_PAGE = SCORE_COLUMNS * SCORE_ROWS
# 滚动窗口里"当前待弹音左边留几个音"（第 14 轮）。3 = 刚弹过的两个音 + 当前音：
# 再少，弹错时看不出前因；再多，往后读谱的位置就没了（18 格里想提前看到更多
# 待弹音）。纯版面参数，不参与任何判定。
SCORE_LEAD = 3
# 结算表最多逐条列几行。18 是"243 + 17×31 + 8 = 742 < 784"能放下的最大行数；
# 内置曲目最多 17 个音，所以这条上限对它们不生效。超长曲目改用 26px 行距，
# 18 行 + 一行"其余未逐条列出"都还在画布里。
RESULT_ROWS = 18
RESULT_ROW_STEP = 31
RESULT_ROW_STEP_LONG = 26
# 逐音表的"值得看"次序（第 14 轮）：长曲列不全，所以先说错的。序号就是权重，
# 排序键 = (权重, 音号)——同一档里仍按音序，稳定、好回查。
# 0 未弹对 / 1 已跳过 / 2 未完成 / 3 重试后弹对 / 4 一次弹对。
RESULT_WRONG = 0
RESULT_SKIPPED = 1
RESULT_UNPLAYED = 2
RESULT_RETRIED = 3
RESULT_CLEAN = 4
# 结算页右上那句"最好成绩 / 第几次练习"的字号（第 29 轮）：与节拍摘要同一档 .62，
# 一档字号只表达一层次要信息。行宽约 269px（"最好成绩 107/107 · 第 12 次练习"），
# 与左边"得分/正确率"（最宽 346px）之间还剩 69px，两者互不相压。
RESULT_HISTORY_SIZE = .62
GREEN = (150, 218, 137)
RED = (117, 131, 246)
SCORE_EFFECT_SECONDS = .62
SCORE_ROLL_SECONDS = .25
SCORE_SPRING_STIFFNESS = 300
SCORE_SPRING_DAMPING = 10
SCORE_PARTICLES = 8

# --- 节拍器（第 18 轮）------------------------------------------------------
# 40～200 拍/分：40 是"慢练一个音一个音掰"的下限，200 是这台琴的键位跨度上还能
# 跟上的上限（再快，30fps 的摄像头连一个音都落不下来）。步进 5：旋钮式调法的
# 常规粒度，40→200 一共 33 档，点击几次就能到目标值。
METRONOME_MIN_BPM = 40
METRONOME_MAX_BPM = 200
METRONOME_STEP_BPM = 5
METRONOME_DEFAULT_BPM = 100
# 4/4：**这只是回退值**（第 30 轮起重音周期跟着曲子走，见 `Song.beats_per_bar`）。
# 什么时候用得上它：曲子没报拍号（`None`）、报了坏数据、或者别处直接构造
# `Metronome(beats_per_bar=...)`。为什么退回 4 而不是报错——`beat % beats_per_bar`
# 撞上 0 会 ZeroDivisionError，按 `None` 比较则会让每一拍都成重音；而 4/4 是这类
# 键位练习曲的绝大多数（内置 8 首全标 4），退回去至少听感还是整齐的。
METRONOME_BEATS_PER_BAR = 4
# 拍号的合法区间（分子）。9 是真实存在的（《奇异恩典》9/8），12 = 12/8；
# 1 拍/小节也合法（= 每拍都是重音）。区间外一律当坏数据，回退 4。
BEATS_PER_BAR_MIN = 1
BEATS_PER_BAR_MAX = 12
# 一帧里最多补几拍。界面卡了一段（拖窗口、切页回来）时，攒下的拍**不补**：
# 一帧里炸出十声嘀比漏掉这十拍更糟。超了就重新起拍（见 `Metronome.advance`）。
METRONOME_MAX_CATCHUP = 2


@dataclass(frozen=True)
class Song:
    title: str
    pitches: tuple[int, ...]
    beats: tuple[float, ...]
    # 和弦成员在 pitches / beats 里的下标（第 27 轮）。MIDI 曲目里的双音被
    # **展平**成相邻的两个待弹音（见 `src/app/song_library.py`），这里记下它们的
    # 位置：界面据此标一句"和弦"，`analyze_rhythm` 据此跳过"和弦内部那一步"。
    # 内置 8 首是单音曲，此字段为空，行为一个字节都没变。
    chords: tuple[int, ...] = ()
    # 每小节几拍（第 30 轮）：节拍器按它在哪一拍落重音。MIDI 曲目用文件里
    # `time_signature` 的分子（`midi.NoteTrack.beats_per_bar`），内置 8 首在
    # `SONGS` 里显式标 4。`None` = 这首没报拍号 → 回退 4（见 `beats_per_bar_of`）。
    beats_per_bar: int | None = None


# 内置 8 首的拍号（第 30 轮）：**都标 4/4**。
#
# 为什么不从 `beats` 序列里"推"出拍号：这 8 首只存了"每个音几拍"，没有小节线。
# 想推只能看"总拍数能不能被 4 整除"或"某个 2 拍的长音像不像小节末"，两条都不成立
# ——小星星/欢乐颂/玛丽/伦敦桥的总长是 16 拍（能被 4 整除，也同时能被 8、16 整除），
# 而生日快乐 13 拍、划船歌 10.5 拍、友谊地久天长 11 拍、平安夜 24 拍（其实是 6/8 的
# 写法），没有任何一条规则能同时解释它们。既然第 18 轮就是按"每 4 拍一小节"写的、
# 听感上也对，这里就**显式标定 4**：标定值可以核对，推导出来的会随规则漂。
SONGS = (
    Song("小星星", (0, 0, 7, 7, 9, 9, 7, 5, 5, 4, 4, 2, 2, 0),
         (1, 1, 1, 1, 1, 1, 2, 1, 1, 1, 1, 1, 1, 2), beats_per_bar=4),
    Song("欢乐颂", (4, 4, 5, 7, 7, 5, 4, 2, 0, 0, 2, 4, 4, 2, 2),
         (1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1.5, .5, 2), beats_per_bar=4),
    Song("玛丽有只小羊羔", (4, 2, 0, 2, 4, 4, 4, 2, 2, 2, 4, 7, 7),
         (1, 1, 1, 1, 1, 1, 2, 1, 1, 2, 1, 1, 2), beats_per_bar=4),
    Song("生日快乐", (7, 7, 19, 16, 12, 11, 9, 17, 17, 16, 12, 14, 12),
         (.5, .5, 1, 1, 1, 1, 2, .5, .5, 1, 1, 1, 2), beats_per_bar=4),
    Song("划船歌", (12, 12, 12, 7, 7, 7, 4, 4, 4, 0, 0, 0, 7, 5, 4, 2, 0),
         (.5, .5, .5, .5, .5, .5, .5, .5, .5, .5, .5, .5, 1, .5, 1, .5, 1.5),
         beats_per_bar=4),
    Song("友谊地久天长", (7, 12, 12, 12, 16, 14, 12, 14, 16, 12),
         (1, 1.5, .5, 1, 1, 1.5, .5, 1, 1, 2), beats_per_bar=4),
    Song("伦敦桥", (12, 14, 12, 10, 9, 10, 12, 7, 9, 10, 9, 10, 12),
         (1.5, .5, 1, 1, 1, 1, 2, 1, 1, 2, 1, 1, 2), beats_per_bar=4),
    Song("平安夜", (7, 9, 7, 4, 7, 9, 7, 4, 14, 14, 11, 12, 12, 7),
         (1.5, .5, 1, 3, 1.5, .5, 1, 3, 2, 1, 3, 2, 1, 3), beats_per_bar=4),
)


def beats_per_bar_of(value, fallback: int = METRONOME_BEATS_PER_BAR) -> int:
    """每小节几拍：曲子报的拍号直接用，未知 / 坏数据退回 ``fallback``（默认 4）。

    拍号从哪来（第 30 轮）：

    * **MIDI 曲目**：``midi.NoteTrack.beats_per_bar``——文件里 ``time_signature``
      消息的分子（`_beats_per_bar` 读的）。四首实测：小步舞曲 3、绿袖子 6、
      奇异恩典 9、欢乐颂（双声部）4；
    * **内置 8 首**：在 `SONGS` 里显式标 4（理由见那一块的注释）。

    于是 ``None`` 只可能来自"别处构造了一个没标拍号的 ``Song``"（旧快照、测试里的
    临时曲子、以后新增的曲源）。这时回到第 18 轮那套 4 拍一组——不让
    `beat % beats_per_bar` 撞上 0，也不让每一拍都成重音。越界（<1 / >12）
    与坏数据同等对待：一个"240 拍/小节"的曲子只可能是读错了。
    """
    try:
        number = int(round(float(value)))
    except (TypeError, ValueError):
        return int(fallback)
    return number if BEATS_PER_BAR_MIN <= number <= BEATS_PER_BAR_MAX else int(fallback)


def clamp_bpm(value) -> int:
    """把任意输入夹到 40～200，非数值退回默认值（配置读入与界面调档共用）。"""
    try:
        number = int(round(float(value)))
    except (TypeError, ValueError):
        return METRONOME_DEFAULT_BPM
    return min(max(number, METRONOME_MIN_BPM), METRONOME_MAX_BPM)


@dataclass(frozen=True)
class Beat:
    """一声嘀。"""

    index: int      # 本次启动以来的第几拍（0 起，重音看它对小节取模）
    accent: bool    # 是否小节第一拍
    at: float       # **实际**发声时刻（帧时刻，秒），不是标称网格时刻


@dataclass
class Metronome:
    """按界面帧推进的节拍器：不读时钟、不排线程、不在音频线程里排计划。

    做法与理由跟 ``src/core/latency.py`` 的 ``BeatAlignment`` 完全一致：

    * 标称网格是精确的 ``anchor + k * interval``，发声发生在**第一个越过它的帧
      边界**上。所以每一声最多晚一帧（24ms，≤1 帧量化），但**不会累积漂移**——
      某一声晚了，后面的拍仍然落在自己的标称时刻上；
    * 时间由调用方每帧交给 :meth:`advance`，界面帧循环是唯一的节拍来源。放进
      音频线程反而会多出一个时钟：声卡回调的频率与帧循环不同，两边一对不上，
      "这一拍该在哪一帧闪"和"这一拍实际什么时候响"就分成两件事了。

    默认关（``running=False``）：练习页的主语义是"跟着谱子弹"，节拍器是外加的
    参考；默认开会让每个第一次进来的人都被嘀声带着走一遍。
    """

    bpm: int = METRONOME_DEFAULT_BPM
    beats_per_bar: int = METRONOME_BEATS_PER_BAR
    running: bool = False
    beat: int = 0                       # 已发过几拍（单调递增，用来数小节）
    fired_at: float | None = None       # 上一声的实际发声时刻，界面据此闪一下
    _next_at: float = 0.0               # 下一拍的标称网格时刻

    @property
    def interval(self) -> float:
        """一拍多少秒。"""
        return 60.0 / self.bpm

    def start(self, now: float) -> None:
        """开：第一拍就在这一刻响，让人立刻听到速度。"""
        self.running = True
        self.beat = 0
        self.fired_at = None
        self._next_at = float(now)

    def stop(self) -> None:
        self.running = False
        self.fired_at = None

    def set_bpm(self, bpm: int, now: float) -> int:
        """改速度：夹到 40～200，并从"这一刻 + 新间隔"重新排下一拍。

        不重排也可以（下一拍仍按旧间隔到点），但那样调档之后要等满一个旧的
        间隔才听得出变化；旋钮式节拍器都是"拨完就按新速度走"。
        """
        self.bpm = clamp_bpm(bpm)
        if self.running:
            self._next_at = float(now) + self.interval
        return self.bpm

    def set_beats_per_bar(self, value) -> int:
        """换曲：把重音周期换成这首的拍号（第 30 轮），返回生效的每小节拍数。

        周期一变就**从小节头重数**（``beat = 0``）：``beat`` 是"本次启动以来第几拍"，
        换周期之后再拿它取模，相位就没有意义了——4/4 弹到第 7 拍再切 3/4，
        ``7 % 3 = 1`` 会让新曲子的第一小节只剩两拍。重数还有个好听处：换曲后的
        第一声一定是重音，一耳朵就能听出"新的一小节从这里开始"。

        速度（``bpm``）与开关（``running``）都不动：换曲不该顺手把节拍器关掉。
        """
        meter = beats_per_bar_of(value)
        if meter != self.beats_per_bar:
            self.beats_per_bar = meter
            self.beat = 0
        return meter

    def reanchor(self, now: float) -> None:
        """从这一刻重新起拍（不发这一拍）：不在练习页时用它，免得回来时补一串。"""
        self._next_at = float(now) + self.interval

    def advance(self, now: float) -> list[Beat]:
        """推进到 ``now``，返回这一帧该响的拍（可能 0 声，最多 ``METRONOME_MAX_CATCHUP``）。"""
        if not self.running:
            return []
        interval = self.interval
        if now - self._next_at > METRONOME_MAX_CATCHUP * interval:
            # 界面卡了一段（拖窗口、切页、主线程被别的活占住）：这段里的拍丢掉，
            # 从这一帧重新起拍。补发只会得到一串挤在同一帧里的嘀声。
            self._next_at = float(now)
        fired = []
        while self._next_at <= now:
            fired.append(Beat(self.beat, self.beat % self.beats_per_bar == 0, float(now)))
            self.beat += 1
            self._next_at += interval
        if fired:
            self.fired_at = float(now)
        return fired

    def pulse(self, now: float) -> float:
        """这一拍还剩多少"亮度"（1=刚响，0=已经过去了一整拍），给界面上的点用。"""
        if not self.running or self.fired_at is None:
            return 0.0
        return min(1.0, max(0.0, 1.0 - (float(now) - self.fired_at) / self.interval))


@dataclass
class Attempt:
    correct_at: float | None = None
    wrong_count: int = 0
    skipped: bool = False


@dataclass(frozen=True)
class Rhythm:
    seconds_per_beat: float | None
    directions: dict[int, str]
    reliable: bool


class PracticeRound:
    def __init__(self, song: Song):
        self.song = song
        self.restart()

    @property
    def beats_per_bar(self) -> int:
        """这一首每小节几拍（第 30 轮）：节拍器的重音周期就取这里。

        曲子的拍号优先（MIDI 从文件读、内置 8 首标 4），没报拍号就退回 4
        ——回退理由写在 `beats_per_bar_of` 里。
        """
        return beats_per_bar_of(self.song.beats_per_bar)

    def restart(self) -> None:
        self.attempts = [Attempt() for _ in self.song.pitches]
        self.index = 0
        self.score = 0
        self.finished = False
        self.feedback = ""
        # A-B 循环（第 18 轮）：A/B 都是"当前待弹音的下标"，None = 没设。
        # `restart()` 是"重开这一局"，所以连 A/B 一起清掉——留着上一轮的区间
        # 会让人以为新的一局一开始就只练那一小段。
        self.loop_a: int | None = None
        self.loop_b: int | None = None
        self.looping = False
        self.loop_count = 0        # 已经回到 A 几次（不重置 score，靠它说明涨分来源）
        # 这一局是否已经算过一次成绩（第 29 轮）。重开一局就归零，所以"再弹一次"
        # 会记成下一次练习，而"同一局被两条路径同时判结束"只记一次。
        self.settled = False

    def claim_settlement(self) -> bool:
        """这一局是否由**本次调用**结算：第一次返回 True，之后一律 False。

        "同一局只记一次"的事实属于这一局，所以判据挂在这里；真正写盘在调用方
        （`GameView.settle_practice`）——本模块不碰设置文件，也不需要知道它存在。
        """
        if self.settled:
            return False
        self.settled = True
        return True

    def tap(self, event: TapEvent) -> None:
        if self.finished:
            return
        attempt = self.attempts[self.index]
        if event.key_id == self.song.pitches[self.index]:
            attempt.correct_at = event.ts
            self.score += 1
            self.feedback = "正确  +1"
            self.advance()
        else:
            attempt.wrong_count += 1
            self.feedback = "音符不对，请重试"

    def skip(self) -> None:
        if not self.finished:
            self.attempts[self.index].skipped = True
            self.feedback = "已跳过"
            self.advance()

    def advance(self) -> None:
        """进到下一个待弹音。

        不开循环时与第 17 轮逐位一致（``index += 1``，走到末尾就 ``finished``）。
        开了循环、且 B 已设：越过 B 的下一次推进回到 A，**不动** attempts / score，
        只把 ``loop_count`` 加一——练琴的人要的是"A 到 B 反复弹"，不是每一圈重新
        计分；但分数一直涨也需要一个说明它为什么会涨过总音数的东西。
        """
        self.index += 1
        if self.looping and self.loop_b is not None and self.index > self.loop_b:
            self.index = self.loop_a or 0
            self.loop_count += 1
            return
        if self.index >= len(self.song.pitches):
            self.finished = True

    def finish(self) -> None:
        self.finished = True

    # -- A-B 循环 ---------------------------------------------------------
    def loop_range(self) -> tuple[int, int] | None:
        """当前的循环区间 ``(a, b)``；B 没设时返回 ``None``（循环无效）。"""
        if self.loop_b is None:
            return None
        return (self.loop_a or 0, self.loop_b)

    def set_loop_a(self) -> str:
        """把 A 设在当前待弹音上，返回一行给界面看的中文说明。"""
        last = len(self.song.pitches) - 1
        self.loop_a = min(max(self.index, 0), last)
        if self.loop_b is not None and self.loop_b < self.loop_a:
            # A 越过 B：区间会失效，把 B 顶到 A（只剩这一个音）而不是拒绝这次点击。
            self.loop_b = self.loop_a
            return f"A 设在第 {self.loop_a + 1} 音（B 一并夹到第 {self.loop_b + 1} 音）"
        return f"A 设在第 {self.loop_a + 1} 音"

    def set_loop_b(self) -> str:
        """把 B 设在当前待弹音上；B 小于 A 时夹到 A 并说明。"""
        last = len(self.song.pitches) - 1
        floor = self.loop_a or 0
        wanted = min(max(self.index, 0), last)
        if wanted < floor:
            self.loop_b = floor
            return f"B 夹到第 {floor + 1} 音（B 不能小于 A）"
        self.loop_b = wanted
        return f"B 设在第 {self.loop_b + 1} 音"

    def toggle_loop(self) -> str:
        """开关循环，返回一行说明。B 没设时不开（并说清为什么）。"""
        if self.looping:
            self.looping = False
            return "循环关闭"
        span = self.loop_range()
        if span is None:
            return "先点「设 B」，循环才有终点"
        first, last = span
        if not first <= self.index <= last:
            # 人在区间外（比如已经弹过 B 才想起开循环）：直接挪回 A。
            self.index = first
        self.looping = True
        return f"循环第 {first + 1}~{last + 1} 音"

    def loop_note(self) -> str:
        """成绩带标题行上那句循环说明；没开循环时是空串。"""
        span = self.loop_range()
        if not self.looping or span is None:
            return ""
        return f"循环第 {span[0] + 1}~{span[1] + 1} 音 · 第 {self.loop_count + 1} 轮"

    def rhythm(self) -> Rhythm:
        return analyze_rhythm(self.song, self.attempts)


def analyze_rhythm(song: Song, attempts: list[Attempt]) -> Rhythm:
    intervals = []
    chords = set(song.chords)
    for index, (first, second) in enumerate(zip(attempts, attempts[1:])):
        if index in chords or index + 1 in chords:
            # 展平后的和弦内部（同一时刻的两音要用两根手指先后按下）：这两步
            # 不是"先后"关系，拿它算速度只会把每个和弦都记成"偏快"。
            # 内置 8 首没有和弦，这条分支不会触发，行为与第 26 轮一致。
            continue
        if (first.correct_at is None or second.correct_at is None
                or first.wrong_count or second.wrong_count):
            continue
        elapsed = second.correct_at - first.correct_at
        if elapsed > 0:
            intervals.append((index, elapsed, song.beats[index]))
    if len(intervals) < 3:
        return Rhythm(None, {}, False)
    beat_duration = median(elapsed / beats for _, elapsed, beats in intervals)
    directions = {}
    for index, elapsed, beats in intervals:
        expected = beat_duration * beats
        margin = max(.09, expected * .22)
        if elapsed < expected - margin:
            directions[index] = "偏快"
        elif elapsed > expected + margin:
            directions[index] = "偏慢"
        else:
            directions[index] = "稳定"
    return Rhythm(beat_duration, directions, True)


def score_icon_scale(elapsed: float) -> float:
    decay = SCORE_SPRING_DAMPING / 2
    frequency = sqrt(SCORE_SPRING_STIFFNESS - decay * decay)
    phase = frequency * elapsed
    return 1 + .3 * exp(-decay * elapsed) * (cos(phase) + decay / frequency * sin(phase))


def draw_score_counter(frame, right, score, total, age):
    x, y = right - 166, 64
    cv2.rectangle(frame, (x, y - 25), (right, y + 25), SURFACE, cv2.FILLED)
    cv2.rectangle(frame, (x, y - 25), (right, y + 25), DIVIDER, 1)
    icon_x = x + 26
    scale, roll = 1.0, 1.0
    if age is not None and age < SCORE_EFFECT_SECONDS:
        scale = score_icon_scale(age)
        roll = 1 - (1 - min(age / SCORE_ROLL_SECONDS, 1)) ** 3
        spread = 1 - (1 - age / SCORE_EFFECT_SECONDS) ** 2
        color = blend(APP_BACKGROUND, TAP, 1 - age / SCORE_EFFECT_SECONDS)
        radius = 21 + 36 * spread
        for index in range(SCORE_PARTICLES):
            angle = index * 2 * pi / SCORE_PARTICLES
            point = (round(icon_x + radius * cos(angle)), round(y + radius * sin(angle)))
            cv2.circle(frame, point, max(1, round(3 - 2 * spread)), color, cv2.FILLED, cv2.LINE_AA)
        put_text(frame, "+1", right - 40, round(y - 33 - 19 * spread), .57, color, 2)

    cv2.circle(frame, (icon_x, y), round(12 * scale), TAP, cv2.FILLED, cv2.LINE_AA)
    sparkle = np.array([(0, -7), (2, -2), (7, 0), (2, 2),
                        (0, 7), (-2, 2), (-7, 0), (-2, -2)])
    star = np.rint(sparkle * scale + (icon_x, y)).astype(np.int32)
    cv2.fillConvexPoly(frame, star, APP_BACKGROUND, cv2.LINE_AA)
    put_text(frame, "得分", x + 49, y + 6, .55, MUTED)
    put_text(frame, f"/{total}", x + 127, y + 7, .50, MUTED)
    digits = frame[y - 15:y + 16, x + 92:x + 127]
    shift = round(29 * roll)
    if roll < 1:
        put_text(digits, str(score - 1), 0, 24 - shift, .68, WHITE, 2)
    put_text(digits, str(score), 0, 53 - shift, .68, WHITE, 2)


def practice_frame(renderer, trial, hovered_key, active_key, tap_level, shortcuts,
                   score_age=None, notice=(), history=None):
    if trial.finished and (score_age is None or score_age >= SCORE_EFFECT_SECONDS):
        return result_frame(renderer, trial, history)

    score = len(trial.song.pitches)
    # footer=False：练习页的摄像头预览紧贴键盘正下方，键盘下方的进度线/
    # 提示文字不画，避免被预览盖住；进度改由上方成绩条体现。
    frame = renderer.frame(
        trial.score, score, active_key, hovered_key, tap_level,
        mode="看谱练习", shortcuts=shortcuts, footer=False,
    )
    draw_score_counter(frame, renderer.right, trial.score, score, score_age)
    band = np.full((SCORE_HEIGHT, frame.shape[1], 3), APP_BACKGROUND, dtype=np.uint8)
    canvas = np.concatenate((frame[:SCORE_TOP], band, frame[SCORE_TOP:]), axis=0)
    put_text(canvas, trial.song.title, 28, SCORE_TOP + 28, .68, WHITE, 2)
    subtitle = "依次弹奏，按标注拍数留出间隔"
    put_text(canvas, subtitle, 28, SCORE_TOP + 51, .52, MUTED)
    cursor = score_cursor_note(len(trial.song.pitches), trial.index)
    note_x = 28 + text_width(subtitle, .52) + 14
    if cursor:
        # 游标说明紧跟副标题：这一带（x≈253~500）本来是空的，反馈文字从 520 起。
        # 长曲滚动时这一句就是"你弹到全曲的哪儿"（第 19/107 音），比"第 19~36 音"
        # 更能回答"还剩多少"。
        put_text(canvas, cursor, note_x, SCORE_TOP + 51, .46, MUTED)
    meter = getattr(trial, "beats_per_bar", None)
    if meter:
        # 拍号（第 30 轮）：接在副标题/游标说明后面，**同一行、同一个基线**——
        # 练习页顶部（标题行 + 副标题行 + 9×2 的第 181 行起的乐谱格）已经排满，
        # 再起一行就要挤乐谱格。这一句说的是"重音每几拍落一次"，正好对上
        # 节拍器的新口径；最宽的一档（107 音曲目的"第 107/107 音" 96px +
        # “· 12 拍/小节” 72px）右沿停在 435px，离反馈文字（520）还有 85px。
        label = f"· {meter} 拍/小节"
        x = note_x + text_width(cursor, .46) + 14 if cursor else note_x
        put_text(canvas, label, x, SCORE_TOP + 51, .46, MUTED)
    loop_note = trial.loop_note() if isinstance(trial, PracticeRound) else ""
    if loop_note:
        # 循环区间与第几轮挂在歌名右边：那一带（标题行 110~500px）本来是空的，
        # 反馈文字从 520px 起、对齐提示右对齐，三者互不相压。
        title_end = 28 + text_width(trial.song.title, .68, 2) + 14
        put_text(canvas, loop_note, title_end, SCORE_TOP + 28, .52, TAP)
    if notice:
        # 对齐节拍的进度/结果：右对齐占成绩带右侧两行（标题行 + 副标题行）。
        # 这两行右半边本来就是空的；此时不画练习反馈——跟节拍时弹错音是常态，
        # 一句“音符不对”挤在同一行只会让人以为对齐失败了。
        for index, (line, color) in enumerate(tuple(notice)[:2]):
            size = .46
            put_text(canvas, line, max(28, renderer.right - text_width(line, size)),
                     SCORE_TOP + 28 + index * 23, size, color)
    elif trial.feedback and trial.feedback != "正确  +1":
        color = RED if "重试" in trial.feedback else TAP
        put_text(canvas, trial.feedback, 520, SCORE_TOP + 30, .56, color)
    draw_score(canvas, renderer, trial)
    return canvas


def score_window(total: int, index: int) -> tuple[int, int]:
    """成绩带当前显示的音号区间 ``[start, stop)``：**整页对齐**的那一版。

    不超过一页（``SCORE_PAGE`` = 18）时恒为整首歌——内置 8 首全在这一档里，
    所以格子位置与第 26 轮逐位一致。超过一页才按"当前待弹音所在的页"翻页，
    整页整页地挪：半页偏移会让每个音的格子位置在弹奏过程中漂移。

    第 14 轮起界面改用 `score_view`（滚动窗口，不再整页跳）。这一版**保留**，
    两个用处：`score_view` 在短曲上直接返回它（"一页装得下"这条判据只写一次），
    以及 `tests/test_midi_songs.py` 那两条断言钉着的就是"整页对齐"这个口径
    （`(107, 18) → (18, 36)`），改它等于改旧断言。
    """
    if total <= SCORE_PAGE:
        return 0, total
    start = (min(max(index, 0), total - 1) // SCORE_PAGE) * SCORE_PAGE
    return start, min(start + SCORE_PAGE, total)


def score_view(total: int, index: int) -> tuple[int, int]:
    """成绩带实际画的音号区间 ``[start, stop)``（第 14 轮：滚动窗口）。

    * **短曲（≤ ``SCORE_PAGE``）**：直接交给 `score_window`，恒为 ``(0, total)``
      ——内置 8 首整首都画得下，格子位置与第 27 轮逐位一致；
    * **长曲**：当前待弹音停在第 ``SCORE_LEAD+1`` 格，左边留 ``SCORE_LEAD`` 个
      刚弹过的音做前因，右边剩 14 格是把谱往下读的位置。首尾自动夹住：
      第 1 音时左边界是 0，快到末尾时窗口贴住 ``total``。

    为什么不再整页跳：整页翻的时候，弹到一页的最后一个音，下一页的第一个音
    还在视野外——"当前该弹哪个"在，但"下一个该弹哪个"不在。滚动窗口每推进一个音
    只挪一格，读谱的视线不用重新找。
    """
    if total <= SCORE_PAGE:
        return score_window(total, index)
    start = min(max(int(index) - SCORE_LEAD, 0), total - SCORE_PAGE)
    return start, min(start + SCORE_PAGE, total)


def score_page_note(total: int, index: int) -> str:
    """整页翻页时标题下那行说明（整页口径；不翻页时是空串）。

    第 14 轮起界面改印游标（`score_cursor_note`），这一版保留给短曲那条判据：
    "一页装得下就不标位置"，与第 27 轮的输出（空串）逐字一致。
    """
    start, stop = score_window(total, index)
    if start == 0 and stop == total:
        return ""
    return f"第 {start + 1}~{stop} 音 / 共 {total} 音"


def score_cursor_note(total: int, index: int) -> str:
    """成绩带副标题旁那行"第 i/N 音"（长曲才有，短曲是空串）。

    短曲走进 `score_page_note`（恒为空串）：一屏就画得下整首，再标一句"第 3/14 音"
    只是噪音，而且会让内置 8 首的画面多出几个像素——第 14 轮的红线是短曲逐位不变。
    """
    if total <= SCORE_PAGE:
        return score_page_note(total, index)
    shown = min(max(int(index), 0), total - 1) + 1
    return f"第 {shown}/{total} 音"


def draw_score(canvas, renderer, trial):
    total = len(trial.song.pitches)
    start, stop = score_view(total, trial.index)
    chords = trial.song.chords
    for index in range(start, stop):
        key, beats = trial.song.pitches[index], trial.song.beats[index]
        row, col = divmod(index - start, SCORE_COLUMNS)
        x, y = 28 + col * 81, SCORE_TOP + 62 + row * 44
        attempt = trial.attempts[index]
        color = TAP if index == trial.index else GREEN if attempt.correct_at is not None else MUTED
        if index == trial.index:
            cv2.rectangle(canvas, (x - 3, y), (x + 69, y + 41), SURFACE, cv2.FILLED)
            cv2.line(canvas, (x - 3, y + 41), (x + 69, y + 41), TAP, 2)
        put_text(canvas, renderer.names[key], x + 5, y + 16, .5, color, 1)
        put_text(canvas, f"{beats:g} 拍", x + 5, y + 34, .42, color)
        if index in chords:
            # 和弦成员：音名右边标一句"和弦"，说明"这个音要和旁边那个一起按"。
            # 放在音名那一行（音名最多 3 个字符，占 x+5~x+33），放在拍数那一行
            # 会与"0.25 拍"这种四五个字符的读数重叠。
            put_text(canvas, "和弦", x + 40, y + 16, .38, HOVER)


def history_line(history, total: int) -> str:
    """结算页右上那句成绩历史；``history is None`` 时是空串（没有数据就不编）。

    口径（第 29 轮）：``history = (最好成绩, 练习次数)``，由
    ``user_settings.score_summary`` 从设置里读出来。"最好成绩"含**这一局**
    ——结算发生在进成绩表之前（`GameView.settle_practice`），所以第 N 次练习
    读到的 N 就是刚练完这一次。
    """
    if not history:
        return ""
    best, plays = history
    if plays <= 1:
        return "首次练习"
    return f"最好成绩 {best}/{total} · 第 {plays} 次练习"


def result_category(attempt: Attempt) -> int:
    """这个音属于逐音表的哪一档（与表里"弹奏结果"那一列印的中文逐条对应）。

    档位就是 `RESULT_*` 那几个常数：0 未弹对、1 已跳过、2 未完成、3 重试后弹对、
    4 一次弹对。判据与 `result_outcome` 完全同源——**排序不能和显示打架**，
    否则会出现"标着已跳过却被排进错音那一档"。
    """
    if attempt.correct_at is not None:
        return RESULT_RETRIED if attempt.wrong_count else RESULT_CLEAN
    if attempt.skipped:
        return RESULT_SKIPPED
    return RESULT_WRONG if attempt.wrong_count else RESULT_UNPLAYED


def result_outcome(attempt: Attempt) -> str:
    """逐音表"弹奏结果"那一列的字（第 27 轮的措辞，一个字都没改）。"""
    if attempt.correct_at is not None:
        return f"正确（重试 {attempt.wrong_count} 次）" if attempt.wrong_count else "正确"
    if attempt.skipped:
        return "已跳过"
    return "未弹对" if attempt.wrong_count else "未完成"


def result_rows(trial, limit: int = RESULT_ROWS) -> list[int]:
    """逐音表要列的音号（按显示顺序）。

    * **短曲（≤ ``limit``）**：``0…total-1``，音序——内置 8 首都列得全，读谱时
      "第 5 音接第 6 音"本身就是上下文，排序反而把上下文打散。与第 27 轮逐位一致；
    * **长曲**：按 `result_category` 排（错音 → 跳过 → 未完成 → 重试 → 一次对），
      同档按音号，取前 ``limit`` 个。列不全的时候，"值得再看一眼的"先出现。
    """
    total = len(trial.song.pitches)
    if total <= limit:
        return list(range(total))
    order = sorted(range(total), key=lambda i: (result_category(trial.attempts[i]), i))
    return order[:limit]


def result_note_line(trial, rows) -> str:
    """逐音表下面那行"没列出来的还有多少"；短曲全列了 → 空串（一行都不画）。

    长曲的排序把错的音顶到前面，所以没列出来的绝大多数是**弹对的**：这句话直接
    把"其中有多少是对的"写出来，免得让人以为剩下 89 个都是错的。
    """
    total = len(trial.song.pitches)
    omitted = total - len(rows)
    if omitted <= 0:
        return ""
    listed = set(rows)
    correct = sum(1 for index in range(total)
                  if index not in listed and trial.attempts[index].correct_at is not None)
    if correct == omitted:
        return f"… 错音优先；另有 {omitted} 个音都弹对了，未逐条列出（共 {total} 音）"
    return (f"… 错音优先；另有 {omitted} 个音未逐条列出"
            f"（其中 {correct} 个弹对），共 {total} 音")


def result_frame(renderer, trial, history=None):
    canvas = np.full((renderer.background.shape[0] + SCORE_HEIGHT,
                      renderer.background.shape[1], 3), APP_BACKGROUND, dtype=np.uint8)
    left = 48
    total = len(trial.song.pitches)
    rhythm = trial.rhythm()
    put_text(canvas, f"{trial.song.title} · 练习成绩", left, 65, 1.28, WHITE, serif=True)
    put_text(canvas, f"得分 {trial.score}/{total}  ·  正确率 {trial.score / total:.1%}",
             left, 108, .78, TAP, 2)
    line = history_line(history, total)
    if line:
        # 右对齐挂在"得分"那一行的右半边：那里本来是空的，字号与节拍摘要同档，
        # 不新增行、不占用逐音表的位置（版面预算见 RESULT_HISTORY_SIZE 的注释）。
        put_text(canvas, line,
                 canvas.shape[1] - left - text_width(line, RESULT_HISTORY_SIZE),
                 108, RESULT_HISTORY_SIZE, MUTED)
    if rhythm.reliable:
        bpm = 60 / rhythm.seconds_per_beat
        fast = sum(value == "偏快" for value in rhythm.directions.values())
        slow = sum(value == "偏慢" for value in rhythm.directions.values())
        summary = f"参考速度 {bpm:.0f} 拍/分 · {fast} 处偏快 · {slow} 处偏慢"
        detail = "节拍按你自己的速度比较，排除错音重试和跳过的音符。"
    else:
        summary = "节拍样本不足"
        detail = "连续弹对更多音符后，可查看偏快或偏慢的位置。"
    put_text(canvas, summary, left, 148, .62, WHITE)
    put_text(canvas, detail, left, 177, .52, MUTED)
    columns = (0, 92, 190, 310, 454)
    cv2.rectangle(canvas, (left - 12, 192), (canvas.shape[1] - left + 12, 225),
                  SURFACE, cv2.FILLED)
    for value, x in zip(("序号", "目标音", "拍数", "弹奏结果", "到下一音的间隔"), columns):
        put_text(canvas, value, left + x, 214, .53, MUTED)
    rows = result_rows(trial, RESULT_ROWS)
    step = RESULT_ROW_STEP if total <= RESULT_ROWS else RESULT_ROW_STEP_LONG
    for position, index in enumerate(rows):
        key, beats, attempt = (trial.song.pitches[index], trial.song.beats[index],
                              trial.attempts[index])
        y = 243 + position * step
        direction = rhythm.directions.get(index, "—")
        values = (str(index + 1), renderer.names[key], f"{beats:g}", result_outcome(attempt),
                  direction)
        for value, x in zip(values, columns):
            put_text(canvas, value, left + x, y, .51, TAP if value in ("偏快", "偏慢") else WHITE)
        cv2.line(canvas, (left, y + 8), (canvas.shape[1] - left, y + 8), DIVIDER, 1)
    note = result_note_line(trial, rows)
    if note:
        # MIDI 曲目有上百个音，逐条列完会画到键盘上去：只列得下的那些，
        # 剩下的一行说清（不装作"全列了"）。
        put_text(canvas, note, left, 243 + len(rows) * step, .5, MUTED)
    return canvas
