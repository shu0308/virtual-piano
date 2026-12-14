"""Self-paced score reading and rhythm feedback."""

from dataclasses import dataclass
from math import cos, exp, pi, sin, sqrt
from statistics import median

import cv2
import numpy as np

from src.app.render import (
    APP_BACKGROUND, DIVIDER, HOVER, MUTED, SURFACE, TAP, WHITE, blend, put_text,
)
from src.core.types import TapEvent

SCORE_TOP = 119
SCORE_HEIGHT = 156
GREEN = (150, 218, 137)
RED = (117, 131, 246)
SCORE_EFFECT_SECONDS = .62
SCORE_ROLL_SECONDS = .25
SCORE_SPRING_STIFFNESS = 300
SCORE_SPRING_DAMPING = 10
SCORE_PARTICLES = 8


@dataclass(frozen=True)
class Song:
    title: str
    pitches: tuple[int, ...]
    beats: tuple[float, ...]


    meter: int = 4
    bars: tuple[int, ...] = (0,)
    unit: int = 4


def melody(title, music, meter=4, unit=4):
    # Lowercase starts at C4, uppercase at C5. Durations count eighth notes.
    notes, beats, bars = [], [], []
    for bar in music.split('|'):
        bars.append(len(notes))
        for token in bar.split():
            i = "cdefgabCDEFGAB".index(token[0])
            notes.append(12*(i//7) + (0,2,4,5,7,9,11)[i%7])
            beats.append(int(token[1:] or 2) / (3 if unit == 8 else 2))
    return Song(title, tuple(notes), tuple(beats), meter, tuple(bars), unit)


# Public-domain melody adaptations, one complete verse/theme, in C.
# Mozart K.265 theme (Torricella, 1785); Beethoven IX finale (Schott, 1826).
_twinkle = "c c g g|a a g4|f f e e|d d c4"
_ode = "E E F G|G F E D|C C D E|"
# Traditional Scots tune, Thomson collection (1799), verse and refrain.
_tail = "C3 a1 a g|C6"
_london = "G3 A1 G F|E F G4"
SONGS = (
    melody("小星星", _twinkle + "|g g f f|e e d4|g g f f|e e d4|" + _twinkle),
    melody("欢乐颂", _ode+"E3 D1 D4|"+_ode+"D3 C1 C4|"
           "D D E C|D E1 F1 E C|D E1 F1 E D|C D g4|"+_ode+"D3 C1 C4"),
    # Lowell Mason, Mary Had a Little Lamb (19th century).
    melody("玛丽有只小羊羔", "e d c d|e e e4|d d d4|e g g4|e d c d|e e e e|d d e d|c8"),
    # Hill sisters, Good-Morning to All, Song Stories for the Kindergarten (1893).
    melody("生日快乐", "g1 g1|a g C|b4 g1 g1|a g D|C4 g1 g1|G E C|b a F1 F1|E C D|C4",3),
    # E. O. Lyte, Franklin Square Song Collection (1881), compound duple.
    melody("划船歌", "c3 c3|c d1 e3|e d1 e f1|g6|C1 C1 C1 g1 g1 g1|e1 e1 e1 c1 c1 c1|g f1 e d1|c6",6,8),
    melody("友谊地久天长", "g|C3 C1 C E|D3 C1 D E|C3 C1 E G|A6 A|G3 E1 E C|D3 C1 D E|"
           "C3 a1 a g|C6 A|G3 E1 E C|D3 C1 D A|G3 E1 E G|A6 A|G3 E1 E C|D3 C1 D E|"+_tail),
    # London Bridge, traditional nursery melody (19th century).
    melody("伦敦桥", _london+"|D E F4|E F G4|"+_london+"|D4 G4|E4 C4"),
    # Gruber, Stille Nacht (1818), simplified 3/4.
    melody("平安夜", "g3 a1 g|e6|g3 a1 g|e6|D4 D|b6|C4 C|g6|"
           "a4 a|C3 b1 a|g3 a1 g|e6|a4 a|C3 b1 a|g3 a1 g|e6|"
           "D4 D|F3 D1 b|C6|E6|C g e|g3 f1 d|c6",3),
)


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

    def restart(self) -> None:
        self.attempts = [Attempt() for _ in self.song.pitches]
        self.index = 0
        self.result_page = 0
        self.score = 0
        self.finished = False
        self.feedback = ""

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
        self.index += 1
        if self.index == len(self.song.pitches):
            self.finished = True

    def finish(self) -> None:
        self.finished = True

    def rhythm(self) -> Rhythm:
        return analyze_rhythm(self.song, self.attempts)


def analyze_rhythm(song: Song, attempts: list[Attempt]) -> Rhythm:
    intervals = []
    for index, (first, second) in enumerate(zip(attempts, attempts[1:])):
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


def practice_frame(renderer, trial, hovered_key, active_key, tap_level, shortcuts, score_age=None):
    if trial.finished and (score_age is None or score_age >= SCORE_EFFECT_SECONDS):
        return result_frame(renderer, trial)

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
    from src.app.sheet import notation
    notation(canvas, renderer, trial)
    return canvas


def result_frame(renderer, trial):
    canvas = np.full((renderer.background.shape[0] + SCORE_HEIGHT,
                      renderer.background.shape[1], 3), APP_BACKGROUND, dtype=np.uint8)
    left = 48
    total = len(trial.song.pitches)
    rhythm = trial.rhythm()
    put_text(canvas, f"{trial.song.title} · 练习成绩", left, 65, 1.28, WHITE, serif=True)
    put_text(canvas, f"得分 {trial.score}/{total}  ·  正确率 {trial.score / total:.1%}",
             left, 108, .78, TAP, 2)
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
    for index, (key, beats, attempt) in enumerate(zip(trial.song.pitches, trial.song.beats, trial.attempts)):
        if index//16 != trial.result_page:
            continue
        y = 243 + (index%16) * 31
        if attempt.correct_at is not None:
            outcome = f"正确（重试 {attempt.wrong_count} 次）" if attempt.wrong_count else "正确"
        elif attempt.skipped:
            outcome = "已跳过"
        else:
            outcome = "未弹对" if attempt.wrong_count else "未完成"
        direction = rhythm.directions.get(index, "—")
        values = (str(index + 1), renderer.names[key][:-1]+str(renderer.octave+key//12), f"{beats:.2g}", outcome, direction)
        for value, x in zip(values, columns):
            put_text(canvas, value, left + x, y, .51, TAP if value in ("偏快", "偏慢") else WHITE)
        cv2.line(canvas, (left, y + 8), (canvas.shape[1] - left, y + 8), DIVIDER, 1)
    return canvas
