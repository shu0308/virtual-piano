"""Self-paced score reading and rhythm feedback."""

from dataclasses import dataclass
from statistics import median

import cv2
import numpy as np

from src.app.render import APP_BACKGROUND, DIVIDER, HOVER, MUTED, SURFACE, TAP, WHITE, put_text
from src.core.types import TapEvent

SCORE_TOP = 119
SCORE_HEIGHT = 156
GREEN = (150, 218, 137)
RED = (117, 131, 246)


@dataclass(frozen=True)
class Song:
    title: str
    pitches: tuple[int, ...]
    beats: tuple[float, ...]


SONGS = (
    Song("小星星", (0, 0, 7, 7, 9, 9, 7, 5, 5, 4, 4, 2, 2, 0),
         (1, 1, 1, 1, 1, 1, 2, 1, 1, 1, 1, 1, 1, 2)),
    Song("欢乐颂", (4, 4, 5, 7, 7, 5, 4, 2, 0, 0, 2, 4, 4, 2, 2),
         (1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1.5, .5, 2)),
    Song("玛丽有只小羊羔", (4, 2, 0, 2, 4, 4, 4, 2, 2, 2, 4, 7, 7),
         (1, 1, 1, 1, 1, 1, 2, 1, 1, 2, 1, 1, 2)),
    Song("生日快乐", (7, 7, 19, 16, 12, 11, 9, 17, 17, 16, 12, 14, 12),
         (.5, .5, 1, 1, 1, 1, 2, .5, .5, 1, 1, 1, 2)),
    Song("划船歌", (12, 12, 12, 7, 7, 7, 4, 4, 4, 0, 0, 0, 7, 5, 4, 2, 0),
         (.5, .5, .5, .5, .5, .5, .5, .5, .5, .5, .5, .5, 1, .5, 1, .5, 1.5)),
    Song("友谊地久天长", (7, 12, 12, 12, 16, 14, 12, 14, 16, 12),
         (1, 1.5, .5, 1, 1, 1.5, .5, 1, 1, 2)),
    Song("伦敦桥", (12, 14, 12, 10, 9, 10, 12, 7, 9, 10, 9, 10, 12),
         (1.5, .5, 1, 1, 1, 1, 2, 1, 1, 2, 1, 1, 2)),
    Song("平安夜", (7, 9, 7, 4, 7, 9, 7, 4, 14, 14, 11, 12, 12, 7),
         (1.5, .5, 1, 3, 1.5, .5, 1, 3, 2, 1, 3, 2, 1, 3)),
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


def practice_frame(renderer, trial, hovered_key, active_key, tap_level, shortcuts):
    if trial.finished:
        return result_frame(renderer, trial)

    score = len(trial.song.pitches)
    frame = renderer.frame(
        trial.score, score, active_key, hovered_key, tap_level,
        mode="看谱练习", shortcuts=shortcuts,
    )
    band = np.full((SCORE_HEIGHT, frame.shape[1], 3), APP_BACKGROUND, dtype=np.uint8)
    canvas = np.concatenate((frame[:SCORE_TOP], band, frame[SCORE_TOP:]), axis=0)
    put_text(canvas, trial.song.title, 28, SCORE_TOP + 28, .68, WHITE, 2)
    put_text(canvas, "依次弹奏，按标注拍数留出间隔", 28, SCORE_TOP + 51, .52, MUTED)
    if trial.feedback:
        color = RED if "重试" in trial.feedback else TAP
        put_text(canvas, trial.feedback, 520, SCORE_TOP + 30, .56, color)
    draw_score(canvas, renderer, trial)
    return canvas


def draw_score(canvas, renderer, trial):
    for index, (key, beats) in enumerate(zip(trial.song.pitches, trial.song.beats)):
        row, col = divmod(index, 9)
        x, y = 28 + col * 81, SCORE_TOP + 62 + row * 44
        attempt = trial.attempts[index]
        color = TAP if index == trial.index else GREEN if attempt.correct_at is not None else MUTED
        if index == trial.index:
            cv2.rectangle(canvas, (x - 3, y), (x + 69, y + 41), SURFACE, cv2.FILLED)
            cv2.line(canvas, (x - 3, y + 41), (x + 69, y + 41), TAP, 2)
        put_text(canvas, renderer.names[key], x + 5, y + 16, .5, color, 1)
        put_text(canvas, f"{beats:g} 拍", x + 5, y + 34, .42, color)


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
        y = 243 + index * 31
        if attempt.correct_at is not None:
            outcome = f"正确（重试 {attempt.wrong_count} 次）" if attempt.wrong_count else "正确"
        elif attempt.skipped:
            outcome = "已跳过"
        else:
            outcome = "未弹对" if attempt.wrong_count else "未完成"
        direction = rhythm.directions.get(index, "—")
        values = (str(index + 1), renderer.names[key], f"{beats:g}", outcome, direction)
        for value, x in zip(values, columns):
            put_text(canvas, value, left + x, y, .51, TAP if value in ("偏快", "偏慢") else WHITE)
        cv2.line(canvas, (left, y + 8), (canvas.shape[1] - left, y + 8), DIVIDER, 1)
    return canvas
