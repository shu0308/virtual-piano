"""Guide players through a song one key at a time."""

import cv2

from src.app.practice import Attempt, Song, analyze_rhythm
from src.app.render import APP_BACKGROUND, DIVIDER, MUTED, TAP, WHITE, put_text
from src.core.types import TapEvent

# 节拍分析表：每列 8 行（265 + 7×44 = 573，第 9 行就压到画布外）、每行 350px
# 宽只排得下 2 列（48 + 2×350 = 748，第 3 列会钻到右侧边栏下面）。
# 8 首内置曲最多 16 条间隔，正好铺满；MIDI 曲目有上百条，只列前 16 条并在
# 表下说明"共多少条"（多画一列只会画到侧边栏底下，等于没画）。
RHYTHM_PER_COLUMN = 8
RHYTHM_LIMIT = RHYTHM_PER_COLUMN * 2


class TeachingRound:
    def __init__(self, song: Song):
        self.song = song
        self.restart()

    def restart(self) -> None:
        self.index = 0
        self.attempts = [Attempt() for _ in self.song.pitches]

    @property
    def finished(self) -> bool:
        return self.index == len(self.song.pitches)

    @property
    def target_key(self) -> int | None:
        return None if self.finished else self.song.pitches[self.index]

    def tap(self, event: TapEvent) -> None:
        if self.finished:
            return
        attempt = self.attempts[self.index]
        if event.key_id == self.target_key:
            attempt.correct_at = event.ts
            self.index += 1
        else:
            attempt.wrong_count += 1


def teaching_frame(renderer, lesson, hovered_key, active_key, tap_level, *, hint=True):
    if lesson.finished:
        return rhythm_frame(renderer, lesson)

    target = lesson.target_key
    frame = renderer.frame(
        0, 0, active_key, hovered_key, tap_level,
        mode=f"跟灯教学 · {lesson.song.title}",
        shortcuts=renderer.shortcuts,
        target_key=target,
        footer=hint,
    )
    if not hint:
        # 合并视图里目标键直接在纸键盘上高亮，不再占用键盘下方那一条（那里是状态带）。
        return frame
    if lesson.index > 0 and lesson.song.pitches[lesson.index - 1] == target:
        instruction = f"再弹一次亮起的 {renderer.names[target]}"
    else:
        instruction = f"弹亮起的 {renderer.names[target]}"
    put_text(frame, instruction, renderer.left, renderer.bottom + 94, .70, WHITE, 1)
    return frame


def rhythm_frame(renderer, lesson):
    frame = renderer.background.copy()
    frame[:] = APP_BACKGROUND
    left = 48
    put_text(frame, f"{lesson.song.title} · 节拍分析", left, 78, 1.28, WHITE, serif=True)
    report = analyze_rhythm(lesson.song, lesson.attempts)
    if report.seconds_per_beat is None:
        put_text(frame, "可比较的节拍间隔不足", left, 177, .70, TAP, 2)
        put_text(frame, "再练一次，连续弹对几个音后可查看节拍变化。", left, 216, .54, MUTED)
        return frame

    fast = sum(value == "偏快" for value in report.directions.values())
    slow = sum(value == "偏慢" for value in report.directions.values())
    bpm = 60 / report.seconds_per_beat
    put_text(frame, f"参考速度 {bpm:.0f} 拍/分 · {fast} 处偏快 · {slow} 处偏慢",
             left, 166, .72, TAP, 2)
    put_text(frame, "按你自己的速度比较相邻音，含重试的间隔不参与分析。", left, 202, .51, MUTED)
    for index, beats in enumerate(lesson.song.beats[:-1][:RHYTHM_LIMIT]):
        col, row = divmod(index, RHYTHM_PER_COLUMN)
        x, y = left + col * 350, 265 + row * 44
        direction = report.directions.get(index, "未分析")
        put_text(frame, f"第 {index + 1} → {index + 2} 音  ·  {beats:g} 拍", x, y, .51, WHITE)
        color = TAP if direction in ("偏快", "偏慢") else MUTED
        put_text(frame, direction, x + 224, y, .51, color)
        cv2.line(frame, (x, y + 12), (x + 327, y + 12), DIVIDER, 1)
    total = len(lesson.song.beats) - 1
    if total > RHYTHM_LIMIT:
        put_text(frame, f"… 共 {total} 处间隔，只列出前 {RHYTHM_LIMIT} 处",
                 left, 265 + RHYTHM_PER_COLUMN * 44, .51, MUTED)
    return frame
