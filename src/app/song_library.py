"""把 `assets/charts/*.mid` 接进练习曲库（第 27 轮）。

练习页的曲库原来只有 `practice.py` 里硬编码的 8 首单音曲（`SONGS`）。`assets/charts/`
下的 4 份 MIDI 早就被自检和判定器用着（`src/core/audio/midi.py`），但练习页看不到。
这个模块只做一件事：把 `NoteTrack` 转成 `Song`。**不改 `midi.py` 的解析**（红线），
也不碰 8 首内置曲的数据。

两个必须写清的取舍：

**① 和弦：展平，不拒绝。**
`PracticeRound` 是"一个音一个音按顺序弹"的单音模型，而 `greensleeves.mid` 与
`ode.mid` 里有双音（同一时刻两个音）。这里把同一时刻的音按 `key_id` 升序排成
相邻的两个待弹音，并把它们的位置记进 `Song.chords`，界面上标"和弦"。
不选"拒绝加载含和弦的曲子"：4 份里正好两首有双音，拒绝就等于砍掉一半曲目；
展平不丢音、不改顺序，代价只是同一个和弦要先后各按一下（练习本来就是顺序模型）。

**② 拍数：到下一个 onset 的间隔，和弦成员各自继承整个间隔。**
`Song.beats[i]` 的含义与内置曲一致——"第 i 个音到下一个 onset 的间隔，以拍为
单位"（`analyze_rhythm` 正是拿 `elapsed / beats` 算速度的）。所以：

* 和弦里的两个音**各自继承**这个间隔，**不均分**。它们本就同时发声，均分会让人
  以为第二个音该晚半拍弹；而均分之后 `sum(beats)` 也不等于曲长。
* 最后一个音没有"下一个 onset"，用它自己的时值（`duration`）。
* 一秒几拍取 `NoteTrack.bpm`（文件首个速度）。四份文件都只有一个速度事件，
  所以这条口径与乐谱上的拍号一致；真遇到中途变速的文件，拍数会按"首速度"
  统一折算，仍然与秒成正比——练习页要的是相对长短，不是乐谱上的拍号。
* 和弦内部那一步（index 与 index+1 同属一个和弦）不是"先后"关系，
  `analyze_rhythm` 会跳过它，免得每个和弦都被记成"偏快"。

**③ 拍号：照抄 `NoteTrack.beats_per_bar`（第 30 轮）。**
它是文件里 `time_signature` 消息的分子，节拍器按它决定"每小节第一拍"落在哪一拍上。
四首实测：《小步舞曲》3、《绿袖子》6、《奇异恩典》9、《欢乐颂（双声部）》4。
不自己推：`beats` 是"到下一个 onset 的间隔"，看不出小节线在哪（一首 3/4 的曲子和
一首 4/4 的曲子，间隔序列都能长得一样）。文件没写拍号时 `midi.load` 会给 4，
所以这里永远是"文件怎么说就怎么转"，不需要再猜。
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from src.app.practice import Song
from src.core.audio.midi import NoteTrack, load

# 琴键数（config/dev.json 的 key_names 是 25 个：C4…C6）。转成 Song 时键号夹到
# 0…KEY_COUNT-1：`Song.pitches` 是直接拿去索引 `renderer.names` 的，越界会崩。
KEY_COUNT = 25
# 同一时刻的判定窗口。与 `midi.melody_only` 的 overlap_s 同一个数（0.03s）：
# 120 拍/分下 32 分音符也有 0.0625s，0.03 不会把真实的快速音符并成一个和弦。
CHORD_WINDOW_S = 0.03
# 拍数的下限（秒）。只为保证 `beats > 0`（`analyze_rhythm` 要拿它做除数）；
# 四份真实文件里从未触发（最小 onset 间隔 0.054s）。
MIN_BEAT_S = 0.02

# 曲库里的 MIDI 曲目：文件名 → 曲名。曲名不能与内置 8 首重名（`last.song` 存的是
# 曲名，重名会让"上次弹的那首"框到另一首上），所以 `ode.mid` 叫"欢乐颂（双声部）"
# 而不是"欢乐颂"（内置曲里已经有一首《欢乐颂》）。
MIDI_CHARTS = (
    ("amazing.mid", "奇异恩典"),
    ("greensleeves.mid", "绿袖子"),
    ("minuet.mid", "小步舞曲"),
    ("ode.mid", "欢乐颂（双声部）"),
)


def chart_title(filename: str) -> str:
    """曲名：映射表里有的用表里的，未知文件用文件名（去掉 .mid）。"""
    name = Path(str(filename)).name
    return next((title for known, title in MIDI_CHARTS if known == name), Path(name).stem)


def clamp_key(key_id, key_count: int = KEY_COUNT) -> int:
    """键号夹到 0…key_count-1（越界不丢音，挪到最近的可弹键上）。"""
    return min(max(int(key_id), 0), max(int(key_count) - 1, 0))


def group_notes(notes) -> list[list]:
    """把音按 onset 分组（同一组 = 同一时刻，组内按 key_id 升序）。

    判据是"与上一组第一个音相差 ≤ ``CHORD_WINDOW_S``"，所以同一组里的音一定
    时间非降；组内排序保证展平后相邻且升序（界面上"先按低音、再按高音"）。
    """
    groups: list[list] = []
    for note in sorted(notes, key=lambda item: (item.ts, item.key_id)):
        if groups and note.ts - groups[-1][0].ts <= CHORD_WINDOW_S:
            groups[-1].append(note)
        else:
            groups.append([note])
    return [sorted(group, key=lambda item: item.key_id) for group in groups]


def seconds_per_beat(track: NoteTrack) -> float:
    """一拍多少秒：MIDI 的首个速度（120 拍/分 → 0.5s）。"""
    return 60.0 / track.bpm if track.bpm > 0 else 0.5


def song_from_track(track: NoteTrack, title: str, *, key_count: int = KEY_COUNT) -> Song:
    """`NoteTrack` → `Song`（和弦展平，拍数口径见模块文档）。

    空音轨直接报错（`ValueError`，中文原因）：0 个音的 `Song` 会让
    `PracticeRound.tap` 在 `attempts[0]` 上抛 IndexError，不能进曲库。
    """
    groups = group_notes(track.notes)
    if not groups:
        raise ValueError(f"{title}：MIDI 里没有可弹的音")
    unit = seconds_per_beat(track)
    pitches: list[int] = []
    beats: list[float] = []
    chords: list[int] = []
    for index, group in enumerate(groups):
        if index + 1 < len(groups):
            span = groups[index + 1][0].ts - group[0].ts      # 到下一个 onset
        else:
            span = max(note.duration for note in group)        # 最后一音：自己的时值
        bar = max(float(span), MIN_BEAT_S) / unit
        for note in group:
            pitches.append(clamp_key(note.key_id, key_count))
            beats.append(bar)
            if len(group) > 1:
                chords.append(len(pitches) - 1)
    # 拍号照抄文件（模块文档第 ③ 条）：节拍器的重音周期就看它。
    return Song(title, tuple(pitches), tuple(beats), tuple(chords),
                beats_per_bar=track.beats_per_bar)


@lru_cache(maxsize=16)
def _parse(path: str, mtime_ns: int) -> NoteTrack:
    """解析一次就够：曲库页每进一次都重解 4 份文件会让页面切换慢一截。

    `mtime_ns` 进缓存键：文件被换掉（重新导一份 MIDI）时立刻重新解析，
    不会拿到上一次的旧音轨。
    """
    return load(path)


def song_for_file(path, title: str, *, key_count: int = KEY_COUNT) -> Song:
    """读一份 MIDI 并转成 `Song`；文件缺失 / 解析失败 / 没有音都会抛异常。"""
    path = Path(path)
    return song_from_track(_parse(str(path), path.stat().st_mtime_ns), title,
                           key_count=key_count)


def load_midi_songs(charts_dir, *, key_count: int = KEY_COUNT,
                    charts=MIDI_CHARTS) -> tuple[tuple[Song, ...], str]:
    """读一整个目录的曲目，返回 ``(songs, 中文说明)``。

    单份失败**不连累别的**：能读的照样进曲库，读不了的记在说明里（空串 = 全部正常）。
    调用方（`GameView`）据此"保持内置曲目不变 + 在曲库页上给一行中文提示"。
    """
    directory = Path(charts_dir)
    songs: list[Song] = []
    failed: list[tuple[str, str]] = []
    for filename, title in charts:
        try:
            songs.append(song_for_file(directory / filename, title or chart_title(filename),
                                       key_count=key_count))
        except Exception as error:  # noqa: BLE001 - 任何解析失败都只该少这一首
            failed.append((filename, f"{type(error).__name__}: {error}"))
    if not failed:
        return tuple(songs), ""
    names = "、".join(filename for filename, _ in failed)
    reason = failed[0][1]
    return tuple(songs), f"MIDI 曲目加载失败：{names}（{reason[:48]}）；已保留内置曲目"
