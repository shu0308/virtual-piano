"""用户设置的持久化层：``config/user.json``（自动生成、不入库）。

与 ``config/dev.json`` 的分工
----------------------------
``dev.json`` 是**出厂配置**：入库、随版本走、所有人一样，改它是"开发行为"。
``user.json`` 是**用户覆盖层**：本机状态、不入库（见 ``.gitignore``），只认下面
``WHITELIST`` 里那几项。读的时候"出厂值打底、覆盖层盖上去"，所以文件里可以只有
一行；删掉它 == 恢复出厂设置，不需要另存一份默认值。

为什么放在仓库根下的 ``config/user.json``，而不是 ``%APPDATA%``
-------------------------------------------------------------
这个项目是**便携版**：解压即用，整个文件夹拷到另一台机器就能跑。设置跟着文件夹
走，用户的心智模型才是"我把琴拷过去，我量出来的偏移也跟着过去"；放 ``%APPDATA%``
会让"拷走"这件事悄悄丢掉设置，也让"全部恢复默认"变成"去隐藏目录里删文件"。
代价是"一台机器上开两份拷贝就有两份设置"——对这个项目的用法（一份作业、一份
对照测试）反而正是想要的。

为什么有白名单，而且读写两侧都过它
---------------------------------
``user.json`` 是可手改的文本文件，也是"旧版本写、新版本读"的唯一渠道。只认白名单：
1. 手写错的键（把 ``offset_ms`` 写成 ``offset``）不会悄悄变成一个生效值；
2. 将来某个设置项被删掉，旧文件里的残留不会把它"复活"；
3. 写盘时也不可能把界面状态以外的东西（甚至整份 dev.json）怼进去。
读到的白名单外键**丢弃且不写回**，所以"文件里有什么"和"界面认什么"不会越用越偏。

为什么是原子写
--------------
设置是在用户点按钮的那一刻顺手落盘的，没有"安全退出"这个时机。直接原地写
``user.json``，写到一半断电或被任务管理器杀掉，下次启动读到的就是半截 JSON
（按本模块的规则会退回全默认）——用户会认为"设置又丢了"。所以先写同目录的
``user.json.tmp``、``flush + fsync``，再 ``os.replace`` 换名：同一分区上的 rename
是原子的，读到的要么是旧文件、要么是新文件，不存在第三种。写失败会把 ``.tmp``
删掉，不留垃圾。

失败为什么只返回一句中文而**不抛异常**
------------------------------------
设置是附属功能。目录只读、磁盘满、文件被占用，最多是"这次没记住"；界面必须照常
能弹、当前会话里已经生效的值也不回滚（"没记住"与"不算数"是两件事）。

成绩历史（``scores``）为什么也放这里
----------------------------------
"这首曲子的最好成绩、一共练了几次"和偏移、速度是同一类东西：**本机状态**，不参与
判定、丢了不影响弹琴，但用户希望下次打开还在。所以不另起一套存储，只加一个白名单项
``scores``：``{"<曲名>": {"best": 最高分, "plays": 练习次数, "total": 那一局的音数}}``。
写入规则见 :func:`record_score`（纯函数，不碰盘、不看界面）；曲名是键、音数是版本标记，
曲子改过（音数不同）旧纪录就作废——见 ``docs/NIGHT_SHIFT_20261208.md`` §26。
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from src.core.config import NUM_KEYS

USER_REL = Path("config") / "user.json"
TMP_SUFFIX = ".tmp"
# 文件结构版本。将来真的改了结构（加层、换单位），靠它认得出"这是新/旧格式"，
# 而不是靠猜字段在不在。
VERSION = 1

# 数值范围。上下限与界面上的调档粒度是同一套理由：offset 超过 ±200ms 说明不是
# "系统偏差"而是别的问题（标定错、机位错），夹住比放行安全；BPM 40~200 见
# ``src/app/practice.py`` 的 ``METRONOME_MIN/MAX_BPM``（那边是界面档位，这里是
# 落盘上限，两处必须一致，测试钉住了这条）。
OFFSET_LIMIT_MS = 200.0
BPM_MIN, BPM_MAX = 40, 200
NUM_KEYS_LIMIT = NUM_KEYS
SONG_TITLE_MAX = 32
VIEW_MODES = ("merged", "split")
# 与 ``src/app/game_window.py`` 的 ``PLAY_PAGES`` 同一套名字；这里只认字符串，
# 不认识界面类，所以不许从 app 层 import。
MODE_VALUES = ("practice", "teaching", "free")
# --- 成绩历史（第 29 轮）----------------------------------------------------
# 曲名在这里是**字典键**（"这是哪首曲子的纪录"），不是界面上回显的一个字段，
# 所以比 ``SONG_TITLE_MAX`` 宽一点：MIDI 曲名会带括号后缀，将来也可能更长。
SCORE_TITLE_MAX = 64
# 条目上限。50 首 ≈ 一份 <6KB 的 JSON（一首约 100 字节），写盘代价与空文件同一个
# 数量级；同时它也挡住"手改文件塞进一万条"这种把页面拖慢的输入。
SCORE_ENTRIES_MAX = 50

# 白名单：dotted path → 一个值。读写两侧、界面回显、诊断页的"覆盖 N 项"都读它，
# 所以"能存什么"永远只有一处定义。
WHITELIST: tuple[str, ...] = (
    "offset_ms",
    "ui.view_mode",
    "practice.metronome_bpm",
    "practice.metronome_on",
    "practice.loop_a",
    "practice.loop_b",
    "practice.loop_on",
    "last.song",
    "last.mode",
    "scores",
)

# 出厂默认（"没有任何用户覆盖"时的值）。顺序与 WHITELIST 一致，便于对账。
DEFAULTS: dict[str, object] = {
    "offset_ms": 0.0,
    "ui.view_mode": "merged",
    "practice.metronome_bpm": 100,
    "practice.metronome_on": False,
    "practice.loop_a": None,
    "practice.loop_b": None,
    "practice.loop_on": False,
    "last.song": None,
    "last.mode": "practice",
    "scores": {},
}

_DROP = object()      # 清理函数用它表示"这一项不要了"
_MISSING = object()   # 结构化取值时用它区分"没有这个键"与"值是 None"


class Settings(dict):
    """``load()`` 的返回值：按白名单路径取值的普通 dict，外加一条中文警告。

    为什么是 dict 子类而不是 dataclass：调用方全是 ``settings["ui.view_mode"]``
    这种按表取值。而"文件坏了、这次用默认值"是用户要知道的事，必须能传出去，
    但又不能变成一个键——否则它会被 ``save()`` 当成设置写回盘里。
    """

    warning: str = ""


# ---------------------------------------------------------------------------
# 路径与结构化读写
# ---------------------------------------------------------------------------

def path_for(root) -> Path:
    """``user.json`` 的绝对路径（参数注入根目录，测试永远不碰真实的 config/）。"""
    return Path(root) / USER_REL


def _nest(flat: dict) -> dict:
    """``{"ui.view_mode": x}`` → ``{"ui": {"view_mode": x}}``：盘上分组，好手改。"""
    nested: dict = {}
    for path, value in flat.items():
        *parents, leaf = path.split(".")
        node = nested
        for part in parents:
            node = node.setdefault(part, {})
        node[leaf] = value
    return nested


def _flatten(payload: dict) -> dict:
    """只把**白名单里的路径**从盘上的结构里取出来；路径走不通就当没读到。"""
    flat: dict = {}
    for path in WHITELIST:
        node: object = payload
        for part in path.split("."):
            if not isinstance(node, dict):
                node = _MISSING
                break
            node = node.get(part, _MISSING)
        if node is not _MISSING:
            flat[path] = node
    return flat


def _read_payload(path: Path) -> tuple[dict | None, str]:
    """读盘 → ``(顶层对象, 中文警告)``。文件不存在不算错（空 = 全出厂值）。"""
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None, ""
    except OSError as exc:
        return None, f"用户设置读不到（{_describe(exc)}），这次按出厂值运行"
    try:
        payload = json.loads(text)
    except ValueError:
        return None, "用户设置文件不是合法 JSON，这次按出厂值运行"
    if not isinstance(payload, dict):
        return None, "用户设置的顶层应当是一个对象，这次按出厂值运行"
    return payload, ""


def _describe(exc: BaseException) -> str:
    """异常 → 一句能贴在页面上、也能抄进报障消息的短说明。"""
    return f"{type(exc).__name__}: {exc}"


# ---------------------------------------------------------------------------
# 取值清理：能修的就夹紧，修不了的丢掉（读、写、界面回填共用）
# ---------------------------------------------------------------------------

def _number(value) -> float | None:
    """int/float 才算数。bool 是 int 的子类，必须显式挡掉：True 读成 1ms 很荒谬。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _integer(value) -> int | None:
    number = _number(value)
    if number is None or number != int(number):
        return None
    return int(number)


def _clean_offset(value):
    number = _number(value)
    if number is None:
        return _DROP
    return max(-OFFSET_LIMIT_MS, min(OFFSET_LIMIT_MS, number))


def _clean_view_mode(value):
    return value if isinstance(value, str) and value in VIEW_MODES else _DROP


def _clean_bpm(value):
    number = _integer(value)
    if number is None:
        return _DROP
    return max(BPM_MIN, min(BPM_MAX, number))


def _clean_bool(value):
    return value if isinstance(value, bool) else _DROP


def _clean_index(value):
    """A/B 的音序号：``None``（没设）或 ``0 ≤ i < 音数``；越界丢弃。"""
    if value is None:
        return None
    number = _integer(value)
    if number is None or not 0 <= number < NUM_KEYS_LIMIT:
        return _DROP
    return number


def _clean_song(value):
    if value is None:
        return None
    if not isinstance(value, str):
        return _DROP
    title = value.strip()
    if not 1 <= len(title) <= SONG_TITLE_MAX:
        return _DROP
    return title


def _clean_mode(value):
    return value if isinstance(value, str) and value in MODE_VALUES else _DROP


def _clean_entry(entry):
    """一条成绩记录 → ``{"best", "plays", "total"}``；修不了就 ``_DROP``（整条丢）。

    口径：
    * 三个字段都必须是整数（``_integer`` 已经把 bool 挡掉了：``True`` 读成 1 分很荒谬）；
    * ``total < 1`` 丢弃——0 个音的曲子记不出"正确音数/总音数"；
    * ``plays < 1`` 丢弃——"练了 0 次"不是一条纪录；
    * ``best`` 夹到 ``0…total``：得分就是正确音数，物理上越不过总音数。
    """
    if not isinstance(entry, dict):
        return _DROP
    total, best, plays = (_integer(entry.get("total")), _integer(entry.get("best")),
                          _integer(entry.get("plays")))
    if total is None or best is None or plays is None or total < 1 or plays < 1:
        return _DROP
    return {"best": min(max(best, 0), total), "plays": plays, "total": total}


def _clean_scores(value):
    """整张成绩表 → 清理后的**新**表。坏条目整条丢，超上限丢最早的。

    "最早的"由 dict 的插入顺序定义（Python 3.7+ 保序，``json.dumps`` 也按它写盘），
    所以重记同一首曲子时必须是**赋值给已有的键**、不能先删再插——那样会把它排到
    最后，等上限触发时被"当成最新的留下、把别人挤掉"。
    """
    if not isinstance(value, dict):
        return _DROP
    clean: dict = {}
    for title, entry in value.items():
        if not isinstance(title, str):
            continue
        name = title.strip()
        if not 1 <= len(name) <= SCORE_TITLE_MAX:
            continue
        fixed = _clean_entry(entry)
        if fixed is not _DROP:
            clean[name] = fixed
    while len(clean) > SCORE_ENTRIES_MAX:
        clean.pop(next(iter(clean)))
    return clean


_CLEANERS = {
    "offset_ms": _clean_offset,
    "ui.view_mode": _clean_view_mode,
    "practice.metronome_bpm": _clean_bpm,
    "practice.metronome_on": _clean_bool,
    "practice.loop_a": _clean_index,
    "practice.loop_b": _clean_index,
    "practice.loop_on": _clean_bool,
    "last.song": _clean_song,
    "last.mode": _clean_mode,
    "scores": _clean_scores,
}


def sanitize(values: dict | None) -> dict:
    """把一组 ``{dotted path: 值}`` 过一遍白名单 + 类型 + 范围。

    读和写走同一个函数，所以"写出去的文件一定能被自己读回来"是构造上的性质，
    不是靠两处规则保持同步。
    """
    clean: dict = {}
    for path, value in (values or {}).items():
        cleaner = _CLEANERS.get(path)   # 白名单外的一律不留：读到丢、写也丢
        if cleaner is None:
            continue
        fixed = cleaner(value)
        if fixed is not _DROP:
            clean[path] = fixed
    # 区间关系要成对看：A 越过 B 的区间没有意义，两项一起丢（只剩半截更糟）。
    first, last = clean.get("practice.loop_a"), clean.get("practice.loop_b")
    if first is not None and last is not None and first > last:
        clean.pop("practice.loop_a", None)
        clean.pop("practice.loop_b", None)
    return clean


# ---------------------------------------------------------------------------
# 成绩历史：纯函数，写盘由调用方（`GameView.persist`）负责
# ---------------------------------------------------------------------------

def record_score(scores, title, score, total) -> dict:
    """把一局成绩记进历史表，返回**新**表。不改入参、不读盘、不看界面。

    * 曲名/音数不合法 → 返回"旧表清理一遍"（这一局不记，也不破坏已有纪录）；
    * 第一次练这首 → ``best = 这一局得分``、``plays = 1``；
    * **曲子变了**（``total`` 不同）→ 旧纪录作废，按第一次重记。音数是曲子的版本标记：
      同一首曲子换了编排之后，"14 个音里弹对 12 个"和"107 个音里弹对 12 个"不是
      同一个分数，混在一起比只会误导；
    * 否则 ``best = max(旧 best, 这一局)``、``plays + 1``（平分不覆盖，只加次数）；
    * 超过 ``SCORE_ENTRIES_MAX`` 条 → 丢最早插入的那几条。
    """
    clean = _clean_scores(scores) if isinstance(scores, dict) else {}
    name = title.strip() if isinstance(title, str) else ""
    count, points = _integer(total), _integer(score)
    if not 1 <= len(name) <= SCORE_TITLE_MAX or count is None or count < 1 or points is None:
        return clean
    points = min(max(points, 0), count)
    old = clean.get(name)
    if old is None or old["total"] != count:
        clean[name] = {"best": points, "plays": 1, "total": count}
    else:
        # 赋值给**已存在**的键不改位置：先后顺序要留给"超过上限丢最早"。
        clean[name] = {"best": max(old["best"], points), "plays": old["plays"] + 1,
                       "total": count}
    while len(clean) > SCORE_ENTRIES_MAX:
        clean.pop(next(iter(clean)))
    return clean


def score_summary(scores, title, total):
    """展示用读数 ``(最好成绩, 练习次数)``；没有这条纪录时 ``None``。

    ``total`` 与纪录里的音数不一致时也返回 ``None``：那份纪录属于**另一个版本**的
    这首曲子（见 :func:`record_score`），拿它当"这首曲子的最好成绩"是错的。
    """
    clean = _clean_scores(scores) if isinstance(scores, dict) else {}
    if not isinstance(title, str):
        return None
    entry = clean.get(title.strip())
    count = _integer(total)
    if entry is None or count is None or entry["total"] != count:
        return None
    return entry["best"], entry["plays"]


# ---------------------------------------------------------------------------
# 对外三个入口
# ---------------------------------------------------------------------------

def load(root, defaults: dict | None = None) -> Settings:
    """读出"出厂值 + 用户覆盖"合并后的设置。

    ``defaults`` 是调用方从 ``dev.json`` 得出来的出厂值（不带就是模块里的
    ``DEFAULTS``）。它自己也过一遍 ``sanitize``：dev.json 是可以被手改的，
    一个越界的出厂值同样不该流进界面。
    """
    values = Settings(DEFAULTS)
    # `scores` 是可变结构：`Settings(DEFAULTS)` 只是浅拷贝，不换成自己的空表的话，
    # 第一局成绩就会写进模块级的 DEFAULTS 里（"出厂值"被一次练习改掉）。
    values["scores"] = {}
    values.update(sanitize(defaults))
    values.warning = ""
    payload, warning = _read_payload(path_for(root))
    if warning:
        values.warning = warning
        return values
    if payload is not None:
        values.update(sanitize(_flatten(payload)))
    # "开着循环却没有完整区间"在界面上是开不出来的状态（`toggle_loop` 会拒绝），
    # 读的时候直接归零，免得旧文件把一个点不动的半截状态带进来。
    if values["practice.loop_on"] and (values["practice.loop_a"] is None
                                       or values["practice.loop_b"] is None):
        values["practice.loop_on"] = False
    return values


def save(root, patch: dict | None) -> tuple[bool, str]:
    """把 ``patch`` 合并进 ``user.json`` 并落盘，返回 ``(成功, 中文说明)``。

    合并而不是覆盖：用户只改了速度，就不该把上一轮的偏移一起抹掉。盘上原来那份
    读不动（坏 JSON）时当作空表——这次写会把它换成完整、合法的一份。
    """
    clean = sanitize(patch)
    if not clean:
        return False, "没有可保存的设置（不在白名单里或取值越界）"
    path = path_for(root)
    payload, _warning = _read_payload(path)
    stored = sanitize(_flatten(payload)) if payload else {}
    stored.update(clean)
    stored = sanitize(stored)
    body = {"_version": VERSION}
    body.update(_nest(stored))
    text = json.dumps(body, ensure_ascii=False, indent=2) + "\n"
    tmp = path.with_name(path.name + TMP_SUFFIX)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(tmp, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())     # 先落盘再换名，否则"原子"只对内存成立
        os.replace(tmp, path)
    except Exception as exc:  # noqa: BLE001 - 写不进去只能报一句中文，不能让 App 崩
        _discard(tmp)
        return False, f"设置没能保存（{_describe(exc)}），这次改动仍在当前会话里生效"
    return True, ""


def reset(root) -> tuple[bool, str]:
    """恢复出厂设置 == 删掉 ``user.json``（"没有覆盖层"就是出厂状态）。

    不另写一份默认值：写一份的话，将来改了 ``DEFAULTS`` 还得考虑"用户文件里那份
    旧默认值算不算覆盖"，而删掉就没有这个问题。顺手清掉可能残留的 ``.tmp``。
    """
    path = path_for(root)
    _discard(path.with_name(path.name + TMP_SUFFIX))
    try:
        if path.exists():
            path.unlink()
    except OSError as exc:
        return False, f"设置没能恢复出厂（{_describe(exc)}）"
    return True, ""


def _discard(path: Path) -> None:
    """删临时文件；删不掉也不影响主流程（它本来就是个垃圾）。"""
    try:
        if path.exists():
            path.unlink()
    except OSError:
        pass


__all__ = [
    "BPM_MAX", "BPM_MIN", "DEFAULTS", "MODE_VALUES", "NUM_KEYS_LIMIT", "OFFSET_LIMIT_MS",
    "SCORE_ENTRIES_MAX", "SCORE_TITLE_MAX", "SONG_TITLE_MAX", "Settings", "TMP_SUFFIX",
    "USER_REL", "VERSION", "VIEW_MODES", "WHITELIST", "load", "path_for", "record_score",
    "reset", "sanitize", "save", "score_summary",
]
