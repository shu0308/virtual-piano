"""用户设置的持久化层 `src/core/user_settings.py`。

界面里有一批"改了只在本次生效"的东西：判定偏移（对齐节拍量出来却只活在内存里）、
视图模式、练习页的节拍器速度与开关、A-B 区间、上一次弹的曲目与模式。把它们收进
`config/user.json` 之后，这个文件就成了**用户每次启动都会读到的东西**——所以它的
健壮性不是锦上添花，而是"程序能不能起来"的一部分：坏一个字节、目录只读、写盘
写到一半断电，都不该让窗口弹不出来。

本文件按五层钉住它：

| 分组 | 钉的是什么 |
| --- | --- |
| ① 读 | 文件不存在 / 坏 JSON / 顶层不是对象 / 读不动，一律**全默认 + 一句中文警告**，不抛异常 |
| ② 白名单 | 白名单外的键读到就丢、写也不写；白名单本身与默认值表一一对应 |
| ③ 夹紧 | `offset_ms` ±200、`metronome_bpm` 40~200、A-B 必须 `0 ≤ A ≤ B < 音数`（越界丢弃） |
| ④ 写盘 | 原子写（`.tmp` + `os.replace`）、`_version` 字段、失败只返回中文原因且不留残骸 |
| ⑤ 往返 | 存完能读回来；后一次只改一个键不会抹掉前一次的；恢复默认 = 删文件且幂等 |

全部读写都在 `tempfile.TemporaryDirectory()` 里做：`user.json` 的真实路径是仓库里的
`config/user.json`，测试绝不能往那儿写（末尾 `RealPathGuardTest` 专门盯这条）。
"""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from src.app.practice import METRONOME_MAX_BPM, METRONOME_MIN_BPM
from src.core import user_settings as us
from src.core.config import NUM_KEYS

ROOT = Path(__file__).resolve().parents[1]
REAL_USER_FILE = ROOT / "config" / "user.json"


def real_user_snapshot() -> tuple[bool, int, str]:
    """仓库里那份 `config/user.json` 的指纹：(存在?, 字节数, sha256)。

    为什么用指纹而不是"必须不存在"：这个文件是**用户真跑过 App 就会有的**，
    开发机上有它是正常状态；拿"不存在"当守卫，会让作者本人在自己机器上跑测试
    时红掉一片。要守的其实是"测试不许往那儿写"，所以比的是前后指纹有没有变。
    """
    if not REAL_USER_FILE.is_file():
        return (False, 0, "")
    data = REAL_USER_FILE.read_bytes()
    return (True, len(data), hashlib.sha256(data).hexdigest())


# 导入本模块时拍一张，末尾的守卫与它比对。
REAL_BEFORE = real_user_snapshot()



def _root(folder) -> Path:
    """注入的根目录：`load/save/reset` 只认参数，不认仓库路径。"""
    return Path(folder)


def _write(root: Path, payload) -> Path:
    """直接把一段内容写进 user.json（坏文件也这么造），返回文件路径。"""
    path = us.path_for(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
    path.write_text(text, encoding="utf-8")
    return path


def _disk(root: Path) -> dict:
    return json.loads(us.path_for(root).read_text(encoding="utf-8"))


class TempRootTest(unittest.TestCase):
    """所有用例共用：每个测试一个临时根目录，跑完删掉。"""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = _root(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)


# ---------------------------------------------------------------------------
# ① 读：缺文件 / 坏文件都不许抛异常
# ---------------------------------------------------------------------------

class LoadTest(TempRootTest):
    def test_missing_file_is_all_factory_defaults(self) -> None:
        """第一次打开（没有 user.json）就是出厂值，而且**不许顺手创建文件**。"""
        values = us.load(self.root)
        self.assertEqual(dict(values), us.DEFAULTS)
        self.assertEqual(values.warning, "")
        self.assertFalse(us.path_for(self.root).exists(),
                         msg="只是读一下就把文件造出来了")

    def test_broken_json_falls_back_with_a_chinese_warning(self) -> None:
        _write(self.root, '{"offset_ms": 40')
        values = us.load(self.root)
        self.assertEqual(dict(values), us.DEFAULTS, msg="坏文件必须整体退回默认值")
        self.assertIn("JSON", values.warning)
        self.assertIn("出厂值", values.warning)

    def test_top_level_must_be_an_object(self) -> None:
        """顶层是数组/数字/字符串都算坏文件：不能让 `.get` 在半路炸掉。"""
        for payload in ("[1, 2, 3]", "42", '"user"', "null"):
            with self.subTest(payload=payload):
                _write(self.root, payload)
                values = us.load(self.root)
                self.assertEqual(dict(values), us.DEFAULTS)
                self.assertIn("对象", values.warning)

    def test_unreadable_file_warns_instead_of_raising(self) -> None:
        """`user.json` 位置上是个目录（权限/占位异常）时也只给一句警告。"""
        us.path_for(self.root).mkdir(parents=True)
        values = us.load(self.root)
        self.assertEqual(dict(values), us.DEFAULTS)
        self.assertIn("读不到", values.warning)

    def test_wrong_value_types_fall_back_key_by_key(self) -> None:
        """单个键类型不对只丢那一个键，不能把整份文件判死。"""
        _write(self.root, {
            "offset_ms": "abc",
            "ui": {"view_mode": 7},
            "practice": {"metronome_bpm": "fast", "metronome_on": "yes",
                         "loop_a": 2.5, "loop_b": [], "loop_on": 1},
            "last": {"song": 42, "mode": ["practice"]},
        })
        self.assertEqual(dict(us.load(self.root)), us.DEFAULTS)

    def test_good_values_survive_next_to_bad_ones(self) -> None:
        _write(self.root, {"offset_ms": 33.0, "ui": {"view_mode": "split"},
                           "practice": {"metronome_bpm": "x"}})
        values = us.load(self.root)
        self.assertEqual(values["offset_ms"], 33.0)
        self.assertEqual(values["ui.view_mode"], "split")
        self.assertEqual(values["practice.metronome_bpm"], us.DEFAULTS["practice.metronome_bpm"])

    def test_defaults_argument_is_used_and_sanitized(self) -> None:
        """出厂值也可以来自 dev.json，但它自己同样要过夹紧（dev.json 也是手改的）。"""
        values = us.load(self.root, defaults={
            "offset_ms": 25.0,
            "ui.view_mode": "bogus",
            "practice.metronome_bpm": 500,
        })
        self.assertEqual(values["offset_ms"], 25.0)
        self.assertEqual(values["ui.view_mode"], "merged")
        self.assertEqual(values["practice.metronome_bpm"], us.BPM_MAX)

    def test_user_file_wins_over_the_factory_defaults(self) -> None:
        _write(self.root, {"offset_ms": 12.0})
        values = us.load(self.root, defaults={"offset_ms": 25.0})
        self.assertEqual(values["offset_ms"], 12.0)


# ---------------------------------------------------------------------------
# ② 白名单：读到丢、写也不写
# ---------------------------------------------------------------------------

class WhitelistTest(TempRootTest):
    def test_whitelist_and_defaults_describe_the_same_ten_keys(self) -> None:
        self.assertEqual(len(us.WHITELIST), 10)
        self.assertEqual(tuple(us.DEFAULTS), us.WHITELIST,
                         msg="默认值表的顺序与白名单不一致，对账会看花眼")
        for path in us.WHITELIST:
            self.assertEqual(path.count(".") <= 1, True, msg=f"只允许一层分组：{path}")

    def test_unknown_keys_in_the_file_are_dropped(self) -> None:
        """手写错的键（或将来删掉的键）不许变成一个"生效值"。"""
        _write(self.root, {
            "offset": 99,                                   # 少写一个 _ms
            "evil": {"nested": True},
            "ui": {"view_mode": "split", "theme": "dark"},
            "practice": {"bogus": 1},
        })
        values = us.load(self.root)
        self.assertEqual(set(values), set(us.WHITELIST))
        self.assertEqual(values["ui.view_mode"], "split")
        self.assertNotIn("offset", values)
        self.assertNotIn("ui.theme", values)

    def test_save_refuses_an_unknown_only_patch(self) -> None:
        ok, reason = us.save(self.root, {"evil": 1, "ui.theme": "dark"})
        self.assertFalse(ok)
        self.assertIn("白名单", reason)
        self.assertFalse(us.path_for(self.root).exists(),
                         msg="一个键都没通过白名单，却还是把文件建出来了")

    def test_save_writes_known_keys_and_drops_the_rest(self) -> None:
        ok, reason = us.save(self.root, {"evil": 1, "offset_ms": 12.0})
        self.assertTrue(ok, msg=reason)
        disk = _disk(self.root)
        self.assertNotIn("evil", disk)
        self.assertEqual(disk["offset_ms"], 12.0)

    def test_sanitize_is_the_single_gate_for_read_and_write(self) -> None:
        """读写共用一张表：写进去的东西一定能被自己读回来。"""
        us.save(self.root, {"practice.metronome_bpm": 96, "practice.metronome_on": True})
        self.assertEqual(us.load(self.root)["practice.metronome_bpm"], 96)


# ---------------------------------------------------------------------------
# ③ 夹紧：能修的就修，修不了的丢掉
# ---------------------------------------------------------------------------

class ClampTest(TempRootTest):
    def test_offset_is_clamped_to_pm_200ms(self) -> None:
        for wanted, expected in ((9999, us.OFFSET_LIMIT_MS), (-9999, -us.OFFSET_LIMIT_MS),
                                 (12.5, 12.5), (0, 0.0)):
            with self.subTest(wanted=wanted):
                us.save(self.root, {"offset_ms": wanted})
                self.assertEqual(us.load(self.root)["offset_ms"], expected)

    def test_bpm_is_clamped_to_the_same_range_as_the_ui_dial(self) -> None:
        """落盘范围必须与界面 −/+ 的档位一致，否则存进去的值读回来会被界面改掉。"""
        self.assertEqual((us.BPM_MIN, us.BPM_MAX), (METRONOME_MIN_BPM, METRONOME_MAX_BPM))
        for wanted, expected in ((0, us.BPM_MIN), (1, us.BPM_MIN), (999, us.BPM_MAX),
                                 (96, 96)):
            with self.subTest(wanted=wanted):
                us.save(self.root, {"practice.metronome_bpm": wanted})
                self.assertEqual(us.load(self.root)["practice.metronome_bpm"], expected)

    def test_loop_indices_must_stay_inside_the_keyboard(self) -> None:
        last = NUM_KEYS - 1
        for first, second in ((0, last), (3, 9)):
            with self.subTest(interval=(first, second)):
                us.reset(self.root)
                us.save(self.root, {"practice.loop_a": first, "practice.loop_b": second})
                values = us.load(self.root)
                self.assertEqual((values["practice.loop_a"], values["practice.loop_b"]),
                                 (first, second))
        # 越界的那一端单独丢，另一端还好的照留（"设A"本来就可以先点）：
        for first, second, expected in ((NUM_KEYS, NUM_KEYS, (None, None)),
                                        (0, NUM_KEYS, (0, None)),
                                        (-1, 5, (None, 5))):
            with self.subTest(interval=(first, second)):
                _write(self.root, {"practice": {"loop_a": first, "loop_b": second}})
                values = us.load(self.root)
                self.assertEqual((values["practice.loop_a"], values["practice.loop_b"]),
                                 expected, msg="越界下标留下来了")

    def test_a_greater_than_b_drops_both_ends(self) -> None:
        """A 越过 B 的区间没有意义；留半截比全丢更容易让人以为"已经设好了"。"""
        _write(self.root, {"practice": {"loop_a": 9, "loop_b": 3}})
        values = us.load(self.root)
        self.assertIsNone(values["practice.loop_a"])
        self.assertIsNone(values["practice.loop_b"])

    def test_loop_switch_is_ignored_without_a_full_interval(self) -> None:
        _write(self.root, {"practice": {"loop_on": True, "loop_a": 3}})
        self.assertFalse(us.load(self.root)["practice.loop_on"])

    def test_single_end_is_still_remembered(self) -> None:
        """「设A」可以先点（B 还没设）：这只是半截状态，不是错误状态。"""
        us.save(self.root, {"practice.loop_a": 4, "practice.loop_b": None})
        values = us.load(self.root)
        self.assertEqual(values["practice.loop_a"], 4)
        self.assertIsNone(values["practice.loop_b"])

    def test_song_title_must_be_a_short_string(self) -> None:
        for value, expected in ((" 小星星 ", "小星星"),
                                ("x" * us.SONG_TITLE_MAX, "x" * us.SONG_TITLE_MAX)):
            with self.subTest(value=str(value)[:12]):
                us.reset(self.root)
                us.save(self.root, {"last.song": value})
                self.assertEqual(us.load(self.root)["last.song"], expected)
        for value in ("x" * (us.SONG_TITLE_MAX + 1), 42, "", "   "):
            with self.subTest(value=str(value)[:12]):
                _write(self.root, {"last": {"song": value}})
                self.assertIsNone(us.load(self.root)["last.song"])

    def test_unknown_mode_is_dropped_not_guessed(self) -> None:
        us.save(self.root, {"last.mode": "free"})
        self.assertEqual(us.load(self.root)["last.mode"], "free")
        _write(self.root, {"last": {"mode": "kiosk"}})
        self.assertEqual(us.load(self.root)["last.mode"], "practice")

    def test_an_invalid_value_does_not_wipe_the_good_one_on_disk(self) -> None:
        """写非法值 = 这次没写：盘上那个还好的值不该被顺手抹掉。"""
        us.save(self.root, {"practice.metronome_bpm": 96})
        ok, reason = us.save(self.root, {"practice.metronome_bpm": "fast", "evil": 1})
        self.assertFalse(ok)
        self.assertIn("白名单", reason)
        self.assertEqual(us.load(self.root)["practice.metronome_bpm"], 96)

    def test_bool_fields_are_strict_booleans(self) -> None:
        """`"yes"` / `1` 不是布尔：宁可退回默认，也不要把字符串当开关。"""
        _write(self.root, {"practice": {"metronome_on": "yes"}, "offset_ms": True})
        values = us.load(self.root)
        self.assertFalse(values["practice.metronome_on"])
        self.assertEqual(values["offset_ms"], 0.0, msg="True 被当成 1ms 读进来了")


# ---------------------------------------------------------------------------
# ④ 写盘：原子、可识别、失败有话说
# ---------------------------------------------------------------------------

class WriteTest(TempRootTest):
    def test_file_carries_a_version_field(self) -> None:
        self.assertTrue(us.save(self.root, {"offset_ms": 1.0})[0])
        disk = _disk(self.root)
        self.assertEqual(disk["_version"], us.VERSION)
        self.assertEqual(next(iter(disk)), "_version", msg="_version 该在最前面，用肉眼就能看到")

    def test_successful_write_leaves_no_temp_file(self) -> None:
        us.save(self.root, {"offset_ms": 1.0})
        self.assertEqual(list(us.path_for(self.root).parent.glob("*.tmp")), [])

    def test_replace_failure_keeps_the_old_file_and_cleans_up(self) -> None:
        """崩溃点选在 `os.replace` 之前：旧文件必须完好，`.tmp` 必须没有残留。"""
        us.save(self.root, {"offset_ms": 24.0})
        before = us.path_for(self.root).read_text(encoding="utf-8")
        with mock.patch.object(us.os, "replace", side_effect=OSError("disk gone")):
            ok, reason = us.save(self.root, {"offset_ms": 55.0})
        self.assertFalse(ok)
        self.assertIn("没能保存", reason)
        self.assertEqual(us.path_for(self.root).read_text(encoding="utf-8"), before,
                         msg="写失败了，旧文件却被改掉了")
        self.assertEqual(list(us.path_for(self.root).parent.glob("*.tmp")), [],
                         msg="写失败留下半截 .tmp，下次会误导人")
        self.assertEqual(us.load(self.root)["offset_ms"], 24.0)

    def test_write_failure_never_raises(self) -> None:
        """`config` 位置上是个文件：连目录都建不出来，也只返回中文原因。"""
        (self.root / "config").write_text("not a directory", encoding="utf-8")
        ok, reason = us.save(self.root, {"offset_ms": 10.0})
        self.assertFalse(ok)
        self.assertIn("设置没能保存", reason)
        self.assertIn("仍在当前会话里生效", reason)

    def test_broken_file_is_replaced_by_the_next_save(self) -> None:
        _write(self.root, "definitely not json")
        self.assertTrue(us.save(self.root, {"offset_ms": 7.0})[0])
        self.assertEqual(us.load(self.root)["offset_ms"], 7.0)
        self.assertEqual(us.load(self.root).warning, "")


# ---------------------------------------------------------------------------
# ⑤ 往返 / 合并 / 恢复默认
# ---------------------------------------------------------------------------

class RoundTripTest(TempRootTest):
    def test_every_whitelisted_key_survives_a_round_trip(self) -> None:
        wanted = {
            "offset_ms": -38.5,
            "ui.view_mode": "split",
            "practice.metronome_bpm": 152,
            "practice.metronome_on": True,
            "practice.loop_a": 3,
            "practice.loop_b": 7,
            "practice.loop_on": True,
            "last.song": "小星星",
            "last.mode": "teaching",
            "scores": {"小星星": {"best": 12, "plays": 3, "total": 14}},
        }
        ok, reason = us.save(self.root, wanted)
        self.assertTrue(ok, msg=reason)
        self.assertEqual(dict(us.load(self.root)), wanted)

    def test_save_merges_instead_of_overwriting(self) -> None:
        """只改了速度，就不该把上一轮量出来的偏移一起抹掉。"""
        us.save(self.root, {"offset_ms": 41.0})
        us.save(self.root, {"practice.metronome_bpm": 88})
        values = us.load(self.root)
        self.assertEqual(values["offset_ms"], 41.0)
        self.assertEqual(values["practice.metronome_bpm"], 88)

    def test_reset_deletes_the_file(self) -> None:
        us.save(self.root, {"offset_ms": 41.0})
        ok, reason = us.reset(self.root)
        self.assertTrue(ok, msg=reason)
        self.assertFalse(us.path_for(self.root).exists())
        self.assertEqual(dict(us.load(self.root)), us.DEFAULTS)

    def test_reset_is_idempotent(self) -> None:
        self.assertEqual(us.reset(self.root), (True, ""))
        self.assertEqual(us.reset(self.root), (True, ""))

    def test_reset_also_sweeps_a_stray_temp_file(self) -> None:
        tmp = us.path_for(self.root).with_name("user.json" + us.TMP_SUFFIX)
        tmp.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text("{}", encoding="utf-8")
        us.reset(self.root)
        self.assertFalse(tmp.exists())

    def test_path_points_into_config(self) -> None:
        self.assertEqual(us.path_for(ROOT), REAL_USER_FILE)


class RealPathGuardTest(unittest.TestCase):
    def test_this_file_never_touches_the_real_user_settings(self) -> None:
        """整份测试跑下来，仓库里那份 `user.json` 的指纹必须一个字节都没变。

        写盘全部走注入的根目录；这条断言是那个约定的守门人——一旦有人图省事
        调了不带 root 的版本（或默认根目录写成仓库），指纹就会变，立刻红。
        注意它**不要求文件不存在**：开发机上有 `config/user.json` 是正常状态
        （真人跑过 App 就会生成），拿"不存在"当守卫会误伤作者本人。
        """
        after = real_user_snapshot()
        self.assertEqual(
            after, REAL_BEFORE,
            msg=(f"测试改动了真实的设置文件：{REAL_USER_FILE}\n"
                 f"  之前 {REAL_BEFORE} → 现在 {after}\n"
                 "  （如果是你自己开着 App 让它自动保存，重跑一次即可）"))



if __name__ == "__main__":
    unittest.main()
