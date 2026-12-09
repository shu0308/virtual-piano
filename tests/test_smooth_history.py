"""x 方向中值窗口：历史必须是同一个关键点跨帧，且默认值只有一处来源。

为什么单独开一个文件
--------------------
这条错法很隐蔽：代码能跑、不报错、y 也不受影响（y 根本不做中值），所以敲击深度
看起来照旧；被拉偏的只有 x，也就是**键位**。而错的时候每个点的中值等于"同一帧里
i-2/i-1/i 三个相邻关键点的 x 中值"（i<2 时还会混进上一帧尾巴），量级取决于手姿：
真实手（`fixtures/real_hand_frame.json`，录屏第 695 帧）上，指尖最差 9.02mm
（0.38 个白键），掌指关节最差 48.7mm（2.07 个白键）。

第 16 轮改了一件事：**默认窗口从 3 改成 1（关掉中值）**，依据见
`docs/NIGHT_SHIFT_20261208.md` §13 与 `_output/median_study.json`
（四档实测：窗口 ≥3 一个键都没救回，代价却是 +1 帧滞后、少 2 个事件、多 1 个错键）。
所以本文件的断言分两类，**不能混**：

- 「机制」类：一律**显式传窗口**（`median_window=3/5/2`）。它们钉的是代码路径对不对，
  与默认值无关——哪天默认值再变，这些断言照样该绿。
- 「默认值」类：读 `config/dev.json` 断言，钉住"两处默认各说各话"这类漂移。

本文件钉这些事，任何一条红都说明"中值窗口这一层坏了"：
1. 静态手：**任何窗口**下稳态 x 都收敛到输入（~0.1px）；
2. `median_window=1`：送进 One-Euro 的就是原始 x，一个数都不许改（等价于直通）；
3. `median_window=2`：只是两点平均（尖峰减半穿过），不是尖峰抑制；
4. `median_window=3/5`：单帧尖峰被完全吃掉，邻居与无关点一位都不许动；
5. 窗口改变不会漏历史：每点 deque 长度恒等于窗口，掉手/换手/`reset()` 都清干净；
6. 默认值、以及每个调用点的 `.get("median_window", N)` 兜底值，都必须等于配置；
7. 滞后随窗口增长（D 段代价的可回归版本）；
8. 两只手（不同 slot）的历史互不干扰；NaN / visibility=0 不把中值带飞。

数值对照见 `python -m tools.night.smooth_check`（机制）与
`python -m tools.night.median_study`（四档取舍）。
"""

from __future__ import annotations

import inspect
import json
import re
import unittest
from pathlib import Path

import numpy as np

from src.core.vision.schema import Hand
from src.core.vision.smooth import LandmarkSmoother, OneEuroFilter, VisionSmoother

ROOT = Path(__file__).resolve().parents[1]
DT = 1.0 / 30.0
FIXTURE = ROOT / "fixtures" / "real_hand_frame.json"
CONFIG = ROOT / "config" / "dev.json"
# 换算与 `smooth_check` / `median_study` 同一把尺（这段录屏 460px 宽）
FRAME_WIDTH_PX = 460.0


def real_hand() -> tuple[np.ndarray, np.ndarray]:
    """录屏里某一帧真实手的 21×3 归一化坐标 + visibility（见 fixture 的 provenance）。"""
    data = json.loads(FIXTURE.read_text(encoding="utf-8"))
    return (np.asarray(data["landmarks"], dtype=np.float64),
            np.asarray(data["visibility"], dtype=np.float64))


def flat_hand(x: float = 0.4, y: float = 0.5, *, slot: str | None = "h0",
              visibility: float = 1.0, side: str = "Left") -> Hand:
    """21 个点全落在 (x, y) 的手：便于算“中值到底取的是谁”。"""
    landmarks = np.zeros((21, 3), dtype=np.float64)
    landmarks[:, 0] = x
    landmarks[:, 1] = y
    visibility_array = np.full(21, visibility, dtype=np.float64)
    return Hand(landmarks, side, visibility_array, score=0.99, slot=slot)


def feed(smoother: LandmarkSmoother, hands: list[Hand]) -> np.ndarray:
    """按 30fps 依次喂进去，返回每帧的输出 (帧, 21, 2)。"""
    out = []
    for index, hand in enumerate(hands):
        out.append(np.asarray(smoother.update(hand, index * DT).landmarks,
                              dtype=np.float64)[:, :2].copy())
    return np.asarray(out)


def repeat(landmarks: np.ndarray, visibility: np.ndarray, frames: int,
           slot: str | None = "h0", side: str = "Left") -> list[Hand]:
    return [Hand(landmarks.copy(), side, visibility.copy(), score=0.9998, slot=slot)
            for _ in range(frames)]


def spike_run(window: int, *, probe: int = 5, jump: float = 0.1,
              settle: int = 10) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """静止 30 帧 → 探针跳一下 → 回归静止；返回 (每帧输出x, 基线x, 每帧偏差)。"""
    landmarks, visibility = real_hand()
    smoother = LandmarkSmoother(median_window=window, thumb_median_window=1)
    baseline = feed(smoother, repeat(landmarks, visibility, 30))[-1][:, 0].copy()
    jumped = landmarks.copy()
    jumped[probe, 0] += jump
    hands = [Hand(jumped, "Left", visibility.copy(), score=0.9998, slot="h0")]
    hands += repeat(landmarks, visibility, settle)
    out = []
    for index, hand in enumerate(hands):
        out.append(np.asarray(smoother.update(hand, (30 + index) * DT).landmarks,
                              dtype=np.float64)[:, 0].copy())
    out = np.asarray(out)
    return out, baseline, np.abs(out - baseline[None, :])


# ---------------------------------------------------------------------------
# 1. 静态手：任何窗口下稳态都要收敛到输入
# ---------------------------------------------------------------------------

class StaticHandTest(unittest.TestCase):
    def test_static_hand_x_converges_for_every_window(self) -> None:
        """30 帧不动，输出 x 就该等于输入 x——**四档都要**。

        中值窗无论多大，静止输入下窗口里装的都是同一个数，中值就是它本身；
        所以任何窗口在这里都不许有稳态偏差。错版本（把邻居当历史）会差出
        4.4~23.7px（9.0~48.7mm），与窗口无关，因为错的是"窗口里装了什么"。
        """
        landmarks, visibility = real_hand()
        for window in (1, 2, 3, 5):
            with self.subTest(window=window):
                smoother = LandmarkSmoother(median_window=window)
                out = feed(smoother, repeat(landmarks, visibility, 30))
                error = np.abs(out[-1][:, 0] - landmarks[:, 0])
                self.assertLess(float(error.max()), 0.1 / FRAME_WIDTH_PX,
                                msg=f"窗口 {window} 静态手 x 没收敛，最差点 "
                                    f"{int(error.argmax())} 差 {error.max() * FRAME_WIDTH_PX:.2f}px")
                self.assertLess(float(np.max(np.ptp(out[-5:], axis=0))), 1e-9)

    def test_flat_hand_is_bit_identical_to_input(self) -> None:
        """21 点 x 全相同的手：无论取空间中值还是跨帧中值都是同一个数，输出不该被拉偏。"""
        smoother = LandmarkSmoother()
        out = feed(smoother, [flat_hand(0.4) for _ in range(10)])
        np.testing.assert_allclose(out[-1][:, 0], np.full(21, 0.4), atol=1e-7)
        self.assertEqual(float(np.ptp(out[-1][:, 0])), 0.0)

    def test_y_is_not_medianed(self) -> None:
        """y 不做中值（否则敲击速度会被削掉）。单帧下压必须原样穿过。"""
        smoother = LandmarkSmoother()
        base = flat_hand(0.4, y=0.5)
        feed(smoother, [base for _ in range(8)])
        pressed = flat_hand(0.4, y=0.55)
        result = smoother.update(pressed, 8 * DT)
        # 第一帧就要动起来（中值滞后为 0），且方向向下
        self.assertGreater(float(np.asarray(result.landmarks)[8, 1]), 0.5)


# ---------------------------------------------------------------------------
# 2. 窗口 = 1：中值分支不改输入（直通）
# ---------------------------------------------------------------------------

class MedianWindowOneTest(unittest.TestCase):
    def test_window_one_feeds_raw_x_into_one_euro(self) -> None:
        """`median_window=1` 时送进 One-Euro 的 x 必须**逐位等于原始 x**。

        怎么证明"送进去的是什么"：One-Euro 的内部状态 `_x_prev` 只由它收到的输入
        决定，所以拿一个独立构造的 `OneEuroFilter` 逐帧喂原始 x，比较 21 个点的
        终态即可。`max_step=10` 让单帧位移钳制不参与（否则它会改掉输出），
        visibility 全 1 时降权分支权重为 1、不改数值。

        这条是"窗口=1 等价于没有中值"的实现级证据，不是靠读代码相信：
        窗口为 1 的 deque 里只有一个数，中值就是它本身。
        """
        landmarks, visibility = real_hand()
        rng = np.random.default_rng(7)
        frames = [landmarks + rng.normal(0.0, 0.004, size=landmarks.shape) * [1, 0, 0]
                  for _ in range(25)]

        smoother = LandmarkSmoother(median_window=1, thumb_median_window=1, max_step=10.0)
        hands = [Hand(frame, "Left", visibility.copy(), score=0.9998, slot="h0")
                 for frame in frames]
        for index, hand in enumerate(hands):
            smoother.update(hand, index * DT)

        # 参照物喂的是**平滑器真正看到的那份坐标**：`Hand` 会把关键点存成 float32，
        # 这一点不复制过来，比较的就成了"float64 原始值 vs float32 舍入值"。
        reference = [OneEuroFilter(2.5, 8.0, 1.0) for _ in range(21)]
        for index, hand in enumerate(hands):
            stored = np.asarray(hand.landmarks, dtype=np.float64)
            for point in range(21):
                reference[point].call_scalar(float(stored[point, 0]), index * DT)

        fx, _fy = smoother._filters["h0"]
        for point in range(21):
            self.assertAlmostEqual(
                float(fx[point]._x_prev), float(reference[point]._x_prev), places=12,
                msg=f"{point} 号点：窗口=1 时 OneEuro 收到的不是原始 x")

        # 反向对照：同一批输入换成窗口 3，滤波器的终态必须与"原始 x"参照物不同
        # （否则上面那条断言只是"恰好也能过"，没有判别力）。
        median_smoother = LandmarkSmoother(median_window=3, thumb_median_window=1,
                                           max_step=10.0)
        for index, hand in enumerate(hands):
            median_smoother.update(hand, index * DT)
        median_fx, _ = median_smoother._filters["h0"]
        worst = max(abs(float(median_fx[point]._x_prev) - float(reference[point]._x_prev))
                    for point in range(21))
        self.assertGreater(worst, 1e-4,
                           msg="窗口 3 的终态与原始 x 参照物相同 ⇒ 参照物选错了")

    def test_window_one_is_equivalent_to_no_median(self) -> None:
        """窗口=1 与"同参数的另一份实例"逐位相同（状态不串、无隐藏分支）。"""
        landmarks, visibility = real_hand()
        rng = np.random.default_rng(7)
        slopes = []
        for _ in range(20):
            slopes.append(landmarks + rng.normal(0.0, 0.004, size=landmarks.shape) * [1, 0, 0])

        hands = repeat(landmarks, visibility, 1) + [
            Hand(frame, "Left", visibility.copy(), score=0.9998, slot="h0")
            for frame in slopes]
        out = feed(LandmarkSmoother(median_window=1, thumb_median_window=1), hands)
        expected = feed(LandmarkSmoother(median_window=1, thumb_median_window=1), hands)
        np.testing.assert_array_equal(out, expected)

    def test_window_one_lets_every_spike_through(self) -> None:
        """窗口=1 时尖峰不该被吃掉——这正是"中值确实生效于 x"的反向证明。"""
        landmarks, visibility = real_hand()
        smoother = LandmarkSmoother(median_window=1, thumb_median_window=1)
        feed(smoother, repeat(landmarks, visibility, 10))
        before = float(np.asarray(
            smoother.update(repeat(landmarks, visibility, 1)[0], 10 * DT).landmarks)[5, 0])

        jumped = landmarks.copy()
        jumped[5, 0] += 0.1
        after = float(np.asarray(
            smoother.update(Hand(jumped, "Left", visibility.copy(), score=0.9998,
                                 slot="h0"), 11 * DT).landmarks)[5, 0])
        self.assertGreater(after - before, 1e-4,
                           msg="窗口=1 时尖峰本应直接进入 OneEuro")

    def test_thumb_window_is_one_even_when_main_window_is_three(self) -> None:
        """拇指（1~4 号）用自己的窗口；主窗口设 3 时它仍是 1。"""
        smoother = LandmarkSmoother(median_window=3)
        smoother.update(flat_hand(0.4), 0.0)
        windows = [history.maxlen for history in smoother._history["h0"]]
        self.assertEqual(windows[1:5], [1, 1, 1, 1], msg="拇指链不该做中值")
        self.assertEqual(windows[0], 3, msg="腕点应按 median_window 取窗口")
        self.assertEqual(windows[8], 3, msg="食指尖应按 median_window 取窗口")
        self.assertEqual(windows[20], 3)


# ---------------------------------------------------------------------------
# 3. 窗口 = 2：两点平均，不是尖峰抑制
# ---------------------------------------------------------------------------

class MedianWindowTwoTest(unittest.TestCase):
    def test_window_two_averages_instead_of_rejecting_the_spike(self) -> None:
        """窗口=2 的中值是两个数的**平均**：尖峰只减半，不是被剔除。

        这是 `median_window=2` 在四档实测里"两头不讨好"的根：它拿不到尖峰抑制
        （窗口=3 才 100%），却已经付出滞后与事件损失。用中值历史里的内容直接钉住。
        """
        landmarks, visibility = real_hand()
        smoother = LandmarkSmoother(median_window=2, thumb_median_window=1)
        feed(smoother, repeat(landmarks, visibility, 10))
        jumped = landmarks.copy()
        jumped[5, 0] += 0.1
        smoother.update(Hand(jumped, "Left", visibility.copy(), score=0.9998, slot="h0"),
                        10 * DT)
        window_values = list(smoother._history["h0"][5])
        self.assertEqual(len(window_values), 2)
        # 容差 1e-8：中值是 (a+b)/2，与 a+0.05 只差 float64 的舍入（~8.5e-10）
        self.assertAlmostEqual(float(np.median(window_values)),
                               float(landmarks[5, 0]) + 0.05, delta=1e-8,
                               msg="窗口=2 的中值应是两点平均（尖峰减半）")

    def test_window_two_lets_more_than_half_the_spike_through(self) -> None:
        """与窗口=3 对照：窗口=2 的探针峰值偏差必须显著大于 0（尖峰没被吃掉）。"""
        _out, _base, dev_two = spike_run(2)
        _out3, _base3, dev_three = spike_run(3)
        self.assertGreater(float(dev_two[:, 5].max()), 1e-6)
        self.assertLess(float(dev_three[:, 5].max()), 1e-9)
        self.assertGreater(float(dev_two[:, 5].max()), float(dev_three[:, 5].max()))


# ---------------------------------------------------------------------------
# 4. 窗口 = 3 / 5：单帧尖峰被吃掉，且只影响自己
# ---------------------------------------------------------------------------

class SinglePointJumpTest(unittest.TestCase):
    def test_window_three_eats_single_frame_spike(self) -> None:
        """5 号点 x 跳 0.1，只有 5 号点该被中值吃掉；4/6/7 号与其余点一位都不许动。

        这是"保留中值代码"的理由，必须可回归：`median([x, x, x+0.1]) == x`。
        第 16 轮把默认值改成 1 之后，这条仍然要绿——机制没变，只是默认不用它了。
        """
        _out, _baseline, deviation = spike_run(3)
        peak = deviation.max(axis=0)
        self.assertLess(float(peak[4]), 1e-9, msg=f"4 号点被带偏 {peak[4]:.6f}")
        self.assertLess(float(peak[6]), 1e-9, msg=f"6 号点被带偏 {peak[6]:.6f}")
        self.assertLess(float(peak[7]), 1e-9, msg=f"7 号点被带偏 {peak[7]:.6f}")
        self.assertLess(float(peak[5]), 1e-9, msg=f"5 号点没被吃掉 {peak[5]:.6f}")

    def test_window_five_also_eats_single_frame_spike(self) -> None:
        """窗口=5 同样吃掉单帧尖峰（窗口越大越"钝"，但单帧尖峰仍被完全剔除）。"""
        _out, _baseline, deviation = spike_run(5)
        peak = deviation.max(axis=0)
        self.assertLess(float(peak[5]), 1e-9, msg=f"5 号点没被吃掉 {peak[5]:.6f}")
        self.assertLess(float(peak[[4, 6, 7]].max()), 1e-9)

    def test_two_frame_spike_still_cannot_leak(self) -> None:
        """连续两帧尖峰（中值窗挡不住的边缘情形）：邻居仍然一动不动。"""
        landmarks, visibility = real_hand()
        smoother = LandmarkSmoother(median_window=3)
        baseline = feed(smoother, repeat(landmarks, visibility, 30))[-1][:, 0].copy()

        jumped = landmarks.copy()
        jumped[5, 0] += 0.1
        hands = [Hand(jumped, "Left", visibility.copy(), score=0.9998, slot="h0")
                 for _ in range(2)]
        hands += repeat(landmarks, visibility, 8)
        out = []
        for index, hand in enumerate(hands):
            out.append(np.asarray(
                smoother.update(hand, (30 + index) * DT).landmarks,
                dtype=np.float64)[:, 0].copy())
        deviation = np.abs(np.asarray(out) - baseline[None, :]).max(axis=0)
        self.assertLess(float(deviation[[4, 6]].max()), 1e-9,
                        msg=f"两帧尖峰下邻居被带偏：{deviation[[4, 6]]}")

    def test_neighbours_are_never_contaminated_for_any_window(self) -> None:
        """四档都要"只动自己"：邻居与无关点的最大偏差都必须是数值噪声级。"""
        for window in (1, 2, 3, 5):
            with self.subTest(window=window):
                _out, _baseline, deviation = spike_run(window)
                peak = deviation.max(axis=0)
                others = [index for index in range(21) if index != 5]
                self.assertLess(float(peak[others].max()), 1e-9,
                                msg=f"窗口 {window} 下别的点被带偏 {peak[others].max():.3e}")


# ---------------------------------------------------------------------------
# 5. 历史长度 / 内存：窗口变了也不许漏
# ---------------------------------------------------------------------------

class HistoryBudgetTest(unittest.TestCase):
    def test_history_is_bounded_by_window_for_every_window(self) -> None:
        """每点一条 deque、长度恒等于窗口；喂 50 帧也不会变长（内存不泄）。"""
        for window in (1, 2, 3, 5):
            with self.subTest(window=window):
                smoother = LandmarkSmoother(median_window=window)
                feed(smoother, [flat_hand(0.4) for _ in range(50)])
                lengths = [len(history) for history in smoother._history["h0"]]
                self.assertEqual(lengths[0], min(window, 50))
                self.assertEqual(lengths[8], min(window, 50))
                self.assertEqual(lengths[1:5], [1, 1, 1, 1])
                maxlens = [history.maxlen for history in smoother._history["h0"]]
                self.assertEqual(maxlens[0], window)
                self.assertEqual(maxlens[1:5], [1, 1, 1, 1])
                self.assertEqual(set(smoother._history), {"h0"})

    def test_dropout_clears_history_for_every_window(self) -> None:
        """掉手超过 reset_after_s 再回来：任何窗口下旧历史都必须清空。"""
        landmarks, visibility = real_hand()
        for window in (1, 2, 3, 5):
            with self.subTest(window=window):
                smoother = LandmarkSmoother(median_window=window, reset_after_s=0.5)
                feed(smoother, repeat(landmarks, visibility, 10))
                moved = landmarks.copy()
                moved[:, 0] += 0.15
                result = np.asarray(smoother.update(
                    Hand(moved, "Left", visibility.copy(), score=0.9998, slot="h0"),
                    10 * DT + 1.0).landmarks, dtype=np.float64)
                self.assertEqual([len(history) for history in smoother._history["h0"]],
                                 [1] * 21, msg="掉手后历史没有清空")
                self.assertEqual([history.maxlen for history in smoother._history["h0"]][0],
                                 window, msg="掉手不该改窗口容量")
                self.assertLess(float(np.max(np.abs(result[:, 0] - moved[:, 0]))), 1e-6,
                                msg="掉手后 x 被旧历史拉了回来")

    def test_reset_clears_history_for_every_hand(self) -> None:
        """reset() 要能清掉全部手的历史（换录制/重标定时用）。"""
        smoother = LandmarkSmoother()
        smoother.update(flat_hand(0.4, slot="h0"), 0.0)
        smoother.update(flat_hand(0.6, slot="h1", side="Right"), 0.0)
        self.assertEqual(set(smoother._history), {"h0", "h1"})
        smoother.reset()
        self.assertEqual(smoother._history, {})
        self.assertEqual(smoother._filters, {})
        self.assertEqual(smoother._prev, {})


# ---------------------------------------------------------------------------
# 6. 默认值只有一个来源：config/dev.json
# ---------------------------------------------------------------------------

CALL_SITES = (
    "src/app/camera_play.py",
    "tools/night/live_check.py",
    "scripts/vision_demo.py",
    "tools/night/collect_taps.py",
    "tools/night/measure_session.py",
    "tests/test_soak.py",
)


def config_window(key: str) -> int:
    vision = json.loads(CONFIG.read_text(encoding="utf-8"))["vision"]
    return int(vision[key])


class DefaultWindowTest(unittest.TestCase):
    def test_default_matches_config(self) -> None:
        """`LandmarkSmoother` / `VisionSmoother` 的默认参数必须等于配置文件里的值。

        为什么要读配置断言：这两个类有自己的默认值，`config/dev.json` 也有一份，
        应用启动时又是"config 优先、缺键才用默认"。三处各写一个数，改一处忘两处
        就会得到"配置文件说 1、直接 new 出来是 3"的分裂行为，而这个文件测的所有
        东西都以"默认值"为前提。
        """
        expected = config_window("median_window")
        self.assertEqual(
            inspect.signature(LandmarkSmoother).parameters["median_window"].default, expected)
        self.assertEqual(
            inspect.signature(VisionSmoother).parameters["median_window"].default, expected)
        self.assertEqual(LandmarkSmoother().median_window, expected)
        self.assertEqual(VisionSmoother().smoother.median_window, expected)
        self.assertEqual(LandmarkSmoother().thumb_median_window,
                         config_window("thumb_median_window"))

    def test_every_call_site_fallback_matches_config(self) -> None:
        """每个调用点的 `.get("median_window", N)` 兜底值也必须等于配置。

        调用点用"缺键就用默认"的写法，所以兜底值其实是第二份默认值。这条把它钉在
        配置上——所有引用一起改，或者一起红。
        """
        expected = config_window("median_window")
        for relative in CALL_SITES:
            path = ROOT / relative
            with self.subTest(call_site=relative):
                text = path.read_text(encoding="utf-8")
                found = re.findall(r'get\("median_window",\s*(\d+)\)', text)
                self.assertTrue(found, msg=f"{relative} 里找不到 median_window 兜底值")
                for value in found:
                    self.assertEqual(int(value), expected,
                                     msg=f"{relative} 的兜底值是 {value}，配置是 {expected}")

    def test_offline_pipeline_uses_config_window(self) -> None:
        """评测工具从配置造平滑器：窗口必须等于配置值（四档实验就是靠这条切换的）。"""
        from tools.night.live_check import _smoother_from_config  # noqa: PLC0415

        vision = json.loads(CONFIG.read_text(encoding="utf-8"))["vision"]
        smoother = _smoother_from_config(vision)
        self.assertEqual(smoother.smoother.median_window, int(vision["median_window"]))
        overridden = dict(vision, median_window=3)
        self.assertEqual(_smoother_from_config(overridden).smoother.median_window, 3)


# ---------------------------------------------------------------------------
# 7. 滞后随窗口增长（D 段代价的可回归版本）
# ---------------------------------------------------------------------------

def measure_lag(window: int, *, frames: int = 90, measure: int = 40,
                per_frame: float = 0.0024847) -> float:
    """匀速横向移动（3 键/秒），返回输出相对输入的滞后帧数（误差最小的延迟）。

    `per_frame` 就是 `median_study` D 段的 3 键/秒：3 × (23.5mm / 945.8mm) / 30。
    小数帧用抛物线插值（与工具里同一套），否则整数 argmin 会把 1.83 与 2.16 都报成 2。
    """
    visibility = np.ones(21, dtype=np.float64)
    smoother = LandmarkSmoother(median_window=window, thumb_median_window=1)
    plan = []
    for index in range(frames):
        landmarks = np.zeros((21, 3), dtype=np.float64)
        landmarks[:, 1] = 0.6
        landmarks[:, 0] = 0.30 + per_frame * index
        plan.append(landmarks)
    seq = feed(smoother, [Hand(frame, "Left", visibility.copy(), score=0.9998, slot="h0")
                          for frame in plan])
    output = seq[-measure:, 8, 0]
    truth = np.asarray([frame[8, 0] for frame in plan])[-measure:]
    errors = []
    for lag in range(0, 15):
        errors.append(float(np.mean(np.abs(output[lag:] - truth[:len(truth) - lag]))))
    best = int(np.argmin(errors))
    if 0 < best < len(errors) - 1:
        left, middle, right = errors[best - 1], errors[best], errors[best + 1]
        denom = left - 2.0 * middle + right
        if abs(denom) > 1e-15:
            return float(best + 0.5 * (left - right) / denom)
    return float(best)


class LatencyCostTest(unittest.TestCase):
    def test_lag_grows_with_window(self) -> None:
        """滞后必须随窗口单调增长，且 3 档比 1 档多约 (3-1)/2 = 1 帧。

        这是第 16 轮决策里"代价"那一半的可回归版本：`median_study` 的 D 段在同一台机器上
        实测 1.16 / 1.83 / 2.16 / 3.16 帧（3 键/秒）。这里用同一速度复算，断言趋势与
        "每多两帧窗口 ≈ 多 1 帧滞后"这条理论值，而不是把某一位小数写死。
        """
        lags = {window: measure_lag(window) for window in (1, 2, 3, 5)}
        self.assertLess(lags[1], lags[2])
        self.assertLess(lags[2], lags[3])
        self.assertLess(lags[3], lags[5])
        self.assertGreaterEqual(lags[3] - lags[1], 0.9)   # 理论 1.0 帧
        self.assertGreaterEqual(lags[5] - lags[1], 1.9)   # 理论 2.0 帧


# ---------------------------------------------------------------------------
# 8. 两只手互不干扰 / 退化输入
# ---------------------------------------------------------------------------

class TwoHandHistoryTest(unittest.TestCase):
    def test_two_slots_have_independent_history(self) -> None:
        """A 静止、B 在跳：A 的 x 一点都不能被 B 的历史带偏。"""
        smoother = LandmarkSmoother()
        for index in range(20):
            smoother.update(flat_hand(0.30, slot="h0"), index * DT)
            smoother.update(flat_hand(0.70 if index % 2 == 0 else 0.60, slot="h1"),
                            index * DT + 1e-3)
        self.assertEqual(set(smoother._history), {"h0", "h1"})
        self.assertIsNot(smoother._history["h0"][8], smoother._history["h1"][8])
        still = float(np.asarray(
            smoother.update(flat_hand(0.30, slot="h0"), 20 * DT).landmarks)[0, 0])
        self.assertAlmostEqual(still, 0.30, delta=1e-7)

    def test_single_hand_matches_two_hand_isolation(self) -> None:
        """只跑 A 与"A+B 同时跑"时，A 的输出逐位相同（真正按手解耦的判据）。"""
        landmarks, visibility = real_hand()
        alone = LandmarkSmoother()
        both = LandmarkSmoother()
        alone_out, both_out = [], []
        for index in range(15):
            alone_out.append(np.asarray(alone.update(
                Hand(landmarks, "Left", visibility.copy(), score=0.9998,
                     slot="h0"), index * DT).landmarks))
            both_out.append(np.asarray(both.update(
                Hand(landmarks, "Left", visibility.copy(), score=0.9998,
                     slot="h0"), index * DT).landmarks))
            both.update(Hand(landmarks + [0.25, 0.0, 0.0], "Right", visibility.copy(),
                             score=0.9998, slot="h1"), index * DT + 1e-3)
        for a, b in zip(alone_out, both_out):
            np.testing.assert_array_equal(a, b)


class DegenerateInputTest(unittest.TestCase):
    def test_nan_point_does_not_poison_the_median(self) -> None:
        """一个点位置是 NaN：必须只毁它自己，不能把邻居和整只手的 x 一起拖成 NaN。

        这是按点分历史与按手共用历史差别最大的一处：共用窗口时，一个 NaN 会进入
        相邻点的中值（以及之后每一帧），整只手的 x 全变 NaN；按点分开后坏数据被
        关在那一个通道里。

        不做的部分：平滑器不负责"修复" NaN。MediaPipe 正常输出不会有 NaN，凭空补值
        会把上游的烂数据伪装成好数据；所以这里只断言隔离性，不断言 9 号点自愈。
        """
        landmarks, visibility = real_hand()
        smoother = LandmarkSmoother(median_window=3)
        feed(smoother, repeat(landmarks, visibility, 10))
        baseline = np.asarray(smoother.update(
            repeat(landmarks, visibility, 1)[0], 10 * DT).landmarks,
            dtype=np.float64)[:, 0].copy()

        poisoned = landmarks.copy()
        poisoned[9, 0] = np.nan
        out = np.asarray(smoother.update(
            Hand(poisoned, "Left", visibility.copy(), score=0.9998, slot="h0"),
            11 * DT).landmarks, dtype=np.float64)
        self.assertTrue(np.all(np.isfinite(out[[i for i in range(21) if i != 9], 0])),
                        msg=f"NaN 点污染了别的关键点：{out[:, 0]}")
        neighbours = [8, 10]
        np.testing.assert_allclose(out[neighbours, 0], baseline[neighbours], atol=1e-6)
        # 只关在自己的通道里
        self.assertFalse(np.isfinite(out[9, 0]))

    def test_zero_visibility_point_is_held_not_averaged_in(self) -> None:
        """visibility=0 的点：中值照常吃这帧的读数，但输出被压向上一帧（w=0.25 下限）。

        关键是它不能把**邻居**的中值带走，也不能让整只手塌成 NaN。
        """
        landmarks, visibility = real_hand()
        smoother = LandmarkSmoother(median_window=3)
        feed(smoother, repeat(landmarks, visibility, 10))
        baseline = np.asarray(smoother.update(
            repeat(landmarks, visibility, 1)[0], 10 * DT).landmarks,
            dtype=np.float64)[:, 0].copy()

        hidden = visibility.copy()
        hidden[9] = 0.0
        jumped = landmarks.copy()
        jumped[9, 0] += 0.08
        out = np.asarray(smoother.update(
            Hand(jumped, "Left", hidden, score=0.9998, slot="h0"),
            11 * DT).landmarks, dtype=np.float64)
        self.assertTrue(np.all(np.isfinite(out[:, 0])))
        neighbours = [8, 10]
        np.testing.assert_allclose(out[neighbours, 0], baseline[neighbours], atol=1e-6)
        # 低 visibility 的点被上一帧拉住（不跟着 0.08 走满）
        self.assertLess(abs(float(out[9, 0] - baseline[9])), 0.08)


if __name__ == "__main__":
    unittest.main()
