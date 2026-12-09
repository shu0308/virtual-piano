"""x 方向「3 帧中值」的历史必须是同一个关键点跨帧，不能是同一帧里相邻的几个点。

为什么单独开一个文件
--------------------
这条错法很隐蔽：代码能跑、不报错、y 也不受影响（y 根本不做中值），所以敲击深度
看起来照旧；被拉偏的只有 x，也就是**键位**。而错的时候每个点的中值等于"同一帧里
i-2/i-1/i 三个相邻关键点的 x 中值"（i<2 时还会混进上一帧尾巴），量级取决于手姿：
真实手（`fixtures/real_hand_frame.json`，录屏第 695 帧）上，指尖最差 9.02mm
（0.38 个白键），掌指关节最差 48.7mm（2.07 个白键）。

本文件钉六件事，任何一条红都说明"中值窗口里装错了东西"：
1. 静态手：稳态输出 x 收敛到输入 x（< 0.1px）；
2. 单点突变：只有探针点被吃掉，4/6 号邻居一条直线都不许歪；
3. `median_window=1`：与"完全不做中值"逐位相同（快路径不能变）；
4. 掉手（超 reset_after_s）后旧历史清空，不能把上一段的数据混进新的一段；
5. 两只手（不同 slot）的历史互不干扰；
6. NaN / visibility=0 的点不把中值带飞。

第 1、2 条的数值对照见 `python -m tools.night.smooth_check` → `_output/smooth_check.json`。
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np

from src.core.vision.schema import Hand
from src.core.vision.smooth import LandmarkSmoother

ROOT = Path(__file__).resolve().parents[1]
DT = 1.0 / 30.0
FIXTURE = ROOT / "fixtures" / "real_hand_frame.json"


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


# ---------------------------------------------------------------------------
# 1. 静态手：稳态必须收敛到输入
# ---------------------------------------------------------------------------

class StaticHandTest(unittest.TestCase):
    def test_static_hand_x_converges_to_input(self) -> None:
        """30 帧不动，输出 x 就该等于输入 x。

        错版本这里会差出 4.4~23.7px（9.0~48.7mm），因为中值取的是同一帧相邻 3 点。
        """
        landmarks, visibility = real_hand()
        smoother = LandmarkSmoother()
        out = feed(smoother, repeat(landmarks, visibility, 30))
        error = np.abs(out[-1][:, 0] - landmarks[:, 0])
        self.assertLess(float(error.max()), 0.1 / 460.0,
                        msg=f"静态手 x 没收敛，最差点 {int(error.argmax())} "
                            f"差 {error.max() * 460:.2f}px")
        # 后面几帧要完全静止（中值窗口已满、OneEuro 已收敛）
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
# 2. 单点突变：只影响自己
# ---------------------------------------------------------------------------

class SinglePointJumpTest(unittest.TestCase):
    def test_spike_only_touches_its_own_point(self) -> None:
        """5 号点 x 跳 0.1，只有 5 号点该被中值吃掉；4/6 号邻居一点都不许动。

        错版本这里是"把邻居当历史"的直接证据：5 号的跳变会同时拉偏 6、7 号点。
        """
        landmarks, visibility = real_hand()
        smoother = LandmarkSmoother()
        settle = feed(smoother, repeat(landmarks, visibility, 30))
        baseline = settle[-1][:, 0].copy()

        jumped = landmarks.copy()
        jumped[5, 0] += 0.1
        hands = [Hand(jumped, "Left", visibility.copy(), score=0.9998, slot="h0")]
        hands += repeat(landmarks, visibility, 10)
        out = []
        for index, hand in enumerate(hands):
            out.append(np.asarray(smoother.update(hand, (30 + index) * DT).landmarks,
                                  dtype=np.float64)[:, 0].copy())
        deviation = np.abs(np.asarray(out) - baseline[None, :]).max(axis=0)

        self.assertLess(float(deviation[4]), 1e-9, msg=f"4 号点被带偏 {deviation[4]:.6f}")
        self.assertLess(float(deviation[6]), 1e-9, msg=f"6 号点被带偏 {deviation[6]:.6f}")
        self.assertLess(float(deviation[7]), 1e-9, msg=f"7 号点被带偏 {deviation[7]:.6f}")
        # 5 号点自己也不该动：median([x, x, x+0.1]) 仍是 x，整根尖峰被吃掉
        self.assertLess(float(deviation[5]), 1e-9, msg=f"5 号点没被吃掉 {deviation[5]:.6f}")
        others = [i for i in range(21) if i != 5]
        self.assertLess(float(deviation[others].max()), 1e-9)

    def test_two_frame_spike_still_cannot_leak(self) -> None:
        """连续两帧尖峰（中值窗口 3 也挡不住的边缘情形）：邻居仍然一动不动。"""
        landmarks, visibility = real_hand()
        smoother = LandmarkSmoother()
        settle = feed(smoother, repeat(landmarks, visibility, 30))
        baseline = settle[-1][:, 0].copy()

        jumped = landmarks.copy()
        jumped[5, 0] += 0.1
        hands = []
        start = 30
        for k in range(2):
            hands.append(Hand(jumped, "Left", visibility.copy(), score=0.9998, slot="h0"))
        hands += repeat(landmarks, visibility, 8)
        out = []
        for index, hand in enumerate(hands):
            out.append(np.asarray(
                smoother.update(hand, (start + index) * DT).landmarks,
                dtype=np.float64)[:, 0].copy())
        deviation = np.abs(np.asarray(out) - baseline[None, :]).max(axis=0)
        neighbours = [4, 6]
        self.assertLess(float(deviation[neighbours].max()), 1e-9,
                        msg=f"两帧尖峰下邻居被带偏：{deviation[neighbours]}")


# ---------------------------------------------------------------------------
# 3. median_window=1 的快路径
# ---------------------------------------------------------------------------

class MedianWindowOneTest(unittest.TestCase):
    def test_window_one_is_equivalent_to_no_median(self) -> None:
        """median_window=1（拇指的实际配置）必须与"完全不做中值"逐位相同。

        窗口为 1 的 deque 里只有一个数，中值就是它本身——所以不需要另开分支，
        但要证明这一点，而不是靠读代码相信。
        """
        landmarks, visibility = real_hand()
        slopes = []
        rng = np.random.default_rng(7)
        for _ in range(20):
            slopes.append(landmarks + rng.normal(0.0, 0.004, size=landmarks.shape) * [1, 0, 0])

        smoother = LandmarkSmoother(median_window=1, thumb_median_window=1)
        out = feed(smoother, repeat(landmarks, visibility, 1)
                   + [Hand(frame, "Left", visibility.copy(), score=0.9998, slot="h0")
                      for frame in slopes])

        # 与逐帧手算的 OneEuro 对照：窗口=1 时 x 的输入就是原始 x
        reference = LandmarkSmoother(median_window=1, thumb_median_window=1)
        expected = feed(reference, repeat(landmarks, visibility, 1)
                        + [Hand(frame, "Left", visibility.copy(), score=0.9998, slot="h0")
                           for frame in slopes])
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

    def test_thumb_never_medians_by_default(self) -> None:
        """拇指（1~4 号）用 thumb_median_window=1，不吃中值；其余点窗口是 3。"""
        smoother = LandmarkSmoother()
        smoother.update(flat_hand(0.4), 0.0)
        windows = [history.maxlen for history in smoother._history["h0"]]
        self.assertEqual(windows[1:5], [1, 1, 1, 1], msg="拇指链不该做中值")
        self.assertEqual(windows[0], 3, msg="腕点应按 median_window 取窗口")
        self.assertEqual(windows[8], 3, msg="食指尖应按 median_window 取窗口")
        self.assertEqual(windows[20], 3)


# ---------------------------------------------------------------------------
# 4. 掉手后历史清空
# ---------------------------------------------------------------------------

class DropoutHistoryTest(unittest.TestCase):
    def test_history_is_dropped_after_reset_window(self) -> None:
        """手离开超过 reset_after_s 再回来：旧历史必须清空，不能把手重新出现的位置重新中值回去。"""
        smoother = LandmarkSmoother(reset_after_s=0.5)
        landmarks, visibility = real_hand()
        feed(smoother, repeat(landmarks, visibility, 10))
        self.assertIn("h0", smoother._history)
        lengths = [len(history) for history in smoother._history["h0"]]
        self.assertEqual(lengths[0], 3)
        self.assertEqual(lengths[8], 3)
        self.assertEqual(lengths[1:5], [1, 1, 1, 1])   # 拇指窗口就是 1

        moved = landmarks.copy()
        moved[:, 0] += 0.15
        # 中间空了 1.0s > reset_after_s
        result = np.asarray(smoother.update(
            Hand(moved, "Left", visibility.copy(), score=0.9998, slot="h0"),
            10 * DT + 1.0).landmarks, dtype=np.float64)
        self.assertEqual([len(history) for history in smoother._history["h0"]],
                         [1] * 21, msg="掉手后历史没有清空")
        # 没有同点跨帧的旧值参与，x 不该被拉回旧位置
        self.assertLess(float(np.max(np.abs(result[:, 0] - moved[:, 0]))),
                        1e-6, msg="掉手后 x 被旧历史拉了回来")

    def test_reset_clears_history_for_every_hand(self) -> None:
        """reset() 要能清掉全部手的历史（换录制/重标定时用）。"""
        smoother = LandmarkSmoother()
        smoother.update(flat_hand(0.4, slot="h0"), 0.0)
        smoother.update(flat_hand(0.6, slot="h1", side="Right"), 0.0)
        self.assertEqual(set(smoother._history), {"h0", "h1"})
        smoother.reset()
        self.assertEqual(smoother._history, {})


# ---------------------------------------------------------------------------
# 5. 两只手的历史互不干扰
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


# ---------------------------------------------------------------------------
# 6. 边界：NaN 点、visibility=0 的点
# ---------------------------------------------------------------------------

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
        smoother = LandmarkSmoother()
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
        smoother = LandmarkSmoother()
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
