"""摄像头降级重试的单元测试（不需要真实摄像头）。

为什么单独做：真机上“摄像头打不开”绝大多数不是没插设备，而是**打开方式**不对——
首选分辨率驱动不支持、MSMF 后端在这台机器上坏了、或者设备被微信/腾讯会议抢着。
这些只有换机器才复现得出来，所以这里用假的 `cv2.VideoCapture` 把三种情形固定下来：
(a) 首选分辨率失败、备用分辨率成功；(b) 全都失败；(c) DSHOW 兜底被调用。

断言都落在“用户能看到的证据”上：实际分辨率、试过哪些后端、报错里有没有
序号和分辨率——这些正是用户照着自己修的依据。
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402

from src.core.vision import capture as capture_mod  # noqa: E402
from src.core.vision.capture import (  # noqa: E402
    CameraCapture, CameraOpenError, OpenAttempt,
)

PRIMARY = (1280, 720)
FALLBACK = (960, 540)


class FakeCap:
    """假的 cv2.VideoCapture：记录请求的分辨率，能不能开/能不能读由脚本决定。"""

    def __init__(self, index: int, backend: int, can_open: bool, can_read: bool) -> None:
        self.index = index
        self.backend = backend
        self.can_open = can_open
        self.can_read = can_read
        self.requested = (0, 0)
        self.released = False
        self._frame = None

    # --- OpenCV 的最小接口 ---
    def isOpened(self) -> bool:  # noqa: N802 - 与 OpenCV 名字保持一致
        return self.can_open

    def set(self, prop: int, value) -> bool:
        if prop == cv2.CAP_PROP_FRAME_WIDTH:
            self.requested = (int(value), self.requested[1])
        elif prop == cv2.CAP_PROP_FRAME_HEIGHT:
            self.requested = (self.requested[0], int(value))
        return True

    def read(self):
        if not self.can_read or self.requested == (0, 0):
            return False, None
        height, width = self.requested[1], self.requested[0]
        if self._frame is None or self._frame.shape[:2] != (height, width):
            # 模拟“驱动照请求的分辨率出图”。同一块内存反复返回：读帧线程
            # 可能在几十微秒内连读很多帧，不要每次都分配几 MB。
            self._frame = np.zeros((height, width, 3), np.uint8)
        return True, self._frame

    def release(self) -> None:
        self.released = True


class FakeCamera:
    """替代 `cv2.VideoCapture` 的假工厂。

    `can_open/can_read(backend, seq)`：seq 是第几次打开（1 起）。用 seq 而不是
    分辨率做判据，是因为真实流程就是先 `isOpened()` 再 `set(分辨率)`；想表达
    “首选分辨率这一档不行”，落到假设备上就是“第 1 次打开读不到帧”。
    """

    def __init__(self, can_open=None, can_read=None) -> None:
        self._can_open = can_open or (lambda backend, seq: False)
        self._can_read = can_read or (lambda backend, seq: False)
        self.calls: list[FakeCap] = []

    def __call__(self, index: int, backend: int = cv2.CAP_ANY) -> FakeCap:
        seq = len(self.calls) + 1
        cap = FakeCap(index, backend, self._can_open(backend, seq),
                      self._can_read(backend, seq))
        self.calls.append(cap)
        return cap

    @property
    def opens(self) -> list[tuple[int, tuple[int, int]]]:
        """每次尝试用的 (后端, 请求的分辨率)。"""
        return [(call.backend, call.requested) for call in self.calls]


class CaptureFallbackTest(unittest.TestCase):
    def _camera(self, **kwargs) -> CameraCapture:
        params = dict(index=0, width=PRIMARY[0], height=PRIMARY[1], mirror=False,
                      fallback_width=FALLBACK[0], fallback_height=FALLBACK[1])
        params.update(kwargs)
        return CameraCapture(**params)

    def test_primary_failure_falls_back_to_fallback_size(self) -> None:
        # 首选 1280×720 这一档在这台机器上打不开，备用 960×540 能用。
        fake = FakeCamera(can_open=lambda backend, seq: seq == 2,
                          can_read=lambda backend, seq: seq == 2)
        source = self._camera()
        with patch.object(cv2, "VideoCapture", fake):
            source.start()
        try:
            # 实际尺寸必须是 fallback，而不是配置里的首选：下游按它算像素比例。
            self.assertEqual(source.frame_size, FALLBACK)
            self.assertEqual(source.stats()["width"], float(FALLBACK[0]))
            self.assertEqual(source.stats()["height"], float(FALLBACK[1]))
            # 试了两次，顺序是“首选 → 备用”，第一次留下了失败原因。
            self.assertEqual(len(source.open_attempts), 2)
            self.assertEqual((source.open_attempts[0].width,
                              source.open_attempts[0].height), PRIMARY)
            self.assertEqual(source.open_attempts[0].error, "打不开设备（isOpened=False）")
            self.assertEqual((source.open_attempts[1].width,
                              source.open_attempts[1].height), FALLBACK)
            self.assertEqual(source.open_attempts[1].error, "")
            # 第 2 次尝试请求的就是备用分辨率（第 1 次在 isOpened 就失败了，
            # 还没走到 set，所以它的 requested 仍是 (0, 0)）。
            self.assertEqual(fake.opens[1][0], cv2.CAP_ANY)
            self.assertEqual(fake.opens[1][1], FALLBACK)
            self.assertTrue(fake.calls[0].released)  # 失败那次必须收掉，别一直占设备
        finally:
            source.close()

    def test_opened_but_no_frames_also_falls_back(self) -> None:
        # MSMF 的典型病：isOpened() 为真，却一帧都读不出来。
        fake = FakeCamera(can_open=lambda backend, seq: True,
                          can_read=lambda backend, seq: seq == 2)
        source = self._camera()
        with patch.object(cv2, "VideoCapture", fake):
            source.start()
        try:
            self.assertEqual(source.frame_size, FALLBACK)
            self.assertEqual(source.open_attempts[0].error, "已打开但读不到帧")
            self.assertEqual(len(source.open_attempts), 2)
            self.assertTrue(fake.calls[0].released)
        finally:
            source.close()

    def test_all_failures_report_index_and_both_resolutions(self) -> None:
        fake = FakeCamera()
        source = self._camera()
        with patch.object(cv2, "VideoCapture", fake):
            with self.assertRaises(CameraOpenError) as caught:
                source.start()
        error = caught.exception
        message = str(error)
        # 报错要说清“试过什么”，用户才知道下一步是换序号还是关占用程序。
        self.assertIn("摄像头 0", message)
        self.assertIn("1280×720", message)
        self.assertIn("960×540", message)
        self.assertIn("最后一条底层错误：", message)
        self.assertIn("DirectShow", message)
        self.assertIn("isOpened=False", message)
        self.assertEqual(error.index, 0)
        self.assertEqual([attempt.backend for attempt in error.attempts],
                         ["默认后端", "默认后端", "DirectShow"])
        self.assertEqual([(attempt.width, attempt.height) for attempt in error.attempts],
                         [PRIMARY, FALLBACK, PRIMARY])
        self.assertEqual(error.last_error, "打不开设备（isOpened=False）")
        # 每次失败的 cap 都要 release，不能把设备留给下一次尝试。
        self.assertTrue(all(call.released for call in fake.calls))
        # start() 失败后不该留下读帧线程。
        self.assertIsNone(source._thread)

    def test_dshow_backend_is_tried_last(self) -> None:
        # 同一台机器 MSMF 打不开、DSHOW 能开——只有真机上见过这种机器才算见过坑。
        fake = FakeCamera(can_open=lambda backend, seq: backend == cv2.CAP_DSHOW,
                          can_read=lambda backend, seq: backend == cv2.CAP_DSHOW)
        source = self._camera()
        if not capture_mod._WINDOWS:  # 非 Windows 默认不注册 DSHOW 兜底
            source.dshow = True
        with patch.object(cv2, "VideoCapture", fake):
            source.start()
        try:
            self.assertEqual(source.backend, "DirectShow")
            self.assertEqual(source.frame_size, PRIMARY)
            self.assertEqual([item[0] for item in fake.opens],
                             [cv2.CAP_ANY, cv2.CAP_ANY, cv2.CAP_DSHOW])
            self.assertEqual(len(source.open_attempts), 3)
            self.assertEqual(source.open_attempts[-1].backend, "DirectShow")
            self.assertEqual(source.open_attempts[-1].error, "")
            self.assertEqual([attempt.error for attempt in source.open_attempts[:2]],
                             ["打不开设备（isOpened=False）",
                              "打不开设备（isOpened=False）"])
        finally:
            source.close()

    def test_missing_fallback_config_does_not_retry_same_size(self) -> None:
        # 没配 fallback 时不能白试一遍同样的分辨率：重复尝试只会让报错更糊。
        fake = FakeCamera()
        source = CameraCapture(index=0, width=PRIMARY[0], height=PRIMARY[1], mirror=False)
        with patch.object(cv2, "VideoCapture", fake):
            with self.assertRaises(CameraOpenError) as caught:
                source.start()
        self.assertEqual([(attempt.width, attempt.height)
                          for attempt in caught.exception.attempts], [PRIMARY, PRIMARY])
        self.assertEqual(len(fake.calls), 2)  # 默认后端一次 + DSHOW 一次

    def test_app_message_is_actionable_and_keeps_raw_error(self) -> None:
        """界面提示：第一行给可操作步骤，第二行留原始错误（截到 80 字）。

        界面位置窄（预览框下方两行各 28 字），所以这里用 textwrap 的同一口径
        核算：前两行必须把“打不开的原因 + 换序号”这两条主要补救写出来，
        否则用户只会看到一句“打不开”然后不知道能干什么。
        """
        from textwrap import wrap

        from src.app.camera_play import CameraPlay

        raw = "OpenCV: can not open camera by index " + "x" * 200
        error = CameraOpenError("x", 3, [OpenAttempt(1, 1280, 720, "默认后端", raw)])
        message = CameraPlay._open_failure_message(error)
        self.assertTrue(message.startswith("摄像头3打不开"), msg=message[:20])
        for step in ("①", "②", "③"):
            self.assertIn(step, message)
        self.assertIn("关掉占用摄像头的程序", message)
        self.assertIn("「摄像头3」换成4", message)  # 按钮上是同一个序号，改下一个
        self.assertIn("设备管理器", message)
        # 状态带只取“；”前那一段，必须正好是“哪台、为什么”。
        self.assertEqual(message.split("；")[0],
                         "摄像头3打不开（可能被微信/腾讯会议占用，或序号不对）")
        shown = wrap(message, width=28)[:2]
        self.assertTrue(shown[0].endswith("；"), msg=shown)  # 别把一行浪费在“摄像头 3”上
        self.assertIn("换成4", shown[1])  # 第二条补救（换序号）必须露出来
        # 原始错误必须保留但截断到 80 字，否则窗口里根本放不下。
        detail = message.split("\n")[1]
        self.assertTrue(detail.startswith("原始错误：OpenCV: can not open camera by index"))
        self.assertTrue(detail.endswith("…"))
        self.assertEqual(len(detail) - len("原始错误："), 81)


if __name__ == "__main__":
    unittest.main()
