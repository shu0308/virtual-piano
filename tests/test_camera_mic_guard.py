from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

from src.app.camera_play import CameraPlay


class MicGuardTests(TestCase):
    def setUp(self):
        self.camera = CameraPlay.__new__(CameraPlay)
        self.camera._tip_depth_mm = Mock(return_value=4.0)
        self.mic = Mock(active=True)
        self.mic.poll.side_effect = lambda pending: [(12, 1.0)] if pending else []
        self.detector = Mock()
        self.detector.is_landing.return_value = False
        self.detector.can_assist.return_value = True
        self.session = Mock(detector=self.detector)
        self.session.inject_tap.return_value = ('note', None)
        self.frame = SimpleNamespace(interpolated=False, hands=[SimpleNamespace(handedness='Right')])
        self.picked = (0, 'index', 12, (20, 30), 8, True)

    def run_frame(self, *, vision_hit=False):
        return self.camera._mic_taps(self.mic, self.session, self.frame,
                                     self.picked, None, 480, vision_hit=vision_hit)

    def test_landing_discards_microphone_onset(self):
        self.detector.is_landing.return_value = True
        self.assertEqual(self.run_frame(), [])
        self.mic.poll.assert_called_once_with(None)
        self.session.inject_tap.assert_not_called()

    def test_resting_or_wrong_finger_cannot_supply_key(self):
        self.detector.can_assist.return_value = False
        self.assertEqual(self.run_frame(), [])
        self.detector.can_assist.assert_called_once_with('right', 'index', 12)
        self.session.inject_tap.assert_not_called()

    def test_visual_hit_does_not_repeat(self):
        self.assertEqual(self.run_frame(vision_hit=True), [])
        self.mic.poll.assert_called_once_with(None)
        self.session.inject_tap.assert_not_called()

    def test_interpolated_frame_cannot_supply_key(self):
        self.frame.interpolated = True
        self.assertEqual(self.run_frame(), [])
        self.session.inject_tap.assert_not_called()

    def test_microphone_can_confirm_a_live_visual_candidate(self):
        self.assertEqual(self.run_frame(), [('note', None)])
        self.mic.poll.assert_called_once_with((12, 4.0))
        self.session.inject_tap.assert_called_once_with(12, .85, 1, captured_at=1.0)

    def test_fingertip_preview_draws_only_five_small_rings(self):
        import numpy as np
        from scripts.vision_demo import FINGER_TIPS, draw_overlay

        points = np.full((21, 3), 0.2)
        centers = [(20 + 30 * i, 45) for i in range(5)]
        for index, (x, y) in zip(FINGER_TIPS.values(), centers, strict=True):
            points[index, :2] = (x / 180, y / 90)
        hand = SimpleNamespace(landmarks=points)
        frame = np.zeros((90, 180, 3), dtype=np.uint8)
        cv2 = Mock(LINE_AA=16)
        draw_overlay(cv2, frame, SimpleNamespace(hands=[hand]), None, None, None,
                     0, {}, hud=False, banner='', fingertip_rings=True)
        calls = [call.args for call in cv2.circle.call_args_list]
        self.assertEqual([args[1] for args in calls[1::2]], centers)
        self.assertTrue(all(args[4] > 0 for args in calls))
        cv2.line.assert_not_called()
