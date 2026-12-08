"""Connect A's calibrated frames, B's detector and C's clock, synth and judge."""
from dataclasses import replace

import numpy as np

from src.app.keyboard import KeyboardLayout
from src.core.config import DETECTOR_CONFIG
from src.core.detector_types import FINGERS, TIP_INDEX, Hand, HandFrame, Landmark
from src.core.judge.rules import Judge
from src.core.tap_detector import TapDetector
from src.core.types import TapEvent
from src.core.vision.fingertip_shadow import has_separated_shadow
from src.core.vision.paper_contact import fingertip_crop


PALM_ANCHORS = (0, 5, 9, 13, 17)
TIP_NAMES = {index: name for name, index in TIP_INDEX.items()}
FIRM_PRESS_DEPTH = .014


class PianoSession:
    def __init__(self, config, synth, track, calibration, *, live=False, contact_model=None):
        self.synth = synth
        self.calibration = calibration
        self.layout = KeyboardLayout(config["keyboard_paper"])
        # A smaller keyboard in the video produces shorter image-space strokes.
        # Keep the release, stability and cooldown checks for paper taps.
        paper_detector = replace(
            DETECTOR_CONFIG,
            press_depth_enter=0.009,
            press_depth_exit=0.004,
            min_down_velocity=0.10,
            min_press_duration=0.030,
            refractory_seconds=0.060,
        )
        self.detector = TapDetector(config=paper_detector, calibrated=True, trigger_on_press=live)
        self.live = live
        self._white_keys = frozenset(config["keyboard_paper"]["white_key_ids"])
        self._shadow_enabled = live and config.get("paper_shadow_veto", True)
        self._sounding: dict[tuple[str, str], int] = {}
        self.contact_model = contact_model
        self.judge = Judge(track, offset_ms=config.get("offset_ms", 0))
        if not synth.clock.started:
            raise RuntimeError("Start the audio clock before opening a session")
        self.epoch = synth.clock.now()

    @property
    def held_keys(self) -> frozenset[int]:
        return frozenset(self._sounding.values())

    def capture_timestamp(self):
        """Read at frame capture, before hand inference."""
        return self.synth.clock.now()

    def _shadow_separates(self, image, hand, index, key, mirrored):
        if not self._shadow_enabled or image is None or key not in self._white_keys:
            return False

        def on_same_key(pixels):
            pixels = pixels.astype(float)
            if mirrored:
                pixels[:, 0] = image.shape[1] - pixels[:, 0]
            return all(self.layout.key_at(point) == key for point in self.calibration.to_desk(pixels))

        return has_separated_shadow(image, hand.landmarks[index], hand.landmarks[index - 1], on_same_key)

    def process(self, frame, width, height, *, mirrored=False, image=None):
        """Consume A's frame stamped with capture_timestamp()."""
        if frame.ts < self.epoch:
            return []
        hands = []
        shadow_blocked = set()
        fingertips = {}
        for hand in frame.hands:
            points = []
            pixels = np.asarray(hand.landmarks[:, :2], dtype=float).copy()
            if mirrored:
                pixels[:, 0] = 1 - pixels[:, 0]
            pixels *= (width, height)
            desk_points = self.calibration.to_desk(pixels)
            # Whole-hand movement above the paper should not count as a finger stroke.
            palm_y = float(np.median(hand.landmarks[list(PALM_ANCHORS), 1])) if self.live else 0.0
            for index, ((x, y, z), confidence, desk) in enumerate(
                zip(hand.landmarks, hand.visibility, desk_points)
            ):
                key = self.layout.key_at(desk)
                if (index in TIP_NAMES and key is not None and not frame.interpolated
                        and confidence >= DETECTOR_CONFIG.min_visibility):
                    finger = (hand.handedness.lower(), TIP_NAMES[index])
                    fingertips[finger] = hand.landmarks[index]
                    if self._shadow_separates(image, hand, index, key, mirrored):
                        shadow_blocked.add(finger)
                        key = None
                points.append(Landmark(float(x), float(y) - palm_y, float(z), float(confidence),
                                       key_id=key))
            hands.append(Hand(points, hand.handedness))
        motion = HandFrame(frame.ts - self.epoch, hands, frame.interpolated)
        results = []
        taps = self.detector.process(motion)
        if self.live and self.contact_model is not None and image is not None:
            taps = self._confirm_light_taps(taps, fingertips, image)
        if self.live:
            held = self.detector.held_fingers() - shadow_blocked
            for finger in self._sounding.keys() - held:
                self.synth.note_off(finger)
                del self._sounding[finger]
        for tap in taps:
            event = TapEvent(tap.t_down, FINGERS.index(tap.finger), tap.key,
                             min(1.0, max(0.0, tap.peak_velocity)), tap.confidence)
            if self.live:
                finger = (tap.hand, tap.finger)
                self.synth.note_on(event.key_id, event.velocity, finger)
                self._sounding[finger] = event.key_id
            else:
                self.synth.play(event.key_id, event.velocity)
            results.append((event, self.judge.submit(event)))
        return results

    def _confirm_light_taps(self, taps, fingertips, image):
        """Use appearance to confirm borderline motion, never to start a tap by itself."""
        candidates = {}
        for index, tap in enumerate(taps):
            if tap.peak_depth >= FIRM_PRESS_DEPTH:
                continue
            point = fingertips.get((tap.hand, tap.finger))
            crop = fingertip_crop(image, point) if point is not None else None
            if crop is not None:
                candidates[index] = crop
        if not candidates:
            return taps
        scores = self.contact_model.touch_probabilities(list(candidates.values()))
        rejected = {index for index, score in zip(candidates, scores, strict=True) if score < .60}
        return [tap for index, tap in enumerate(taps) if index not in rejected]
