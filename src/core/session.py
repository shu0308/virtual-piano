"""Connect A's calibrated frames, B's detector and C's clock, synth and judge."""
from dataclasses import replace

import numpy as np

from src.app.keyboard import KeyboardLayout
from src.core.config import DETECTOR_CONFIG
from src.core.detector_types import FINGERS, TIP_INDEX, Hand, HandFrame, Landmark
from src.core.judge.rules import Judge
from src.core.live_motion import FIRM_STROKE, LiveMotion
from src.core.tap_detector import TapDetector
from src.core.types import TapEvent
from src.core.vision.fingertip_shadow import has_separated_shadow
from src.core.vision.paper_contact import fingertip_crop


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
        self.motion = LiveMotion(self.layout) if live else None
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

    def _live_hands(self, raw, desks, timestamp, aspect, image, mirrored):
        observations = self.motion.observe(raw, desks, timestamp, aspect, image)
        held = self.detector.held_fingers()
        blocked = set()
        crops = []
        light = []
        for side, hand, _, moves in observations:
            for name, move in moves.items():
                finger = side, name
                index = TIP_INDEX[name]
                if not move.can_start and finger not in held:
                    continue
                if self._shadow_separates(image, hand, index, move.key, mirrored):
                    blocked.add(finger)
                    move.can_start = False
                elif finger not in held and move.stroke < FIRM_STROKE:
                    crop = (fingertip_crop(image, hand.landmarks[index])
                            if self.contact_model is not None and image is not None else None)
                    if crop is None:
                        move.can_start = move.stroke >= .012
                    else:
                        crops.append(crop)
                        light.append(move)
        # Reject before entering PRESSING, so a continuing stroke can still
        # sound when it reaches the paper on the next frame.
        if crops:
            scores = self.contact_model.touch_probabilities(crops)
            for move, score in zip(light, scores, strict=True):
                move.can_start = score >= .60

        hands = []
        for side, hand, palm_y, moves in observations:
            points = [Landmark(float(x), float(y) - palm_y, float(z), float(vis))
                      for (x, y, z), vis in zip(hand.landmarks, hand.visibility)]
            for name, move in moves.items():
                tip = points[TIP_INDEX[name]]
                if not move.visible:
                    tip.visibility = 0.
                elif move.can_start or (side, name) in held:
                    tip.key_id = move.key
            hands.append(Hand(points, side))
        return hands, blocked

    def process(self, frame, width, height, *, mirrored=False, image=None):
        """Consume A's frame stamped with capture_timestamp()."""
        if frame.ts < self.epoch:
            return []
        timestamp = frame.ts - self.epoch
        raw = [] if frame.interpolated else frame.hands
        if self.live:
            raw = [h for h in raw if np.isfinite(h.landmarks).all()][:2]
        desks = []
        for hand in raw:
            pixels = np.asarray(hand.landmarks[:, :2], dtype=float).copy()
            if mirrored:
                pixels[:, 0] = 1 - pixels[:, 0]
            desks.append(self.calibration.to_desk(pixels * (width, height)))
        if self.live:
            hands, blocked = self._live_hands(raw, desks, timestamp, width / height, image, mirrored)
        else:
            hands = []
            for hand, desk in zip(raw, desks):
                points = [Landmark(float(x), float(y), float(z), float(confidence),
                                   key_id=self.layout.key_at(point))
                          for (x, y, z), confidence, point in zip(hand.landmarks, hand.visibility, desk)]
                hands.append(Hand(points, hand.handedness))

        taps = self.detector.process(HandFrame(timestamp, hands, frame.interpolated))
        if self.live:
            held = self.detector.held_fingers() - blocked
            for finger in self._sounding.keys() - held:
                self.synth.note_off(finger)
                del self._sounding[finger]
            # A physical key can have only one attack while held. Prefer the
            # strongest finger if two tips land on the same key together.
            unique = {}
            for tap in sorted(taps, key=lambda t: -t.peak_velocity):
                if tap.key not in self._sounding.values():
                    unique.setdefault(tap.key, tap)
            taps = sorted(unique.values(), key=lambda t: t.t_down)

        results = []
        for tap in taps:
            velocity = min(1.0, max(0.0, tap.peak_velocity))
            if self.live:
                # Preserve a soft attack for light presses and more headroom
                # for quick strokes before saturating the two-layer synth.
                velocity = min(1.0, .16 + .80 * tap.peak_velocity ** .65)
            event = TapEvent(tap.t_down, FINGERS.index(tap.finger), tap.key,
                             velocity, tap.confidence)
            if self.live:
                finger = (tap.hand, tap.finger)
                self.synth.note_on(event.key_id, event.velocity, finger)
                self._sounding[finger] = event.key_id
            else:
                self.synth.play(event.key_id, event.velocity)
            results.append((event, self.judge.submit(event)))
        return results
