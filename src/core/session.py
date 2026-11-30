"""Connect A's calibrated frames, B's detector and C's clock, synth and judge."""
from src.app.keyboard import KeyboardLayout
from src.core.detector_types import FINGERS, Hand, HandFrame, Landmark
from src.core.judge.rules import Judge
from src.core.tap_detector import TapDetector
from src.core.types import TapEvent


class PianoSession:
    def __init__(self, config, synth, track, calibration):
        self.synth = synth
        self.calibration = calibration
        self.layout = KeyboardLayout(config["keyboard_paper"])
        self.detector = TapDetector(calibrated=True)
        self.judge = Judge(track, offset_ms=config.get("offset_ms", 0))
        if not synth.clock.started:
            raise RuntimeError("Start the audio clock before opening a session")
        self.epoch = synth.clock.now()

    def capture_timestamp(self):
        """Read at frame capture, before hand inference."""
        return self.synth.clock.now()

    def process(self, frame, width, height, *, mirrored=False):
        """Consume A's frame stamped with capture_timestamp()."""
        hands = []
        for hand in frame.hands:
            points = []
            for (x, y, z), confidence in zip(hand.landmarks, hand.visibility):
                pixel = ((1 - x if mirrored else x) * width, y * height)
                desk = self.calibration.to_desk([pixel])[0]
                points.append(Landmark(float(x), float(y), float(z),
                                       float(confidence), key_id=self.layout.key_at(desk)))
            hands.append(Hand(points, hand.handedness))
        if frame.ts < self.epoch:
            return []
        motion = HandFrame(frame.ts - self.epoch, hands, frame.interpolated)
        results = []
        for tap in self.detector.process(motion):
            event = TapEvent(tap.t_down, FINGERS.index(tap.finger), tap.key,
                             min(1.0, max(0.0, tap.peak_velocity)), tap.confidence)
            self.synth.play(event.key_id, event.velocity)
            results.append((event, self.judge.submit(event)))
        return results
