"""Generate fixtures/twinkle.mid: a simple chart inside C4..B4 with a tempo change."""

from pathlib import Path

import mido

TICKS_PER_BEAT = 480
OUTPUT = Path("fixtures/twinkle.mid")

# C C G G | A A G - | F F E E | D D C -
MELODY = [60, 60, 67, 67, 69, 69, 67, 62, 62, 65, 65, 64, 64, 60]
BEATS = [1, 1, 1, 1, 1, 1, 2, 1, 1, 1, 1, 1, 1, 2]


def build() -> mido.MidiFile:
    midi = mido.MidiFile(ticks_per_beat=TICKS_PER_BEAT)
    track = mido.MidiTrack()
    midi.tracks.append(track)
    track.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(120), time=0))
    track.append(mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0))

    beat = 0
    for index, (pitch, length) in enumerate(zip(MELODY, BEATS)):
        if index == 8:
            # Slow down for the second phrase so the tempo map is exercised.
            track.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(90), time=0))
        track.append(mido.Message("note_on", note=pitch, velocity=80, time=0))
        track.append(mido.Message("note_off", note=pitch, velocity=0,
                                  time=int(length * TICKS_PER_BEAT)))
        beat += length
    return midi


def main() -> None:
    midi = build()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    midi.save(OUTPUT)
    print(f"wrote {OUTPUT} ({len(MELODY)} notes, {midi.length:.2f} s)")


if __name__ == "__main__":
    main()
