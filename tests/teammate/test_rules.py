"""Judge rules: boundary inclusivity, offset sign, single judging, combo."""

import pytest

from src.core.audio.midi import NoteTrack
from src.core.judge.rules import DEFAULT_WINDOWS, Judge
from src.core.types import Judgement, Note, TapEvent


def _track(*specs: tuple[float, int]) -> NoteTrack:
    """Build a NoteTrack from ``(ts, key_id)`` pairs."""
    notes = [Note(ts, key, 0.5) for ts, key in specs]
    duration = max((note.ts + note.duration for note in notes), default=0.0)
    return NoteTrack(notes=notes, bpm=120.0, beats_per_bar=4, duration=duration, path="")


def _tap(ts: float, key_id: int = 0) -> TapEvent:
    return TapEvent(ts=ts, finger=1, key_id=key_id, velocity=1.0, confidence=1.0)


def _judge_signed(delta_ms: float) -> Judgement | None:
    """Judge a single note with an exact signed delta_ms.

    With ``event.ts == note.ts`` the gap is ``-offset_ms``, so setting
    ``offset_ms = -delta_ms`` yields exactly ``delta_ms`` without float drift.
    """
    judge = Judge(_track((0.0, 0)), offset_ms=-delta_ms)
    return judge.submit(_tap(0.0))


def test_boundary_inclusivity():
    """Exactly at each window edge the better grade still applies."""
    assert _judge_signed(60.0).grade == "PERFECT"
    assert _judge_signed(-60.0).grade == "PERFECT"
    assert _judge_signed(110.0).grade == "GREAT"
    assert _judge_signed(-110.0).grade == "GREAT"
    assert _judge_signed(170.0).grade == "GOOD"
    assert _judge_signed(-170.0).grade == "GOOD"


def test_just_outside_windows():
    """A hair past each edge falls to the next grade (or no match)."""
    assert _judge_signed(60.0 + 1e-3).grade == "GREAT"
    assert _judge_signed(110.0 + 1e-3).grade == "GOOD"
    assert _judge_signed(170.0 + 1e-3) is None
    assert _judge_signed(-(170.0 + 1e-3)) is None


def test_offset_sign_compensates_late_detection():
    """A positive offset cancels a late pipeline, moving the tap to PERFECT."""
    track = _track((1.0, 0))
    judge = Judge(track, offset_ms=40.0)
    result = judge.submit(_tap(1.0 + 0.040))
    assert result is not None
    assert result.grade == "PERFECT"
    assert result.delta_ms == pytest.approx(0.0)


def test_negative_offset_increases_reported_delta():
    """The offset is subtracted, so a negative offset widens the measured gap."""
    judge = Judge(_track((1.0, 0)), offset_ms=-50.0)
    result = judge.submit(_tap(1.0 + 0.020))
    assert result is not None
    assert result.delta_ms == pytest.approx(70.0)
    assert result.grade == "GREAT"


def test_note_judged_once():
    """A second tap cannot re-judge an already matched note."""
    judge = Judge(_track((0.0, 0)))
    assert judge.submit(_tap(0.0)) is not None
    assert judge.submit(_tap(0.0)) is None
    assert judge.stats()["judged"] == 1


def test_one_event_judges_at_most_one_note():
    """One tap picks the single nearest note and leaves the other untouched."""
    judge = Judge(_track((0.0, 0), (0.15, 0)))
    first = judge.submit(_tap(0.06))
    assert first is not None and first.note_id == 0
    assert judge.stats()["judged"] == 1
    second = judge.submit(_tap(0.15))
    assert second is not None and second.note_id == 1


def test_event_must_match_key_id():
    """A tap only matches notes on the same key."""
    judge = Judge(_track((0.0, 3)))
    assert judge.submit(_tap(0.0, key_id=7)) is None
    assert judge.stats()["judged"] == 0


def test_expire_returns_misses_in_time_order():
    """Misses come back sorted by note time, not by index."""
    judge = Judge(_track((1.0, 0), (0.0, 0), (0.5, 0)))
    results = judge.expire(now=2.0)
    assert [result.note_id for result in results] == [1, 2, 0]
    assert all(result.grade == "MISS" for result in results)


def test_expire_only_after_good_window():
    """A note is MISS only once its GOOD window has strictly passed."""
    judge = Judge(_track((0.0, 0)))
    assert judge.expire(now=0.170) == []
    results = judge.expire(now=0.171)
    assert len(results) == 1 and results[0].grade == "MISS"


def test_combo_increments_on_hit_and_resets_on_miss():
    """Hits grow the combo; a MISS resets it while max_combo is retained."""
    judge = Judge(_track((0.0, 0), (0.5, 0), (1.0, 0)))
    judge.submit(_tap(0.0))
    judge.submit(_tap(0.5))
    assert judge.stats()["combo"] == 2
    judge.expire(now=10.0)
    stats = judge.stats()
    assert stats["combo"] == 0
    assert stats["max_combo"] == 2
    assert stats["miss"] == 1


def test_accuracy_and_score_bounds():
    """Full marks top out at 100% / 1,000,000 and all misses at 0% / 0."""
    perfect = Judge(_track((0.0, 0), (0.5, 0)))
    for note in perfect.track.notes:
        perfect.submit(_tap(note.ts))
    stats = perfect.stats()
    assert stats["accuracy"] == pytest.approx(100.0)
    assert stats["score"] == 1_000_000

    missed = Judge(_track((0.0, 0)))
    missed.expire(now=10.0)
    stats = missed.stats()
    assert stats["accuracy"] == pytest.approx(0.0)
    assert stats["score"] == 0


def test_accuracy_weighting_and_score():
    """Accuracy weights perfect/great/good and score scales to a million."""
    judge = Judge(_track((0.0, 0), (0.5, 0), (1.0, 0), (1.5, 0)))
    judge.submit(_tap(0.0))             # PERFECT
    judge.submit(_tap(0.5))             # PERFECT
    judge.submit(_tap(1.0 + 0.080))     # GREAT
    judge.submit(_tap(1.5 + 0.130))     # GOOD
    stats = judge.stats()
    assert (stats["perfect"], stats["great"], stats["good"]) == (2, 1, 1)
    assert stats["accuracy"] == pytest.approx((2 * 1.0 + 1 * 0.7 + 1 * 0.4) / 4 * 100.0)
    assert stats["score"] == 775000


def test_stats_total_is_note_count():
    judge = Judge(_track((0.0, 0), (0.5, 0), (1.0, 0)))
    assert judge.stats()["total"] == 3
    assert judge.stats()["judged"] == 0


def test_reset_clears_state():
    judge = Judge(_track((0.0, 0), (0.5, 0)))
    judge.submit(_tap(0.0))
    judge.reset()
    stats = judge.stats()
    assert stats["judged"] == 0
    assert stats["combo"] == 0
    assert stats["max_combo"] == 0
    assert judge.submit(_tap(0.0)) is not None


def test_default_windows_used_without_override():
    judge = Judge(_track((0.0, 0)))
    assert judge.windows_ms == DEFAULT_WINDOWS
