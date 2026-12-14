import json
from pathlib import Path
from types import SimpleNamespace
from queue import SimpleQueue
import numpy as np
from src.app.sound import PianoSound,frequency
from src.app.game_window import GameView, TapEvent, perf_counter
from src.app.render import PianoRenderer
from src.app.sheet import GREEN,RED

def view():
    config=json.loads((Path(__file__).parents[1]/"config/dev.json").read_text("utf8"))
    return GameView(PianoRenderer(config),SimpleNamespace(error=False,play=lambda key:None),"free")

def test_rounds():
    v=view()
    assert len(v.songs)==8
    for mode in ("practice","teaching"):
        v.lesson_mode=mode
        for j,s in enumerate(v.songs):
            assert len(s.pitches)==len(s.beats)>20
            for a,b in zip(s.bars[1:],s.bars[2:]):
                assert abs(sum(s.beats[a:b])-(2 if s.unit==8 else s.meter))<1e-6
            v.choose_song(j)
            v.accept_tap(TapEvent(0,1,1,.65,1))
            assert v.flashes[1][1]==RED and not v.practice.index
            for i,k in enumerate(s.pitches):
                if i in s.bars[::2]:
                    for staff in (False,True):
                        v.renderer.staff=staff
                        assert v.frame(perf_counter()).shape==(1024,1120,3)
                v.accept_tap(TapEvent(i+1,1,k,.65,1))
                assert v.flashes[k][1]==GREEN
            assert v.practice.finished
            for page in range(v.pages()):
                v.practice.result_page=page
                v.frame(perf_counter()+2)

def test_register():
    v=view()
    names=[]
    v.sound.transpose=lambda n:names.append(n)
    for x,start in [(462,1),(832,6),(684,4)]:
        v.pointer=(x,v.panel_y+104)
        assert v.slider_hit()
        v.slide()
        assert names[-1][0]==f"C{start}" and names[-1][-1]==f"C{start+2}"
        assert abs(frequency(names[-1][-1])/frequency(names[-1][0])-4)<1e-6

def test_click_timing():
    s=PianoSound.__new__(PianoSound)
    s.pending=SimpleQueue()
    s.rate=48000
    s.gain=1
    s.voices=[]
    s._clock=None
    s.clicks=[np.array([.2]),np.array([.5])]
    s.metro=(120,3)
    buf=np.zeros((75000,1))
    for i in range(0,len(buf),257):
        s.mix(buf[i:i+257],257,None,None)
    assert list(np.flatnonzero(buf))==[0,24000,48000,72000]
    assert list(buf[::24000,0])==[.5,.2,.2,.5]
