"""Two measures per screen. Pitch is relative to the selected C."""
import cv2
import numpy as np
from src.app.render import put_text, WHITE, MUTED, SURFACE, APP_BACKGROUND, DIVIDER

BLUE = (255, 174, 74)
GREEN = (139, 217, 67)
RED = (99, 95, 247)


def line(a,x,y,u,v,c,w=1):
    cv2.line(a,(x,y),(u,v),c,w,cv2.LINE_AA)


def clef(a,x,y):
    # G clef curls around the second line.
    points = [(0,0),(-4,-3),(-3,-9),(4,-12),(10,-8),(11,-1),(8,6),
              (0,9),(-10,6),(-14,-2),(-12,-11),(-6,-18),(4,-27),
              (8,-36),(7,-43),(4,-47),(0,-43),(-2,-36),(0,-22),
              (6,15),(5,20),(0,23),(-6,21),(-7,17)]
    cv2.polylines(a,[np.array(points,np.int32)+(x,y)],False,WHITE,2,cv2.LINE_AA)
    cv2.circle(a,(x-6,y+17),3,WHITE,-1,cv2.LINE_AA)


def notation(a,r,trial):
    song=trial.song
    idx=min(trial.index,len(song.pitches)-1)
    bounds=song.bars+(len(song.pitches),)
    page=max(i for i,b in enumerate(song.bars) if b<=idx)//2*2
    end=min(page+2,len(song.bars))
    a[119:275]=APP_BACKGROUND
    cv2.rectangle(a,(28,122),(751,273),SURFACE,-1)
    staff=r.staff
    text = "五线谱" if staff else "简谱"
    put_text(a,f"{song.title}  ·  {text}   {song.meter}/{song.unit}",43,149,.55,WHITE)
    offset=r.octave-4
    info=("原位" if not offset else f"八度 {offset:+d}") if staff else f"1 = C{r.octave}"
    put_text(a,info,345,149,.50,MUTED)
    if getattr(trial,"feedback","").startswith("音符"):
        put_text(a,"请重试",485,149,.50,RED)
    put_text(a,f"{idx+1} / {len(song.pitches)}",622,149,.57,BLUE,2)
    if staff:
        for y in range(197,238,10):
            line(a,45,y,731,y,(141,140,137))
        clef(a,65,227)
        put_text(a,str(song.meter),87,215,.63,WHITE,2)
        put_text(a,str(song.unit),87,235,.63,WHITE,2)
    else:
        put_text(a,"蓝色",44,210,.48,BLUE)
        put_text(a,"当前音",44,234,.45,MUTED)
    x=116
    for bar in range(page,end):
        lo,hi=bounds[bar:bar+2]
        width=306 if end-page==2 else 612
        unit=width/sum(max(1,b*(1.5 if song.unit==8 else 1)) for b in song.beats[lo:hi])
        cursor=x
        for i in range(lo,hi):
            pitch=song.pitches[i]
            d=round(song.beats[i]*(3 if song.unit==8 else 2))
            span=unit*max(1,d/2)
            cx=round(cursor+min(26,span/2))
            cursor+=span
            color=BLUE if i==trial.index else GREEN if trial.attempts[i].correct_at is not None else MUTED if i<idx else WHITE
            degree=(0,2,4,5,7,9,11).index(pitch%12)
            octave=pitch//12
            if i==trial.index:
                line(a,cx-12,266,cx+12,266,BLUE,3)
            if not staff:
                put_text(a,str(degree+1),cx-11,226,1.05,color,2)
                for dot in range(octave):
                    cv2.circle(a,(cx,194-dot*8),3,color,-1,cv2.LINE_AA)
                if d==1: line(a,cx-10,234,cx+10,234,color,2)
                for k in range(1,d//2):
                    px=round(cx+k*unit)
                    line(a,px-7,216,px+7,216,color,2)
                if d==3: cv2.circle(a,(cx+15,217),3,color,-1)
                continue
            y=247-5*(degree+7*octave)
            for ly in range(247,y+1,10):line(a,cx-11,ly,cx+11,ly,color)
            for ly in range(187,y-1,-10):line(a,cx-11,ly,cx+11,ly,color)
            cv2.ellipse(a,(cx,y),(7,5),-20,0,360,color,-1 if d<4 else 2,cv2.LINE_AA)
            if d<8:
                sign=1 if y>217 else -1
                sx=cx+6*sign
                tip=y-31*sign
                line(a,sx,y,sx,tip,color,2)
                if d==1:
                    cv2.ellipse(a,(sx,tip+12*sign),(10,12),0,270 if sign>0 else -15,
                                385 if sign>0 else 90,color,2,cv2.LINE_AA)
            if d in (3,6):cv2.circle(a,(cx+14,y-5 if y%10==7 else y),2,color,-1)
        x+=width
        line(a,x,197,x,237,WHITE)
        if hi==len(song.pitches):line(a,x+5,197,x+5,237,WHITE,3)
