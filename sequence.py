"""Text-blind jump measurement, then conditional letter hypotheses per candidate."""
import math
import numpy as np
from model import fixations, transitions
from protocol import layout


def movements(points):
    # The same screen-space thresholds for all targets. No line or glyph pitch input.
    samples=[dict(ms=t,x=x,y=y,status="ok" if x is not None and y is not None
                 and -120<=x<=1320 and -72<=y<=792 else "missing") for t,x,y in points]
    gaze=fixations(samples,np.array([135.,130.]),min_ms=90,spread=1.)
    events=[]
    descriptor=np.zeros(16)
    prev=None
    for g in gaze:
        row=dict(x=round(g["x"],1),y=round(g["y"],1),duration=g["duration"],
                 t=round(g["start"]-points[0][0],1),kind="start",angle=None,jump=None,velocity=None)
        if prev and g["run"]==prev["run"] and g["start"]-prev["end"]<=220:
            dx=g["x"]-prev["x"]
            dy=g["y"]-prev["y"]
            jump=math.hypot(dx,dy)
            gap=max(1.,g["start"]-prev["end"])
            angle=math.atan2(-dy,dx)
            speed=jump*1000/gap
            kind=("nearby" if jump<70 else "return" if dx < -180 and dy>70 else
                  "vertical" if abs(dy)>abs(dx) else "forward" if dx>0 else "regression")
            row.update(kind=kind,jump=round(jump,1),angle=round(math.degrees(angle),1),
                       velocity=round(speed),gap=round(gap,1))
            if jump>=70:
                descriptor[round(angle*4/math.pi)%8]+=1
                descriptor[8+int(np.searchsorted([150,320,550],jump))]+=1
                descriptor[12+int(np.searchsorted([1200,3500,7000],speed))]+=1
        events.append(row)
        prev=g
    norm=max(1,np.sum(descriptor[:8]))
    return events,(descriptor/norm).round(5).tolist()


def solve(unary,pairs):
    """Exact Viterbi argmax with backpointers and max-marginal ambiguity."""
    if not unary:
        return [],0.,[],[]
    forward=[np.asarray(unary[0],float)]
    back=[]
    for obs,trans in zip(unary[1:],pairs):
        paths=forward[-1][:,None]+trans
        indices=np.argmax(paths,axis=0)
        forward.append(np.array(obs)+paths[indices,np.arange(len(obs))])
        back.append(indices)
    last=int(np.argmax(forward[-1]))
    best=float(forward[-1][last])
    path=[last]
    for parent in reversed(back):
        path.append(int(parent[path[-1]]))
    path.reverse()
    # Score the best full path forced through every alternative landing.
    suffix=[np.zeros(len(u)) for u in unary]
    following=[None]*len(pairs)
    for i in range(len(pairs)-1,-1,-1):
        options=pairs[i]+np.array(unary[i+1])[None,:]+suffix[i+1][None,:]
        following[i]=np.argmax(options,axis=1)
        suffix[i]=np.max(options,axis=1)
    gaps=[]
    changes=[]
    for i,(left,right) in enumerate(zip(forward,suffix)):
        values=left+right
        values[path[i]]=-np.inf
        gaps.append(best-float(np.max(values)))
        for k in np.flatnonzero(np.isfinite(values)):
            changes.append((float(values[k]),i,int(k)))
    alternatives=[]
    for _,i,k in sorted(changes,reverse=True)[:36]:
        alt=[k]
        for j in range(i-1,-1,-1):
            alt.append(int(back[j][alt[-1]]))
        alt.reverse()
        for j in range(i,len(pairs)):
            alt.append(int(following[j][alt[-1]]))
        if alt not in alternatives:
            alternatives.append(alt)
        if len(alternatives)>=8:
            break
    return path,best,gaps,alternatives


def hypotheses(events,body):
    """Joint argmax over nearby printed positions and an unmatched state."""
    if not events:
        return dict(sequences=[],mask="",candidates=[],supported=0,cost=2.1,landings=[],local="")
    page=layout(body)
    cells=page["cells"]
    xy=np.array([[c["x"],c["y"]] for c in cells])
    prior=transitions(cells)
    pitch=np.array([page["dx"],page["dy"]])
    noise=np.maximum(pitch*.55,[75,80])
    choices,unary,pairs=[],[],[]
    for e in events:
        offset=(xy-[e["x"],e["y"]])/noise
        loglike=-.5*np.sum(offset**2,axis=1)
        near=[int(k) for k in np.argsort(-loglike)[:3] if loglike[k]>=-2.8]
        choices.append(near+[None])
        unary.append([float(loglike[k]) for k in near]+[-2.1])
        if len(choices)<2:
            continue
        transition=np.zeros((len(choices[-2]),len(choices[-1])))
        if e["kind"]!="start":
            for a,j in enumerate(choices[-2][:-1]):
                for b,k in enumerate(near):
                    s=.28*math.log(max(1e-6,prior[j,k]*len(cells)))
                    step=xy[k]-xy[j]
                    amp=math.hypot(*step)
                    if e["jump"]>=70 and amp>0:
                        angle=math.atan2(-step[1],step[0])
                        s-=.35*(1-math.cos(angle-math.radians(e["angle"])))
                        implied_speed=1000*amp/max(1,e["gap"])
                        s-=.18*min(3,abs(math.log((implied_speed+200)/(e["velocity"]+200))))
                    transition[a,b]=s-.15*min(3,abs(amp-e["jump"])/135)
        pairs.append(transition)
    path,score,gaps,alternatives=solve(unary,pairs)
    def letter(k):
        return cells[k]["letter"] if k is not None else "·"
    def letters(seq):
        return "".join(letter(c[j]) for c,j in zip(choices,seq))
    strings=list(dict.fromkeys(letters(p) for p in [path]+alternatives))[:3]
    mask=[[" " if c==" " else "·" for c in line] for line in page["lines"]]
    supported=set()
    landings=[]
    for i,j in enumerate(path):
        k=choices[i][j]
        if k is None:
            landings.append(None)
            continue
        c=cells[k]
        off=np.abs(xy[k]-[events[i]["x"],events[i]["y"]])
        clear=bool(np.all(off<pitch*.44) and gaps[i]>=.35)
        landings.append(dict(letter=c["letter"],row=c["row"]+1,col=c["col"]+1,clear=clear))
        if clear:
            mask[c["row"]][c["col"]]=c["letter"]
            supported.add(k)
    return dict(sequences=strings,local=letters([int(np.argmax(u)) for u in unary]),
                mask="|".join("".join(line) for line in mask),landings=landings,
                cost=round(max(0.,-score/len(events)),4),supported=len(supported),
                candidates=[[letter(k) for k in c[:-1]] for c in choices])


def explain(signal,result,names):
    if not result:
        return
    for item in result["ranking"][:3]:
        item["alignment"]=hypotheses(signal["events"],names[str(item["id"])])
