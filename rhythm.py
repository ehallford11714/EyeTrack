"""Relative saccade sequencing and extent controls for known-format documents."""
import numpy as np
from scipy.special import ndtr
from trajectory_engine import coords, at_time, soft


def profiles(raw):
    x,y,a,v,t=coords(raw)
    # Long leftward jumps with mild downward deflection are plausible line breaks.
    sw=ndtr((-x-12)/1.6)*ndtr((.4-y)/.45)*ndtr((y+5)/.8)
    ret=ndtr((-x-10)/2)*ndtr((5-abs(y))/.75)
    forward=np.where((x>-10)&(abs(y)<4),np.clip(x,-9,12),0)
    phase=sw+.018
    travel=np.clip(abs(x),.5,20)
    low=np.clip(-x-10,0,14)*ret
    # Record total amounts separately because they can reveal document extent.
    totals=np.array([len(x),t.sum(),a.sum(),travel.sum(),abs(x).sum(),forward.sum(),
        sw.sum(),ret.sum(),low.sum(),(-x*sw).sum(),(-x*ret).sum(),np.maximum(x,0).sum(),
        np.maximum(-y,0).clip(0,3).sum(),(x<-15).sum(),(x<-20).sum(),
        ((x<-10)&(y<-0.5)&(y>-3.5)).sum(),np.sum((x<-8)&(x>-18)&(y<0))])
    # Graded counts can distinguish short lines from a complete sweep.
    ranges=[]
    for lim in (0,-.5,.7):
        for bottom in (-3,-5):
            p=ndtr((lim-y)/.42)*ndtr((y-bottom)/.55)
            for edge in (7,10,14,17,20,22,24):
                ranges.append((ndtr((-x-edge)/.75)*p).sum())
    ext=np.r_[totals,ranges]
    horizontal=soft(x,[-24,-22,-20,-18,-16,-12,-8,-4,-1,1,3,6],.8)
    vertical=soft(y,[-5,-3,-2.25,-1.7,-1.2,-.8,-.3,.3,.85,2,5],.22)
    joint=(horizontal[:,:,None]*vertical[:,None,:]).reshape(len(x),-1)
    # Sweeps conditioned on the following corrective movement.
    follow=np.r_[x[1:],0]
    pair=np.c_[sw,sw*x,sw*y,ret,ret*x,ret*y,ret*np.minimum(follow,0),
               sw*np.log(t),ret*np.log(v),ret*follow,abs(y)>4,forward,low]
    q=np.c_[horizontal,vertical,joint,pair]
    w=np.where((x>-10)&(x<14)&(abs(y)<3.5),np.maximum(0,x),0)+.1
    # Independent progress clocks for noisy re-reading, skipping and returns.
    blend=phase/phase.mean()+w/w.mean()+travel/travel.mean()
    j=np.flatnonzero((x<-9)&(y<.6)&(y>-5))
    if not len(j):
        condensed=np.zeros((1,28))
    else:
        condensed=np.c_[horizontal[j],vertical[j],follow[j],np.log(t[j]),np.diff(j,prepend=0)]
    return dict(extent=ext, return_order=at_time(condensed,np.ones(len(condensed)),(8,16,32)),
        jump_progress=at_time(q,blend,(4,8,16,32)), travel_order=at_time(q,travel,(4,8,16,32)),
        read_ahead=at_time(q,w,(4,8,16,32)), return_timing=at_time(pair,blend,(4,8,16,32)),
        stage_counts=at_time(q,phase,(4,8,16,32))*sw.sum())
