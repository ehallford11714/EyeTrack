"""Descriptive, within-reader comparisons. No psychological diagnosis."""
from statistics import median


def mad(a):
    if len(a)<3:
        return None
    m=median(a)
    return round(median(abs(x-m) for x in a))


def summarize(probes,signals):
    correct=[p["rt_us"] for p in probes if p["correct"] and p["rt_us"] is not None]
    lat=[s["latency_us"] for s in signals]
    return dict(correct=len(correct),missed=sum(p["rt_us"] is None for p in probes),
                reaction_us=round(median(correct)) if correct else None,
                reaction_mad_us=mad(correct), latency_us=round(median(lat)) if lat else None,
                latency_mad_us=mad(lat),n=len(lat),
                frame_us=round(median([s["resolution_ms"]*1000 for s in signals])) if signals else None,
                accuracy=round(100*len(correct)/len(probes),1) if probes else None)


def compare(notes):
    """Compare the newest block against earlier blocks of the same task only."""
    if not notes:
        return {}
    current=notes[0]
    earlier=[n for n in notes[1:] if n["task"]==current["task"]]
    out={}
    for key in ("latency_us","latency_mad_us","reaction_us","reaction_mad_us","accuracy"):
        def eligible(n):
            if n[key] is None:
                return False
            if key.startswith("latency"):
                return (n["n"]>=8 and current["frame_us"] and n["frame_us"] and
                        .75<=n["frame_us"]/current["frame_us"]<=1.25)
            return len(n["probes"])==len(current["probes"]) and (key=="accuracy" or n["correct"]>=4)
        reference=[n[key] for n in earlier if eligible(n)][:10]
        if len(reference)>=3 and eligible(current):
            base=median(reference)
            out[key]=dict(base=base,delta=round(current[key]-base,1),n=len(reference))
    return out
