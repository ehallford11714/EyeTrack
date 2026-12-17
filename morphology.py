"""An inspectable, limited English morphology and dependency prior. No answer keys."""
import re
from functools import lru_cache
import numpy as np

LEXICON={
    "det":"a an the my her his each our your their this that some any its",
    "sg":"book dog cat bird owl fly sky rain light sound child star moon river valley sea wave day night tree house road flower forest leaf fish cloud sun morning dusk dawn water shore city room mouse time year garden field bridge friend wind door girl boy town hand eye word letter reader passage minute hare",
    "base":"fly roll fall rise run walk sing swim eat grow bloom read see look jump bend turn shine start stop move blow open close play sleep talk go come sit stand leave take give make love follow watch write break cross feel say think last wind flow pass set call know find drive build ask",
    "prep":"in at on to for from by over under across into near with of through after before behind beside around out down up off past above",
    "adv":"soon again away slowly quickly here there softly now then very still east west north south often never always",
    "adj":"old new small quiet bright little dark large slow red green blue long last first young good great white clear black few many",
    "pl":"children people we they you men women",
    "third":"is has does",
    "past":"was were had did said saw went came ran sang fell took made knew found",
}
ROOTS={k:set(s.split()) for k,s in LEXICON.items()}
LINKS={
    "det":{"sg","pl","adj"},"adj":{"sg","pl","adj"},
    "sg":{"third","past","prep","adv"},"pl":{"base","past","prep","adv"},
    "base":{"prep","adv","det","pl","sg"},"third":{"prep","adv","det","pl","sg","adj","progressive"},
    "past":{"prep","adv","det","pl","sg","adj","progressive"},
    "prep":{"det","sg","pl","adj"},"adv":{"base","third","past","prep","adv"},
    "progressive":{"prep","adv","det","pl","sg"}
}
AGREEMENT={("sg","base"),("pl","third")}


@lru_cache(maxsize=8192)
def analyses(word):
    word=word.lower()
    values=[(word,"",role) for role,roots in ROOTS.items() if word in roots]
    for suffix,role in (("ies","third"),("es","third"),("s","third"),("ed","past"),("ing","progressive")):
        if not word.endswith(suffix):
            continue
        stem=word[:-len(suffix)]
        roots=[stem+"y"] if suffix=="ies" else [stem]
        if suffix in ("ed","ing"):
            roots.extend([stem+"e",stem[:-1] if stem[-1:]==stem[-2:-1] else ""])
        for root in roots:
            if root in ROOTS["base"]:
                values.append((root,suffix,role))
            if role=="third" and root in ROOTS["sg"]:
                values.append((root,suffix,"pl"))
    return tuple(dict.fromkeys(values)) or ((word,"","other"),)


def link(a,b):
    if "other" in (a,b):
        return 0.
    if (a,b) in AGREEMENT:
        return -1.
    return .65 if b in LINKS.get(a,()) else -.35


def parse(text):
    tokens=re.findall("[a-z]+",text.lower())
    if not tokens:
        return dict(parts=[],penalty=.5)
    options=[analyses(w) for w in tokens]
    states=[(0.,[entry]) for entry in options[0]]
    for group in options[1:]:
        states=[max(((s+link(path[-1][2],entry[2]),path+[entry]) for s,path in states),
                    key=lambda z:z[0]) for entry in group]
    score,path=max(states,key=lambda z:z[0])
    parts=[dict(word=w,root=r,ending=e,role=k) for w,(r,e,k) in zip(tokens,path)]
    return dict(parts=parts,penalty=round(.5-.5*score/max(1,len(tokens)-1),5))


def rank(result,labels):
    """Secondary motion plus grammar ranking. The saved gaze verdict is immutable."""
    out=[]
    for r in result["ranking"]:
        if "path_distance" not in r:
            continue
        syntax=parse(labels[str(r["id"])])
        out.append(dict(id=r["id"],**syntax,motion=r["path_distance"],
                    layout=round(.025*r.get("landing_cost",0),6),
                    original=r["distance"],grammar=round(.01*syntax["penalty"],6),
                    adjusted=round(r["path_distance"]+.01*syntax["penalty"],6)))
    return sorted(out,key=lambda r:r["adjusted"])


def revise(p,vocab):
    """Two soft passes. Marginalize ambiguous roles instead of forcing a parse."""
    roles=list(LINKS)+["other"]
    mapping=np.zeros((len(vocab),len(roles)))
    for i,word in enumerate(vocab):
        group=analyses(word)
        for _,_,k in group:
            mapping[i,roles.index(k)]+=1/len(group)
    relation=np.array([[link(a,b) for b in roles] for a in roles])
    q=p.copy()
    for _ in range(2):
        mass=q@mapping
        bias=np.zeros_like(mass)
        bias[1:]+=mass[:-1]@relation
        bias[:-1]+=mass[1:]@relation.T
        q=p*np.exp(.6*(bias@mapping.T))
        q/=q.sum(1,keepdims=True)
    return q
