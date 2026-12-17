"""Bidirectional dependency attention over uncertain distributions, with no text prompt."""
from collections import Counter
import numpy as np
from scipy.sparse import csr_matrix

OFFSETS=(-2,-1,1,2)


def softmax(x):
    a=np.exp(x-x.max(axis=1,keepdims=True))
    return a/a.sum(axis=1,keepdims=True)


class Context:
    """Learn conditional token distributions at each signed distance.

    A key/value is a neighboring *distribution* projected through that
    dependency. Attention compares it with the local query by cosine similarity.
    """
    def __init__(self,vocab,documents):
        self.vocab=vocab
        ids={w:i for i,w in enumerate(vocab)}
        docs=[[ids[w] for w in doc] for doc in documents]
        counts=Counter(i for doc in docs for i in doc)
        n=len(ids)
        freq=np.array([counts[i]+.5 for i in range(n)])
        self.prior=freq/freq.sum()
        self.links=[]
        for offset in OFFSETS:
            pairs=[(i,doc[j+offset]) for doc in docs for j,i in enumerate(doc) if 0<=j+offset<len(doc)]
            target,source=zip(*pairs) if pairs else ([],[])
            table=csr_matrix((np.ones(len(pairs)),(target,source)),shape=(n,n))
            total=np.asarray(table.sum(axis=0)).ravel()
            self.links.append(table.multiply(1/(total+1)).tocsr())

    def fill(self,scores,steps=3,masked=None):
        n,v=scores.shape
        prior=self.prior
        logits=20*(scores-prior)+.45*np.log(prior)
        if masked is not None:
            logits[masked]=.45*np.log(prior)
        initial=softmax(logits)
        p=initial.copy()
        weights=np.zeros((n,4))
        if n<2 or v<2:
            return p,weights
        # Entropy controls how much each slot can be revised. All updates
        # within a round use the same old distribution, in both directions.
        uncertainty=-(initial*np.log(initial+1e-24)).sum(axis=1)/np.log(v)
        for _ in range(steps):
            keys=[]
            affinity=[]
            for shift,table in zip(OFFSETS,self.links):
                index=np.arange(n)+shift
                valid=(index>=0)&(index<n)
                other=p[np.clip(index,0,n-1)]
                predicted=(table@other.T).T
                predicted+=np.maximum(0,1-predicted.sum(1))[:,None]*prior
                norm=np.linalg.norm(p,axis=1)*np.linalg.norm(predicted,axis=1)
                score=3*np.sum(p*predicted,axis=1)/np.maximum(norm,1e-12)
                score+=np.log(.05+other.max(1))-.65*(abs(shift)-1)
                affinity.append(np.where(valid,score,-1e6))
                keys.append(predicted)
            weights=softmax(np.column_stack(affinity))
            context=sum(w[:,None]*k for w,k in zip(weights.T,keys))
            lift=np.clip(np.log((context+1e-12)/prior),-4,4)
            p=softmax(logits+1.6*uncertainty[:,None]*lift)
        return p,weights

    def render(self,p,weights,details=True):
        order=np.argsort(-p,axis=1,kind="stable")[:,:3]
        guess=[self.vocab[row[0]] for row in order]
        if not details:
            return guess,[]
        slots=[]
        for i,indices in enumerate(order):
            top=p[i,indices]
            uncertain=len(top)<2 or top[0]<.45 or top[0]-top[1]<.15
            slots.append(dict(uncertain=bool(uncertain),
                choices=[[self.vocab[j],round(float(p[i,j]),5)] for j in indices],
                attention=weights[i].round(4).tolist()))
        return guess,slots
