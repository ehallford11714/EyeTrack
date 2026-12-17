"""Two-axis sparse short-time Fourier velocity encoder and phase-aware decoder."""
import numpy as np

RATE, WINDOW, HOP = 30, 16, 4
BINS = WINDOW//2+1


def encode(t,xy,keep=3):
    """Time rows, 9 X bins then 9 Y bins. CSR values retain phase for inversion."""
    t=np.asarray(t,dtype=float)
    xy=np.asarray(xy,dtype=float)
    if (xy.shape!=(len(t),2) or len(t)<3 or not np.isfinite(xy).all()
        or not np.isfinite(t).all() or np.any(np.diff(t)<=0) or not 1<=keep<=BINS
        or not 100<t[-1]-t[0]<=30000):
        raise ValueError("Invalid gaze series for the spectral encoder.")
    grid=np.arange(t[0],t[-1]+1e-5,1000/RATE)
    coords=np.column_stack([np.interp(grid,t,x) for x in xy.T])
    v=np.diff(coords,axis=0)*RATE
    padded=np.pad(v,((WINDOW,WINDOW),(0,0)))
    taper=np.hamming(WINDOW)[:,None]
    indices,values,ptr=[],[],[0]
    for i in range(0,len(padded)-WINDOW+1,HOP):
        domain=np.fft.rfft(padded[i:i+WINDOW]*taper,axis=0).T
        for ch,row in enumerate(domain):
            # Preserve the mean velocity plus the strongest non-DC frequencies.
            top=np.argsort(-np.abs(row[1:]))[:keep-1]+1
            for k in [0]+sorted(top.tolist()):
                v0=row[k]
                if abs(v0)>1e-6:
                    indices.append(ch*BINS+k)
                    values.append([round(float(v0.real),5),round(float(v0.imag),5)])
        ptr.append(len(indices))
    code=dict(format="EyeTrack-STFT-1",shape=[len(ptr)-1,2*BINS],indptr=ptr,indices=indices,
              data=values,hz=RATE,window=WINDOW,hop=HOP,t0_ms=float(grid[0]),n=len(coords),
              first=coords[0].tolist(),last=coords[-1].tolist())
    restored=decode(code)
    err=float(np.sqrt(np.mean(np.sum((coords-restored)**2,axis=1))))
    return code, round(err,2)


def dense(code):
    m,n=code["shape"]
    if code["format"]!="EyeTrack-STFT-1" or n!=2*BINS or not 1<=m<=240:
        raise ValueError("Unexpected spectral shape.")
    a=np.zeros((m,n),complex)
    ptr=code["indptr"]
    for k in range(m):
        sl=slice(ptr[k],ptr[k+1])
        a[k,code["indices"][sl]]=[complex(*v) for v in code["data"][sl]]
    return a


def decode(code):
    """Inverse real FFT, normalized overlap-add and endpoint-constrained integration."""
    if not 3<=code["n"]<=901:
        raise ValueError("Invalid encoded duration.")
    rows=dense(code).reshape(-1,2,BINS)
    taper=np.hamming(WINDOW)[:,None]
    n=code["n"]-1
    v=np.zeros((n+2*WINDOW,2))
    total=np.zeros((len(v),1))
    for i,row in enumerate(rows):
        s=slice(i*HOP,i*HOP+WINDOW)
        v[s]+=np.fft.irfft(row,n=WINDOW,axis=1).T*taper
        total[s]+=taper**2
    v=v[WINDOW:WINDOW+n]/np.maximum(total[WINDOW:WINDOW+n],1e-9)
    coords=np.vstack([np.zeros(2),np.cumsum(v,axis=0)/RATE])+code["first"]
    coords+=np.linspace(0,1,len(coords))[:,None]*(code["last"]-coords[-1])
    return coords


def attach(signal,t,xy):
    code,error=encode(t,xy)
    # Fixed-length log spectral envelope for comparisons between recordings.
    power=np.log1p(abs(dense(code))/100)
    pooled=np.stack([np.interp(np.linspace(0,1,12),np.linspace(0,1,len(v)),v) for v in power.T])
    pooled/=max(1e-8,np.linalg.norm(pooled))
    signal.update(matrix=code,rmse_px=error,spectrum=pooled.ravel().round(5).tolist())
    return signal


def visualize(signal):
    """Decode on demand. Preserve independent measurements for the plot."""
    code=signal["matrix"]
    xy=decode(code)
    signal["reconstruction"]=[[round(code["t0_ms"]+i*1000/RATE,2),round(x,1),round(y,1)]
                                for i,(x,y) in enumerate(xy)]
    signal["heat"]=np.log1p(abs(dense(code))).T.round(2).tolist()
    return signal


if __name__=="__main__":
    import argparse
    import csv
    import json
    from pathlib import Path
    parser=argparse.ArgumentParser(description="Decode an EyeTrack sparse matrix into approximate screen coordinates.")
    parser.add_argument("matrix",type=Path)
    parser.add_argument("output",type=Path,help="A new CSV file")
    args=parser.parse_args()
    if args.matrix.stat().st_size>1000000:
        parser.error("Unexpected matrix size")
    code=json.loads(args.matrix.read_text("utf8"))
    coords=decode(code)
    start=float(code["t0_ms"])
    with args.output.open("x",encoding="utf8",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["ms","x","y"])
        for i,(x,y) in enumerate(coords):
            writer.writerow([round(start+i*1000/RATE,3),round(x,2),round(y,2)])
