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


OUTPUT_RATES=(30,60,120,240)


def refine(code,steps=48):
    """Recover native samples by alternating retained-coefficient and trajectory constraints.

    Empty CSR entries are unobserved. Each iteration substitutes the saved
    complex entries into a consistent overlapping analysis of the last velocity.
    Only matrix metadata and values are inputs. No reference paths or labels.
    """
    base=decode(code)
    if steps==0:
        return base
    if not 0<steps<=128:
        raise ValueError("Invalid refinement count.")
    n=len(base)-1
    target=dense(code).reshape(-1,2,BINS)
    if len(target)!=(n+WINDOW)//HOP+1:
        raise ValueError("Window count does not match the encoded duration.")
    known=np.abs(target)>0
    pos=HOP*np.arange(len(target))[:,None]+np.arange(WINDOW)
    w=np.hamming(WINDOW)[None,None,:]
    weight=np.bincount(pos.ravel(),np.tile(w.ravel()**2,len(target)),minlength=n+2*WINDOW)
    inside=slice(WINDOW,WINDOW+n)
    buf=np.zeros((n+2*WINDOW,2))
    v=np.diff(base,axis=0)*RATE
    goal=(base[-1]-base[0])*RATE/n
    for _ in range(steps):
        buf[inside]=v
        spec=np.fft.rfft(buf[pos].transpose(0,2,1)*w,axis=-1)
        spec[known]=target[known]
        blocks=np.fft.irfft(spec,n=WINDOW,axis=-1)*w
        buf.fill(0)
        np.add.at(buf,pos,blocks.transpose(0,2,1))
        v=buf[inside]/weight[inside,None]
        v+=goal-v.mean(axis=0)
        buf.fill(0)
    return base[0]+np.vstack([np.zeros(2),np.cumsum(v,axis=0)/RATE])


def interpolate(coords,hz=120,method="cubic"):
    """Uniform, per-axis, shape-preserving Hermite interpolation or linear baseline."""
    if hz not in OUTPUT_RATES or method not in ("linear","cubic"):
        raise ValueError("Choose 30, 60, 120 or 240 Hz and linear or cubic interpolation.")
    a=np.asarray(coords,dtype=float)
    if a.ndim!=2 or len(a)<2 or not np.isfinite(a).all():
        raise ValueError("Expected a finite series of points.")
    factor=int(hz)//RATE
    if factor==1:
        return a.copy()
    d=np.diff(a,axis=0)
    u=(np.arange(factor)/factor)[None,:,None]
    if method=="linear" or len(a)==2:
        values=a[:-1,None,:]+u*d[:,None,:]
    else:
        slopes=np.zeros_like(a)
        left,right=d[:-1],d[1:]
        np.divide(2*left*right,left+right,out=slopes[1:-1],where=left*right>0)
        for k,x,y in [(0,d[0],d[1]),(-1,d[-1],d[-2])]:
            one_sided=(3*x-y)/2
            slopes[k]=np.sign(x)*np.clip(one_sided*np.sign(x),0,3*abs(x))
        values=(a[:-1,None,:]+(3*u**2-2*u**3)*d[:,None,:]
                +u*(1-u)**2*slopes[:-1,None,:]-u**2*(1-u)*slopes[1:,None,:])
    return np.vstack([values.reshape(-1,a.shape[1]),a[-1]])


def upsample(code,hz=120,method="cubic",refined=True):
    """A denser model output. The physical sample rate never changes."""
    native=refine(code) if refined else decode(code)
    return interpolate(native,hz,method)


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
    xy=upsample(code)
    signal["reconstruction_hz"]=120
    signal["reconstruction"]=[[round(code["t0_ms"]+i*1000/120,2),round(x,1),round(y,1)]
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
    parser.add_argument("--rate",type=int,choices=OUTPUT_RATES,default=30)
    parser.add_argument("--refine",action="store_true",help="Refine the original 30 Hz grid too.")
    parser.add_argument("--method",choices=("cubic","linear","legacy"),default="cubic",
                        help="Legacy uses the original one-pass inverse with linear interpolation.")
    args=parser.parse_args()
    if args.matrix.stat().st_size>1000000:
        parser.error("Unexpected matrix size")
    code=json.loads(args.matrix.read_text("utf8"))
    refined=(args.refine or args.rate!=RATE) and args.method!="legacy"
    coords=upsample(code,args.rate,"linear" if args.method=="legacy" else args.method,refined)
    start=float(code["t0_ms"])
    with args.output.open("x",encoding="utf8",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["ms","x","y"])
        for i,(x,y) in enumerate(coords):
            writer.writerow([round(start+i*1000/args.rate,3),round(x,2),round(y,2)])
