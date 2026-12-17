"""Geometric interpretations of decoded eye traces. No monocular depth estimation."""
import math
import numpy as np
import codec


def trajectory(points,dwell):
    """Generate a synthetic series with a common time base for both views."""
    pts=np.asarray(points,dtype=float)
    if (pts.ndim!=2 or pts.shape[1]!=3 or not 2<=len(pts)<=32 or
            not np.isfinite(pts).all() or np.any(pts<0) or np.any(pts>[1200,720,1200])):
        raise ValueError("Supply 2–32 targets in the drawing area.")
    if not 90<=dwell<=600:
        raise ValueError("Dwell must be between 90 and 600 ms.")
    hold=round(dwell*codec.RATE/1000)
    samples=[pts[0]]*hold
    # A design curve with smooth starts and stops. It does not simulate measured physiology.
    for prev,current in zip(pts,pts[1:]):
        for u in (.25,.5,.75,1.):
            samples.append(prev+(current-prev)*(10*u**3-15*u**4+6*u**5))
        samples.extend([current]*hold)
    return np.arange(len(samples))*1000/codec.RATE,np.array(samples)


def preset():
    theta=np.linspace(0,2*np.pi,22)
    return np.column_stack((600+150*(np.sin(theta)+2*np.sin(2*theta)),
                            360+102*(np.cos(theta)-2*np.cos(2*theta)),
                            600+270*np.sin(3*theta))).round().astype(int).tolist()


def tube(path,radius=11.,sides=12):
    """Sweep circular rings along a polyline using a transported local normal."""
    valid=np.r_[True,np.linalg.norm(np.diff(path,axis=0),axis=1)>1e-4]
    path=path[valid]
    if len(path)<2:
        raise ValueError("Move at least one drawing target.")
    length=np.r_[0,np.cumsum(np.linalg.norm(np.diff(path,axis=0),axis=1))]
    dist=np.linspace(0,length[-1],min(210,max(25,int(length[-1]/22))))
    center=np.column_stack([np.interp(dist,length,col) for col in path.T])
    tangents=np.gradient(center,axis=0)
    theta=np.arange(sides)*2*np.pi/sides
    verts=[]
    normal=np.array([0.,1.,0.])
    for i,tangent in enumerate(tangents):
        if np.linalg.norm(tangent)<1e-8:
            tangent=center[i]-center[i-1]
        tangent=tangent/max(np.linalg.norm(tangent),1e-12)
        normal=normal-np.dot(normal,tangent)*tangent
        if np.linalg.norm(normal)<1e-6:
            normal=np.cross(tangent,np.eye(3)[np.argmin(abs(tangent))])
        normal=normal/max(1e-10,np.linalg.norm(normal))
        second=np.cross(tangent,normal)
        verts.extend(center[i]+radius*(np.outer(np.cos(theta),normal)+np.outer(np.sin(theta),second)))
    faces=[]
    for i in range(len(center)-1):
        for j in range(sides):
            a=i*sides+j
            b=i*sides+(j+1)%sides
            faces.extend([[a,b,a+sides],[b,b+sides,a+sides]])
    end=len(verts)
    verts.extend([center[0],center[-1]])
    for j in range(sides):
        k=(j+1)%sides
        faces.extend([[end,k,j],[end+1,end-sides+j,end-sides+k]])
    return np.array(verts),faces


def relief(code):
    energy=np.log1p(np.linalg.norm(codec.dense(code).reshape(-1,2,codec.BINS),axis=1))
    h=300*energy/max(.001,energy.max())
    rows,cols=h.shape
    vertices=[[1000*(i/(rows-1)-.5),h[i,j],550*(j/(cols-1)-.5)] for i in range(rows) for j in range(cols)]
    faces=[]
    for i in range(rows-1):
        for j in range(cols-1):
            a=i*cols+j
            faces.extend([[a,a+1,a+cols],[a+1,a+1+cols,a+cols]])
    return np.array(vertices),faces


def build(p,record=None):
    mode=p.get("mode","paired")
    keep=int(p.get("keep",3))
    dwell=int(p.get("dwell",240))
    if not 1<=keep<=codec.BINS or mode not in ("paired","time","speed","spectrum"):
        raise ValueError("Unknown 3D settings.")
    if record is not None:
        if mode=="paired":
            raise ValueError("A second matched projection is required for paired views.")
        front=record["matrix"]
        hz=int(p.get("rate",120))
        xy=codec.upsample(front,hz,refined=not p.get("legacy",False))
        err=record["rmse_px"]
        controls=None
    else:
        hz=codec.RATE
        controls=p.get("points") if p.get("points") is not None else preset()
        t,samples=trajectory(controls,dwell)
        front,err=codec.encode(t,samples[:,:2],keep)
        xy=codec.decode(front)
    n=len(xy)
    z=np.linspace(-340,340,n)
    rmse3=None
    side=None
    if mode=="paired":
        # Orthographic front (X,Y) and side (Z,Y) with known scale, axes
        # and sample correspondences. Only decoded coordinates enter the mesh.
        side,_=codec.encode(t,samples[:,[2,1]],keep)
        zy=codec.decode(side)
        xy[:,1]=(xy[:,1]+zy[:,1])/2
        z=zy[:,0]-600
        err3=np.column_stack([xy,z+600])-samples[:n]
        rmse3=round(float(np.sqrt(np.mean(np.sum(err3**2,axis=1)))),4)
    elif mode=="speed":
        speed=np.linalg.norm(np.gradient(xy,axis=0),axis=1)*hz
        z=380*np.log1p(speed/250)/max(.01,np.log1p(speed.max()/250))
    xyz=np.column_stack([xy[:,0]-600,360-xy[:,1],z])
    verts,faces=relief(front) if mode=="spectrum" else tube(xyz,radius=float(np.clip(int(p.get("radius",13)),4,30)))
    return dict(mode=mode,hz=hz,vertices=verts.round(5).tolist(),faces=faces,path=xyz.round(3).tolist(),
                controls=controls,rmse3=rmse3,front_error=err,front=front,side=side,
                size=len(front["indices"]),capacity=math.prod(front["shape"]))
