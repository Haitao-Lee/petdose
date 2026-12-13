"""Inference from SPOT-trained AGUA CERT, its gate response, and original PET/CT."""
from pathlib import Path
import numpy as np
from scipy.ndimage import maximum_filter, gaussian_filter, uniform_filter
from cert_multiscale_postprocess import box, scatter_proxy

UNIT = 1e-7
GATE = {13,14}
REGION = {15,16}
PAIRS = [(0,1),(1,2),(0,8),(2,8),(3,8),(5,8),(4,8),(0,6),(6,7),
         (6,8),(7,9),(8,9),(2,5),(3,5),(4,5),(10,8),(0,11),(2,11),(4,10),
         (17,8),(17,9),(18,8),(19,8),(20,9),(21,5),(21,8),(22,8),(22,9),
         (13,0),(13,8),(13,2),(14,5),(14,9),(13,14),(15,13),(16,14),
         (15,8),(16,6),(16,5),(15,2),(16,9),(18,19),(20,5),(22,17)]

def smooth(x):
    t=np.clip(x,0.,1.)
    return t*t*(3.-2.*t)

def gate_features(gate):
    if not np.isfinite(gate).all():
        raise ValueError("Invalid AGUA gate")
    # Normalize dynamic range independently of reference labels.
    lo,hi=np.percentile(gate[::3,::3,::3],[1.,99.])
    scaled=(gate-lo)/max(hi-lo,1e-6)
    return [np.clip(12+39*v,0,63).astype(np.uint8) for v in (scaled,uniform_filter(scaled,3))]

def inputs(raw,pet,hu,spacing):
    if raw.shape!=pet.shape or raw.shape!=hu.shape or raw.max()<=0:
        raise ValueError("Invalid or mismatched original grid")
    p=np.maximum(pet,0)
    total=p.sum(dtype=float)*np.prod(spacing)/1000
    if total<=0:
        raise ValueError("PET requires positive total activity")
    p*=1e6/total
    d=np.maximum(raw,0)/UNIT
    density=np.clip(1+hu/1000,0,2.5)
    near=gaussian_filter(p,1.7/spacing,mode="constant")
    medium=box(p,spacing,9.)
    far=box(p,spacing,27.)
    scatter=scatter_proxy(p,spacing)
    local_density=gaussian_filter(density,2.4/spacing,mode="constant")
    occupancy=box(density,spacing,15.)
    # A continuous positive scale prevents quantizing the predicted dose itself.
    activity_scale=.14*(.55*p+.45*near)/np.maximum(.18,.5*density+.5*local_density)
    prior=.45*d+.55*activity_scale
    region=maximum_filter(d,3)/d.max()
    mask=region>.2
    def q(v):
        return np.clip(v,0,63).astype(np.uint8)
    def log(v):
        return q(18+4*np.log2(np.maximum(v,1e-4)))
    x=[log(d),log(box(d,spacing,9.)),log(p),log(medium),log(far),log(scatter),
       log((d+1)/(p+.125)),log((d+1)/(scatter+.125)),q(25*density),q(25*occupancy),
       log((medium+.125)/(scatter+.125)),np.full(d.shape,log(d.max()),np.uint8),
       log(1000*d/d.max()),np.zeros_like(mask,np.uint8),np.zeros_like(mask,np.uint8),
       mask.astype(np.uint8)*63,log(1000*region),q(25*local_density),
       log((d+1)/(activity_scale+1)),log((p+.1)/(near+.1)),log(near),
       np.full(d.shape,q(np.prod(spacing)/2),np.uint8),log(prior)]
    hot=np.flatnonzero((d>.035*d.max())|(prior>.045*d.max()))
    def at(a):
        return a.ravel()[hot]
    # Continuous features for small, high-dose volumes where bins lose resolution.
    h=np.column_stack([at(v) for v in (d,p,near,medium,far,scatter,density,local_density,
                                      occupancy,activity_scale,prior,region,mask)])
    h=np.column_stack((h,at(d)/(at(activity_scale)+1),at(p)/(at(near)+.1),
                       np.full(hot.size,np.prod(spacing)),np.full(hot.size,d.max()))).astype(np.float32)
    return np.stack(x),prior,hot,h

def insert_gate(x,hot,h,gate):
    if gate.shape!=x.shape[1:]:
        raise ValueError("Gate grid mismatch")
    x[13],x[14]=gate_features(gate)
    return np.column_stack((h,gate.ravel()[hot],x[14].ravel()[hot]))

def fields(x,prior,hot,h,model):
    outputs=[]
    for expert in model["tables"]:
        residual=np.full(prior.shape,expert["mean"],np.float32)
        for (i,j),table in zip(model["pairs"],expert["grids"]):
            residual+=table[x[i],x[j]]
        outputs.append(np.maximum(0,(prior+1)*np.exp(np.clip(residual,-4,4))-1))
    prediction=model["hot"].predict(h[:,model["columns"]])
    local=np.maximum(0,(prior.ravel()[hot]+1)*np.exp(np.clip(prediction,-3,3))-1)
    return (*outputs,local)

def combine(raw,hot,fields,cutoff,policy):
    ordinary,foreground,regional,local=fields
    strength,start,width,hot_strength,regional_strength=policy
    signal=smooth((ordinary*UNIT/cutoff-start)/width)
    low=ordinary+strength*signal*(foreground-ordinary)
    # The inference surrogate for the 2% region uses the estimated peak only.
    relative=ordinary/max(.02*float(local.max()),1e-6)
    support=smooth((relative-.18)/.62)*(1-smooth((relative-1.)/2.))
    low+=regional_strength*support*(regional-low)
    # Transition to the high-dose estimator before entering the predicted SPOT zone.
    share=hot_strength*smooth((raw.ravel()[hot]/raw.max()-.04)/.14)
    low.ravel()[hot]+=share*(local-low.ravel()[hot])
    return (np.maximum(low,0)*UNIT).astype(np.float32)

def predict(raw,pet,hu,spacing,gate,model):
    x,prior,hot,h=inputs(raw,pet,hu,spacing)
    h=insert_gate(x,hot,h,gate)
    return combine(raw,hot,fields(x,prior,hot,h,model),model["cutoff"],model["policy"])
