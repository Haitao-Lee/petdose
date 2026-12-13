"""Frozen PET/CT multiscale corrections after the 80% spatial CERT stage."""
from pathlib import Path
from tempfile import NamedTemporaryFile
import argparse
import hashlib
import nibabel as nib
import numpy as np
from scipy.ndimage import affine_transform, uniform_filter
from scipy.signal import fftconvolve

U = 1e-7
MODEL_DIR = Path(__file__).resolve().parent / "cert_calibration" / "multiscale"
PAIRS = ((0, 1), (1, 2), (0, 8), (2, 8), (3, 8), (5, 8), (4, 8), (0, 6), (6, 7), (6, 8), (7, 9), (8, 9), (2, 5), (3, 5), (4, 5), (10, 8), (0, 11), (2, 11), (4, 10), (0, 12))
MODEL_HASHES = {'model.npz': '0daea51b2fe730cf7909c1e79d275b563484b95ad40fa046776e62b99bad0d38', 'foreground_dvh_model.npz': '386951b55496c68f7555135d3ae7aba179b33935bca1332111eab6306fc158d7', 'conditional_model.npz': '02cc7308e42a51f0f4b8f5c33734c8f67fb14384319221511707d5d435aa80b3'}
CUTOFF = 3.508731024339795e-07
GAIN = 0.9847352141341104


def box(x, spacing, width):
    size = tuple((2*np.maximum(0,np.rint((width/spacing-1)/2)).astype(int)+1).tolist())
    return uniform_filter(x, size=size, mode="constant")


def scatter_proxy(pet, spacing):
    step = np.maximum(1,np.rint(12/spacing).astype(int))
    pads = tuple((0,int((-n)%s)) for n,s in zip(pet.shape,step))
    padded = np.pad(pet,pads)
    a,b,c = step
    coarse = padded.reshape(padded.shape[0]//a,a,padded.shape[1]//b,b,padded.shape[2]//c,c).mean(axis=(1,3,5))
    coarse_spacing = spacing*step
    rad = np.ceil(240/coarse_spacing).astype(int)
    z,y,x = np.ogrid[tuple(slice(-i,i+1) for i in rad)]
    r2 = sum((axis*h)**2 for axis,h in zip((z,y,x),coarse_spacing))
    kernel = np.exp(-np.sqrt(r2)/120.)/(r2+(.5*np.prod(coarse_spacing)**(1/3))**2)
    kernel[r2>240**2]=0.
    field = fftconvolve(coarse,(kernel/kernel.sum()).astype(np.float32),mode="same")
    return affine_transform(field,np.diag(1./step),offset=-(step-1)/(2*step),output_shape=pet.shape,
                            order=1,mode="nearest",prefilter=False)


def features(base, pet, ct, spacing, ix=None):
    """Each physical scale is defined in mm. No reference doses enter inference."""
    vox_ml = np.prod(spacing)/1000.
    mass = float(np.sum(np.maximum(pet,0),dtype=np.float64))*vox_ml
    assert mass>0 and base.max()>0
    activity = np.maximum(pet,0)*(1e6/mass)
    def take(a):
        return a.ravel() if ix is None else a.ravel()[ix]
    def quantize(a):
        return np.clip(a,0,63).astype(np.uint8)
    def logbin(a):
        return quantize(18+4*np.log2(np.maximum(a,1e-4)))
    dose = np.maximum(take(base)/U,0)
    activity_bins = [take(activity),take(box(activity,spacing,9.)),take(box(activity,spacing,27.)),
                     take(scatter_proxy(activity,spacing))]
    density = np.maximum(0.,np.minimum(2.5,(ct+1000.)/1000.))
    # Ratios expose disagreement between the incoming network and activity channels.
    return [logbin(dose),logbin(take(box(base,spacing,9.))/U)] + [logbin(v) for v in activity_bins] + [
        logbin((dose+1)/(activity_bins[0]+.125)),
        logbin((dose+1)/(activity_bins[-1]+.125)),
        quantize(25*take(density)),quantize(25*take(box(density,spacing,15.))),
        logbin((activity_bins[1]+.125)/(activity_bins[-1]+.125)),
        np.full(dose.shape,logbin(base.max()/U),dtype=np.uint8),
        logbin(1000*np.maximum(dose,0)*U/base.max())]


def correct(base, predicted, alpha, anchor):
    y=np.maximum(0,base+alpha*(predicted-base))
    if anchor:
        # Keep only the incumbent peak and cap the rest strictly below it.
        m=base.max()
        np.minimum(y,np.nextafter(m,np.float32(0)),out=y)
        y.ravel()[base.argmax()]=m
    return y


def projected(base,x,model):
    ln=np.full(base.size,float(model["intercept"]),dtype=np.float32)
    for (i,j),table in zip(PAIRS,model["tables"]):
        ln+=table[x[i],x[j]]
    return np.maximum(0,(np.maximum(base,0)+U)*np.exp(np.clip(ln.reshape(base.shape),-3,3))-U)


def dose_policy(base,ordinary,enriched,weight,anchor):
    frac=np.maximum(base,ordinary)/base.max()
    # Smoothly remove the extra foreground weighting across the 5–18% dose band.
    t=np.clip((frac-.05)/.13,0.,1.)
    cold=1-t*t*(3-2*t)
    mixture=ordinary+weight*cold*(enriched-ordinary)
    return correct(base,mixture,1.,anchor)


def smooth(t):
    t=np.clip(t,0.,1.)
    return t*t*(3.-2.*t)


def combine(base,normal,enriched,conditional,cutoff,gain,mix,start,anchor):
    stable=dose_policy(base,normal,enriched,.75,False)
    # Support depends only on the standard (unenriched) dose estimate.
    signal=smooth((normal/cutoff-start)/.65)
    cold=1-smooth((np.maximum(normal,base)/base.max()-.035)/.09)
    pred=np.maximum(0,stable+mix*signal*cold*(conditional-stable))
    if anchor:
        return correct(base,pred,1.,True)
    peak=pred.max()
    return pred*(1+(gain-1)*smooth((pred/peak-.72)/.28))


def load_models(mode):
    if mode not in ("standard", "weighted", "conditional"):
        raise ValueError(f"Unknown calibration {mode}")
    names = ["model.npz", "foreground_dvh_model.npz", "conditional_model.npz"]
    count = {"standard": 1, "weighted": 2, "conditional": 3}[mode]
    out = []
    for name in names[:count]:
        path = MODEL_DIR / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != MODEL_HASHES[name]:
            raise ValueError(f"Frozen multiscale weights differ: {path}")
        with np.load(path, allow_pickle=False) as file:
            if not np.array_equal(file["pairs"], PAIRS):
                raise ValueError(f"Feature order differs: {path}")
            out.append({key: file[key] for key in ("intercept","tables")})
    return out


def apply_nifti(spatial80_gy, pet_file, ct_file, dest, mode, models):
    paths = list(map(Path, (spatial80_gy, pet_file, ct_file)))
    dest = Path(dest)
    if dest.resolve() in {p.resolve() for p in paths}:
        raise ValueError("Input and output files must differ")
    im, pet_im, ct_im = map(nib.load, paths)
    if len(im.shape) != 3 or any(q.shape != im.shape or not np.allclose(q.affine,im.affine,rtol=0,atol=1e-4) for q in (pet_im,ct_im)):
        raise ValueError("Input volumes must share an original 3-D grid")
    base, pet, hu = (np.ascontiguousarray(q.get_fdata(dtype=np.float32).transpose(2,1,0)) for q in (im,pet_im,ct_im))
    spacing = np.asarray(im.header.get_zooms()[::-1], dtype=float)
    if not all(np.isfinite(a).all() for a in (base,pet,hu,spacing)) or min(spacing)<=0 or base.max()<=0 or pet.max()<=0:
        raise ValueError("Input values or voxel spacing are invalid")
    x = features(base,pet,hu,spacing)
    fields = [projected(base,x,model) for model in models]
    if mode == "standard":
        result = correct(base,fields[0],.4,False)
    elif mode == "weighted":
        result = dose_policy(base,*fields,.75,True)
    elif mode == "conditional":
        result = combine(base,*fields,CUTOFF,GAIN,.80,.32,True)
    else:
        raise ValueError(f"Unknown calibration {mode}")
    output = nib.Nifti1Image(result.transpose(2,1,0),im.affine,im.header.copy())
    output.set_data_dtype(np.float32)
    output.header.set_slope_inter(1.,0.)
    dest.parent.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile(dir=dest.parent,suffix=".nii.gz",delete=False) as f:
        tmp = Path(f.name)
    try:
        nib.save(output,tmp)
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("spatial80-gy","pet","ct","out"):
        p.add_argument("--"+arg,required=True,type=Path)
    p.add_argument("--mode",choices=["standard","weighted","conditional"],required=True)
    args=p.parse_args()
    apply_nifti(args.spatial80_gy,args.pet,args.ct,args.out,args.mode,load_models(args.mode))
