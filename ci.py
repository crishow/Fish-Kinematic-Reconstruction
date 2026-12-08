"""Visual complexity features, supplementary S3.1–S3.2."""
import numpy as np
import cv2


def grayscale(frame):
    frame = np.asarray(frame)
    if frame.dtype != np.uint8:
        raise ValueError('Input must be uint8, without implicit rescaling.')
    if frame.ndim == 2:
        return frame
    if frame.ndim == 3 and frame.shape[-1] == 3:
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    raise ValueError('Expected grayscale or BGR image.')


def crop(frame, roi):
    g = grayscale(frame)
    x, y, w, h = map(int, roi)
    if min(x,y) < 0 or min(w,h) <= 0 or x+w > g.shape[1] or y+h > g.shape[0]:
        raise ValueError('ROI outside image.')
    return g[y:y+h,x:x+w]


def features(g, prev, threshold=33):
    g = grayscale(g)
    v = g.astype(np.float64)
    total = v.var()
    eta = 0.
    if total > 1e-6:
        level, _ = cv2.threshold(g,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
        a,b = v[v<=level],v[v>level]
        if a.size and b.size:
            eta = np.clip(a.size*b.size/v.size**2*(a.mean()-b.mean())**2/total,0,1)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3, scale=1)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3, scale=1)
    count = int(np.count_nonzero(np.hypot(gx,gy)>threshold))
    if prev is not None and prev.shape != g.shape:
        raise ValueError('Previous frame must have same ROI shape.')
    d = 0. if prev is None else np.abs(v-prev.astype(float)).mean()/255
    return float(eta),count,float(d)


def calculate(frames, roi, emax, weights=(.46,.41,.13), threshold=33, previous_frame=None):
    if not np.isfinite(emax) or emax<=0: raise ValueError('Positive calibrated Emax required.')
    weights = np.asarray(weights,float)
    if weights.shape!=(3,) or np.any(weights<0) or not np.isclose(weights.sum(),1):
        raise ValueError('Three nonnegative weights summing to one required.')
    prev = None if previous_frame is None else crop(previous_frame,roi)
    rows=[]
    for frame in frames:
        g=crop(frame,roi)
        eta,e,d=features(g,prev,threshold)
        en=min(1.,e/emax)
        raw=float(weights @ [1-eta,en,d])
        rows.append([eta,e,en,d,raw]); prev=g
    if not rows: raise ValueError('No frames.')
    return np.asarray(rows)


def calibrate_emax(frames,roi,threshold=33):
    """Maximum-count rule; use only if confirmed for the historical calibration."""
    counts=[features(crop(f,roi),None,threshold)[1] for f in frames]
    if not counts or max(counts)<=0: raise ValueError('No positive edge counts.')
    return max(counts)


def weight_grid(feature_terms, labels, candidates):
    """Between-class variance using caller-supplied grid and calibration labels."""
    X=np.asarray(feature_terms,float); y=np.asarray(labels); W=np.asarray(candidates,float)
    if X.ndim!=2 or X.shape[1]!=3 or len(y)!=len(X) or len(np.unique(y))!=2: raise ValueError('Two labelled classes and three features required.')
    if W.ndim!=2 or W.shape[1]!=3 or np.any(W<0) or not np.allclose(W.sum(1),1): raise ValueError('Invalid weight grid.')
    Z=X@W.T; mu=Z.mean(0); score=np.zeros(len(W))
    for c in np.unique(y):
        z=Z[y==c]; score+=len(z)/len(Z)*(z.mean(0)-mu)**2
    return W[np.argmax(score)],score
