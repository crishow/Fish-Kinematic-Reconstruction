"""CI–amplitude linear calibration, S3.4; no hard-coded fitted outcome."""
import numpy as np
from metrics import amplitude_error


def fit(ci,reference,estimate,mte=5):
    x=np.asarray(ci,float); y=amplitude_error(reference,estimate)
    if x.ndim!=1 or x.shape!=y.shape or len(x)<3 or not np.all(np.isfinite(x)) or np.ptp(x)==0 or np.any((x<0)|(x>1)) or np.ptp(y)==0: raise ValueError('Need >=3 valid nonconstant observations.')
    a,b=np.linalg.lstsq(np.c_[x,np.ones(len(x))],y,rcond=None)[0]
    r2=1-np.sum((y-a*x-b)**2)/np.sum((y-y.mean())**2)
    return {'n':len(x),'slope':float(a),'intercept':float(b),'r2':float(r2),'ci_critical':float((mte-b)/a) if a>0 else None}
