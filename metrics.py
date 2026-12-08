"""Reference-based evaluation, supplementary S2.3 and S4.5."""
import numpy as np
from scipy.signal import welch


def amplitude_error(ref,hat):
    ref=np.asarray(ref,float); hat=np.asarray(hat,float)
    if np.any(~np.isfinite(ref)) or np.any(~np.isfinite(hat)) or np.any(ref<=0) or np.any(hat<0): raise ValueError('Invalid amplitudes.')
    return 100*(ref-hat)/ref


def kinematics(tail_mm,u_bulk_m_s,fs=60):
    x=np.asarray(tail_mm,float)
    if x.ndim!=1 or len(x)<3 or not np.all(np.isfinite(x)) or not np.isfinite(u_bulk_m_s) or u_bulk_m_s<=0 or fs<=0: raise ValueError('Invalid window or velocity.')
    A=float(np.ptp(x)); spectrum=np.abs(np.fft.rfft(x-x.mean())); freq=np.fft.rfftfreq(len(x),1/fs)
    if A<=0: raise ValueError('No oscillation in window.')
    f=float(freq[1+np.argmax(spectrum[1:])]); return A,f,f*A/1000/u_bulk_m_s


def st_error(ref,hat):
    ref=np.asarray(ref,float); hat=np.asarray(hat,float)
    if not np.all(np.isfinite(ref)) or not np.all(np.isfinite(hat)) or np.any(ref<=0): raise ValueError('Invalid St values.')
    return 100*np.abs(hat-ref)/ref


def acceleration(h_mm,fs=60):
    """Second central difference at interior samples; boundary samples omitted."""
    x=np.asarray(h_mm,float)
    if x.shape[0]<3 or not np.all(np.isfinite(x)) or fs<=0: raise ValueError('Invalid trajectory.')
    return np.diff(x,n=2,axis=0)*fs**2


def residual_metrics(reference,estimate):
    a=np.asarray(reference,float); b=np.asarray(estimate,float)
    if a.shape!=b.shape or not a.size or not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)): raise ValueError('Matched finite acceleration arrays required.')
    e=b-a
    return {'residual_sd':float(e.std(ddof=0)), 'rmse':float(np.sqrt(np.mean(e**2)))}


def psd(x,fs=60):
    if len(x)<256: raise ValueError('Welch requires at least 256 samples for the reported setting.')
    return welch(x,fs=fs,window='hann',nperseg=256,noverlap=128,detrend='constant',return_onesided=True)


def mask_iou(ref,hat):
    a=np.asarray(ref,bool); b=np.asarray(hat,bool)
    if a.shape!=b.shape: raise ValueError('Mask shapes differ.')
    u=np.count_nonzero(a|b)
    return np.count_nonzero(a&b)/u if u else np.nan


def tail_comparison(ref, predictions, valid):
    ref=np.asarray(ref,float); p=np.asarray(predictions,float); v=np.asarray(valid,bool)
    if p.ndim!=3 or p.shape[1:]!=ref.shape or v.shape!=p.shape[:2] or ref.ndim!=2 or ref.shape[1]!=2 or not len(ref): raise ValueError('Expected [method, frame, xy] and validity [method, frame].')
    v=v & np.isfinite(p).all(2); common=v.all(0)&np.isfinite(ref).all(1)
    rates=100*v.mean(1)
    rmse=np.sqrt(np.mean(np.sum((p[:,common]-ref[common])**2,axis=2),axis=1)) if common.any() else np.full(len(p),np.nan)
    return rates,rmse,int(common.sum())


def summary(x):
    x=np.asarray(x,float)
    if x.ndim!=1 or len(x)<2 or not np.all(np.isfinite(x)): raise ValueError('At least two finite observations required.')
    return {'n':len(x),'mean':float(x.mean()),'sample_sd':float(x.std(ddof=1))}
