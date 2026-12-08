"""EMA and Schmitt hysteresis, main-text Eqs. (2)–(3)."""
import numpy as np


def route(raw, *, beta=.85, low=.4, high=.6, initial_mode='Efficient', initial_ci=None, initialize_from_raw=False):
    raw=np.asarray(raw,float)
    if raw.ndim!=1 or not len(raw) or not np.all(np.isfinite(raw)) or np.any((raw<0)|(raw>1)): raise ValueError('Raw CI must be a finite vector in [0,1].')
    if not 0<=beta<1 or not 0<=low<high<=1 or initial_mode not in ('Efficient','Robust'): raise ValueError('Invalid routing settings.')
    if initialize_from_raw == (initial_ci is not None): raise ValueError('Choose first-raw initialization OR supply previous smoothed CI.')
    if initial_ci is not None and not 0<=initial_ci<=1: raise ValueError('Initial CI outside [0,1].')
    last=initial_ci; mode=initial_mode; smooth=[]; modes=[]
    for r in raw:
        last=float(r if last is None else beta*last+(1-beta)*r)
        if last>high: mode='Robust'
        elif last<low: mode='Efficient'
        smooth.append(last); modes.append(mode)
    return np.asarray(smooth),np.asarray(modes)


def equivalent_beta(beta,old_hz,new_hz):
    if not 0<beta<1 or min(old_hz,new_hz)<=0: raise ValueError('Invalid time scale.')
    return beta**(old_hz/new_hz)
