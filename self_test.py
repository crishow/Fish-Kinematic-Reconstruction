"""Analytical software tests only. No experimental observations are generated or saved."""
import numpy as np
from ci import calculate
from routing import route,equivalent_beta
from calibration import fit
from metrics import kinematics,residual_metrics,acceleration,tail_comparison
from reconstruction import reconstruct

def main():
    frames=np.zeros((2,16,16),np.uint8);frames[1,:,8:]=255
    v=calculate(frames,(0,0,16,16),100)
    assert np.all((v[:,[0,2,3,4]]>=0)&(v[:,[0,2,3,4]]<=1)); assert v[0,3]==0
    sm,mode=route([.6,.61,.4,.39],beta=0,initialize_from_raw=True)
    assert mode.tolist()==['Efficient','Robust','Robust','Efficient']
    assert np.isclose(equivalent_beta(.85,60,30),.7225)
    x=np.array([.1,.3,.5,.7]); a=np.ones(4)*10; r=fit(x,a,a*(1-(10*x+2)/100)); assert np.isclose(r['slope'],10)
    t=np.arange(150)/60; y=4*np.sin(2*np.pi*2*t); A,f,st=kinematics(y,.2);assert np.isclose(f,2);assert np.isclose(A,8,atol=.05)
    assert np.allclose(acceleration(t*t),2); assert residual_metrics([1,2],[2,3])=={'residual_sd':0.,'rmse':1.}
    rates,rmse,n=tail_comparison(np.zeros((2,2)),np.zeros((2,2,2)),[[1,0],[1,1]]);assert n==1 and np.allclose(rmse,0) and rates.tolist()==[50,100]
    s=np.linspace(0,.12,21); raw=np.zeros((6,21,2));raw[:,:,0]=s
    r=reconstruct(raw,s,np.full(21,.015),.2,1000.,np.zeros(6),np.zeros(6),max_iter=3)
    assert r['midline_m'].shape==raw.shape and np.allclose(r['midline_m'],raw,atol=1e-7)
    raw[:,:,1]=.0005*np.sin(np.arange(6)[:,None]/3+s[None,:]*20)
    r=reconstruct(raw,s,np.full(21,.015),.2,1000.,np.zeros(6),np.zeros(6),max_iter=3)
    assert np.isfinite(r['loss_phy']) and r['h_m'].shape==(6,21)
    print('PASS: CI, routing, calibration, kinematics, residuals, tracking and joint reconstruction software tests.')

if __name__=='__main__': main()
