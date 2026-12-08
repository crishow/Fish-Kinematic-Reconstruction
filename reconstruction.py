"""Equation-based joint solver, S4.1–S4.3. SI input, no inferred calibration.
Discretization: clamped uniform cubic spline, finite-difference time and space
matrices, trapezoidal spatial integral, sum of frame objectives. These choices
must be compared with the historical implementation before claiming replication.
"""
import numpy as np
import torch
from scipy.interpolate import BSpline


def basis(s,k=15):
    s=np.asarray(s,float); L=s[-1]
    knots=np.r_[np.zeros(4),np.linspace(0,L,k-2)[1:-1],np.full(4,L)]
    spline=BSpline(knots,np.eye(k),3)
    return spline(s),spline.derivative()(s)


def diff_matrix(x):
    x=np.asarray(x,float)
    return np.gradient(np.eye(len(x)),x,axis=0,edge_order=2)


def reconstruct(raw_m,s_m,diameter_m,u_bulk_m_s,rho_kg_m3,yc_m,theta_rad,*,fs=60,k=15,lambda_geo=.48,lambda_phy=.0015,max_iter=100,grad_tol=1e-5,relative_loss_tol=1e-7,initial_controls=None):
    raw=np.asarray(raw_m,float); s=np.asarray(s_m,float); d=np.asarray(diameter_m,float); yc=np.asarray(yc_m,float); theta=np.asarray(theta_rad,float)
    if raw.ndim!=3 or raw.shape[2]!=2: raise ValueError('raw_m shape must be [frames, material positions, 2].')
    T,M,_=raw.shape
    if T<4 or M<k or s.shape!=(M,) or d.shape!=(M,) or yc.shape!=(T,) or theta.shape!=(T,): raise ValueError('Incorrect grid or metadata shapes.')
    if not all(np.isfinite(a).all() for a in (raw,s,d,yc,theta)) or abs(s[0])>1e-12 or np.any(np.diff(s)<=0) or np.any(d<0) or min(u_bulk_m_s,rho_kg_m3,fs)<=0 or not all(np.isfinite(v) for v in (u_bulk_m_s,rho_kg_m3,fs)): raise ValueError('Invalid SI coordinates or physical inputs.')
    B,Bs=basis(s,k); Dt=diff_matrix(np.arange(T)/fs); Ds=diff_matrix(s)
    quadr=np.r_[np.diff(s)[0]/2,(s[2:]-s[:-2])/2,np.diff(s)[-1]/2]
    tensor=lambda x:torch.as_tensor(x,dtype=torch.float64)
    B,Bs,Dt,Ds,quadr,obs,m,yc,theta,st=map(tensor,(B,Bs,Dt,Ds,quadr,raw,np.pi*rho_kg_m3*d*d/4,yc,theta,s-.4*s[-1]))
    if initial_controls is None:
        init=np.stack([np.linalg.lstsq(B.numpy(),r,rcond=None)[0] for r in raw])
    else: init=np.asarray(initial_controls,float)
    if init.shape!=(T,k,2) or not np.isfinite(init).all(): raise ValueError('Invalid initial controls.')
    P=torch.nn.Parameter(tensor(init).clone())
    def evaluate():
        r=torch.einsum('mk,tkc->tmc',B,P)
        tangent=torch.einsum('mk,tkc->tmc',Bs,P)
        h=r[:,:,1]-yc[:,None]-theta[:,None]*st[None,:]
        w=Dt@h+u_bulk_m_s*(h@Ds.T)
        mw=m[None,:]*w
        force=-(Dt@mw+u_bulk_m_s*(mw@Ds.T))
        data=(r-obs).square().sum()
        geo=((torch.linalg.vector_norm(tangent,dim=-1)-1).square()*quadr).sum()
        phy=((Dt@force).square()*quadr).sum()
        return r,h,force,data,geo,phy
    opt=torch.optim.LBFGS([P],lr=1.,max_iter=1,tolerance_grad=grad_tol,tolerance_change=0.,line_search_fn='strong_wolfe')
    def closure():
        opt.zero_grad(); *_,data,geo,phy=evaluate(); loss=data+lambda_geo*geo+lambda_phy*phy
        loss.backward(); return loss
    status='max_iter'; previous=None
    for i in range(max_iter):
        opt.step(closure); loss=float(closure().detach()); grad=float(P.grad.abs().max())
        if not np.isfinite(loss): raise FloatingPointError('Nonfinite objective.')
        if grad<grad_tol: status='gradient_tolerance'; break
        if previous is not None and abs(previous-loss)/max(abs(previous),1e-30)<relative_loss_tol: status='relative_loss_tolerance'; break
        previous=loss
    with torch.no_grad():
        r,h,f,ld,lg,lp=evaluate()
        return {'midline_m':r.numpy(),'h_m':h.numpy(),'force_proxy_n_per_m':f.numpy(),'controls_m':P.detach().numpy(),'loss_data':float(ld),'loss_geo':float(lg),'loss_phy':float(lp),'iterations':i+1,'status':status}
