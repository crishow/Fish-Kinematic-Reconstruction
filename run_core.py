"""Command line interface for independently running the documented core equations."""
import argparse,csv,json
from pathlib import Path
import numpy as np
from ci import calculate
from routing import route
from calibration import fit
from reconstruction import reconstruct
from metrics import kinematics,st_error,amplitude_error,residual_metrics,summary,acceleration


def read_csv(path):
    with open(path,encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))


def write_json(path,result):
    Path(path).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default=str(Path(__file__).with_name('config.json')))
    sp=p.add_subparsers(dest='task',required=True)
    for task in ('ci','calibrate','reconstruct','windows','ablation'):
        q=sp.add_parser(task); q.add_argument('input'); q.add_argument('output')
        if task=='ci':
            q.add_argument('--roi',type=int,nargs=4,required=True,metavar=('X','Y','W','H')); q.add_argument('--emax',type=float,required=True)
            initial=q.add_mutually_exclusive_group(required=True); initial.add_argument('--first-raw',action='store_true'); initial.add_argument('--previous-ci',type=float)
            q.add_argument('--previous-mode',choices=['Efficient','Robust'],default='Efficient')
        if task=='reconstruct': q.add_argument('--max-iter',type=int,required=True)
    a=p.parse_args(); c=json.loads(Path(a.config).read_text(encoding='utf-8'))
    if a.task=='ci':
        with np.load(a.input,allow_pickle=False) as z:
            if a.previous_ci is not None and 'previous_frame' not in z: raise ValueError('Mid-sequence replay requires previous_frame.')
            v=calculate(z['frames'],a.roi,a.emax,c['weights'],c['edge_threshold'],z['previous_frame'] if 'previous_frame' in z else None)
        sm,mode=route(v[:,-1],beta=c['beta'],low=c['low'],high=c['high'],initial_mode=a.previous_mode,initial_ci=a.previous_ci,initialize_from_raw=a.first_raw)
        with open(a.output,'w',newline='',encoding='utf-8') as f:
            w=csv.writer(f); w.writerow(['frame_index','eta','edge_count','e_norm','d_norm','ci_raw','ci_smoothed','mode'])
            for i,(row,s,m) in enumerate(zip(v,sm,mode)): w.writerow([i,*row,s,m])
    elif a.task=='calibrate':
        rows=read_csv(a.input); col=lambda key:[float(r[key]) for r in rows]
        write_json(a.output,fit(col('ci'),col('amplitude_reference_mm'),col('amplitude_estimate_mm'),c['mte_pct']))
    elif a.task=='reconstruct':
        if a.max_iter<1: raise ValueError('Positive iteration limit required.')
        with np.load(a.input,allow_pickle=False) as z:
            args=[z[x] for x in ('raw_m','s_m','diameter_m','u_bulk_m_s','rho_kg_m3','yc_m','theta_rad')]
            args[3]=float(args[3]);args[4]=float(args[4])
            res=reconstruct(*args,fs=c['sampling_hz'],k=c['control_points'],lambda_geo=c['lambda_geo'],lambda_phy=c['lambda_phy'],grad_tol=c['grad_tol'],relative_loss_tol=c['relative_loss_tol'],max_iter=a.max_iter,initial_controls=z['initial_controls'] if 'initial_controls' in z else None)
            if 'reference_h_m' in z:
                metrics=residual_metrics(acceleration(z['reference_h_m']*1000,c['sampling_hz']),acceleration(res['h_m']*1000,c['sampling_hz']))
                res.update(metrics)
        np.savez_compressed(a.output,**res)
    elif a.task=='windows':
        # Window boundaries are actual provided five-cycle intervals, not inferred.
        with np.load(a.input,allow_pickle=False) as z:
            ref=z['reference_tail_mm']; hat=z['estimated_tail_mm']; bounds=z['windows']; vel=np.broadcast_to(z['u_bulk_m_s'],(len(bounds),)); out=[]
            if ref.shape!=hat.shape or ref.ndim!=1 or not np.issubdtype(bounds.dtype,np.integer): raise ValueError('Matched trajectories and integer boundaries required.')
            for i,((start,stop),u) in enumerate(zip(bounds,vel)):
                if not 0<=start<stop<=len(ref): raise ValueError('Invalid window.')
                ar,fr,sr=kinematics(ref[start:stop],u,c['sampling_hz']); ah,fh,sh=kinematics(hat[start:stop],u,c['sampling_hz'])
                out.append(dict(window=i,start=int(start),stop=int(stop),a_ref_mm=ar,a_hat_mm=ah,f_ref_hz=fr,f_hat_hz=fh,st_ref=sr,st_hat=sh,amplitude_error_pct=float(amplitude_error(ar,ah)),st_error_pct=float(st_error(sr,sh))))
        if not out: raise ValueError('No windows.')
        write_json(a.output,{'windows':out,'sequence_mean_absolute_st_error_pct':float(np.mean([r['st_error_pct'] for r in out]))})
    else:
        rows=read_csv(a.input); result={}; keys=['miou_pct','full_system_fps','acceleration_residual_sd_mm_s2','mean_absolute_relative_st_error_pct']
        for config in ('Baseline','A1','A2','A3','A4'):
            subset=[r for r in rows if r['configuration']==config]; ids=[r['sequence_id'] for r in subset]
            if len(ids)!=len(set(ids)): raise ValueError('Duplicate sequence within configuration.')
            result[config]={key:summary([float(r[key]) for r in subset]) for key in keys}
        write_json(a.output,result)

if __name__=='__main__': main()
