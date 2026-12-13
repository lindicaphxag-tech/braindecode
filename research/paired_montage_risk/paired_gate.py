"""Paired Gaussian rowwise risk tests for exact channel maps; synthetic audit.
Candidates trained independently of validation. No clinical or temporal guarantee.
"""
import json
from pathlib import Path
import numpy as np
from scipy.linalg import null_space
from scipy.stats import t
from calibrated_derivation import weight
from guard import bound


def paired_p(W,W0,y):
    # (w-w0)y * (w+w0)y = output squared difference.
    # IID jointly normal centered pairs: one-sided Pearson t test.
    # Intersection-union test across target rows.
    a=y@(W-W0).T; b=y@(W+W0).T
    a-=a.mean(0); b-=b.mean(0)
    den=np.sqrt((a*a).sum(0)*(b*b).sum(0)); active=np.any(W!=W0,axis=1)
    if not active.any() or np.any(den[active]<=0): return 1.
    r=np.clip((a*b).sum(0)[active]/den[active],-1+1e-15,1-1e-15)
    return float(t.cdf(r*np.sqrt((len(y)-2)/(1-r*r)),len(y)-2).max())


def run():
    edges=[(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,4),(1,5),(2,6),(3,7),(0,4)]
    A=np.eye(8)[[a for a,b in edges]]-np.eye(8)[[b for a,b in edges]]
    B=np.vstack([np.eye(8)[0]-np.eye(8)[4],np.eye(8)[2]-np.eye(8)[6],np.eye(8)[1]-np.eye(8)[7]])
    W0,_=weight(A,B,np.eye(len(A))); N=null_space(A.T); m=len(A); rows=[]
    for seed in range(100):
        rng=np.random.default_rng(seed+412000)
        for reg in ('iid','hetero','correlated','drift','signal_correlated','block'):
            sigma=np.ones(m) if reg=='iid' else np.exp(rng.uniform(-1.2,1.2,m));Q=rng.normal(size=(m,3));C=np.diag(sigma**2)
            if reg in ('correlated','drift','signal_correlated','block'):C+=.4*Q@Q.T
            Ct=C.copy()
            if reg=='drift':
                order=rng.permutation(m);Ct=C[np.ix_(order,order)]
            for n in (64,256,1024):
                for amp in (1.,10.):
                    M=.4*rng.normal(size=(8,m));L=np.linalg.cholesky(C);Lt=np.linalg.cholesky(Ct)
                    def draw(L,block=False):
                        size=n//8 if block else n
                        v=rng.normal(size=(size,8))*amp;e=rng.normal(size=(size,m))@L.T
                        if reg=='signal_correlated':e+=v@M
                        y=v@A.T+e
                        return np.repeat(y,8,axis=0) if block else y
                    y=draw(L);z=y@N;u=y@W0.T;z-=z.mean(0);u-=u.mean(0);R=z.T@z/n;K=u.T@z/n;scale=np.trace(R)/len(R)
                    Ws=[W0]+[W0-np.linalg.solve(R+ridge*scale*np.eye(len(R)),K.T).T@N.T for ridge in (0.,.1,1.,10.)]
                    val=draw(Lt,reg=='block'); scores=np.array([np.mean(np.sum((val@W.T)**2,axis=1)) for W in Ws])
                    # Compare individual 5% procedures, not their union.
                    p=[1.]+[paired_p(W,W0,val) for W in Ws[1:]]
                    good=[0]+[j for j in range(1,5) if p[j]<.05/4]
                    j=min(good,key=lambda j:scores[j]); empirical=int(scores.argmin()); old=int(np.argmin([0.]+[bound(W,W0,val,.05/4) for W in Ws[1:]]))
                    vb=val[::8] if reg=='block' else val
                    pb=[1.]+[paired_p(W,W0,vb) for W in Ws[1:]];goodb=[0]+[k for k in range(1,5) if pb[k]<.05/4];jb=min(goodb,key=lambda k:scores[k])
                    cov=Ct+amp**2*M.T@M if reg=='signal_correlated' else Ct; base=np.diag(W0@cov@W0.T);risk=np.array([np.diag(W@cov@W.T) for W in Ws])
                    for W in Ws:np.testing.assert_allclose(W@A,B,atol=1e-10,rtol=1e-10)
                    row=dict(seed=seed,reg=reg,n=n,amp=amp)
                    for name,k in [('empirical',empirical),('loewner',old),('paired',j),('blockaware',jb)]:
                        row[name]=dict(choice=int(k),ratio=float(risk[k].sum()/base.sum()),row_harm=bool(np.any(risk[k]>base+1e-10)))
                    rows.append(row)
    summary={}
    for reg in ('iid','hetero','correlated','drift','signal_correlated','block','iid_valid'):
        rr=[r for r in rows if r['reg']==reg or reg=='iid_valid' and r['reg'] in ('iid','hetero','correlated','drift')];summary[reg]={}
        for name in ('empirical','loewner','paired','blockaware'):
            vals=[r[name] for r in rr];a=[v['ratio'] for v in vals if v['choice']];summary[reg][name]=dict(n=len(vals),admitted=len(a),total_harm=sum(v['ratio']>1+1e-10 for v in vals),row_harm=sum(v['row_harm'] for v in vals),admitted_median=float(np.median(a)) if a else None,worst=max(v['ratio'] for v in vals))
    out=dict(rows=rows,summary=summary);Path(__file__).with_name('results.json').write_text(json.dumps(out,indent=2));print(json.dumps(summary,indent=2))
if __name__=='__main__':run()
