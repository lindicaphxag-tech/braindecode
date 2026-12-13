"""Conservative Gaussian validation gate for exact linear maps.
Conditional on independent training, zero-mean IID Gaussian validation and
signal/noise independence, the gate has familywise error <= delta per case.
Not a guarantee for temporally correlated EEG, distribution drift after validation,
or signal-correlated artifacts (negative control).
"""
import json
from pathlib import Path
import numpy as np
from scipy.linalg import null_space
from calibrated_derivation import weight


def bound(W,W0,y,delta):
    # H has support in the row space of the two maps. Use its orthonormal basis.
    _,s,V=np.linalg.svd(np.vstack((W,W0)),full_matrices=False)
    P=V[s>1e-10].T;r=P.shape[1];n=len(y)
    a=(np.sqrt(r)+np.sqrt(2*np.log(2/delta)))/np.sqrt(n)
    if a>=1:return float('inf')
    Y=y@P;S=Y.T@Y/n
    # S^(1/2) H S^(1/2) positive and negative parts bound tr(H C).
    e,U=np.linalg.eigh(S);root=(U*np.sqrt(np.maximum(e,0)))@U.T
    H=(W@P).T@(W@P)-(W0@P).T@(W0@P)
    lam=np.linalg.eigvalsh(root@H@root)
    return np.maximum(lam,0).sum()/(1-a)**2 + np.minimum(lam,0).sum()/(1+a)**2


def run():
    edges=[(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,4),(1,5),(2,6),(3,7),(0,4)]
    A=np.eye(8)[[a for a,b in edges]]-np.eye(8)[[b for a,b in edges]]
    B=np.vstack([np.eye(8)[0]-np.eye(8)[4],np.eye(8)[2]-np.eye(8)[6],np.eye(8)[1]-np.eye(8)[7]])
    W0,_=weight(A,B,np.eye(len(A)));N=null_space(A.T);m=len(A);rows=[]
    for seed in range(100):
        rng=np.random.default_rng(seed+293000)
        for regime in ('iid','hetero','correlated','drift','signal_correlated'):
            sigma=np.ones(m) if regime=='iid' else np.exp(rng.uniform(-1.2,1.2,m));Q=rng.normal(size=(m,3));C=np.diag(sigma**2)
            if regime in ('correlated','drift','signal_correlated'):C+=.4*Q@Q.T
            Ct=C.copy()
            if regime=='drift':
                order=rng.permutation(m);Ct=C[np.ix_(order,order)]
            for n in (64,256,1024):
                for amp in (1.,10.):
                    rng_map=.4*rng.normal(size=(8,m))
                    def draw(c):
                        v=rng.normal(size=(n,8))*amp;noise=rng.multivariate_normal(np.zeros(m),c,size=n)
                        if regime=='signal_correlated':noise+=v@rng_map
                        return v@A.T+noise
                    y=draw(C);z=y@N;u=y@W0.T;z-=z.mean(0);u-=u.mean(0);R=z.T@z/n;K=u.T@z/n;scale=np.trace(R)/len(R)
                    Ws=[W0]+[W0-np.linalg.solve(R+ridge*scale*np.eye(len(R)),K.T).T@N.T for ridge in (0.,.1,1.,10.)]
                    val=draw(Ct);scores=[np.mean(np.sum((val@W.T)**2,axis=1)) for W in Ws];j=int(np.argmin(scores));bounds=[0.]+[bound(W,W0,val,.05/4) for W in Ws[1:]];k=int(np.argmin(bounds))
                    true=Ct+amp**2*(rng_map.T@rng_map) if regime=='signal_correlated' else Ct;ref=np.trace(W0@true@W0.T)
                    risks=[float(np.trace(W@true@W.T)/ref) for W in Ws]
                    for W in Ws:np.testing.assert_allclose(W@A,B,atol=1e-10,rtol=1e-10)
                    rows.append(dict(seed=seed,regime=regime,n=n,amp=amp,selected=risks[j],guard=risks[k],chosen=k,empirical_choice=j,bound_violation=any((risks[i]-1)*ref>bounds[i]+1e-9 for i in range(1,len(Ws)))))
    summary={}
    for regime in ('iid','hetero','correlated','drift','signal_correlated'):
        summary[regime]={}
        for n in (64,256,1024):
            rr=[r for r in rows if r['regime']==regime and r['n']==n];summary[regime][str(n)]={k:dict(median=float(np.median([r[k] for r in rr])),worst=max(r[k] for r in rr),wins=sum(r[k]<1-1e-10 for r in rr),losses=sum(r[k]>1+1e-10 for r in rr)) for k in ('selected','guard')};summary[regime][str(n)].update(admitted=sum(r['chosen']!=0 for r in rr),bound_violations=sum(r['bound_violation'] for r in rr))
    out=dict(rows=rows,summary=summary);Path(__file__).with_name('guard_results.json').write_text(json.dumps(out,indent=2));print('cases',len(rows));print(json.dumps(summary,indent=2))
if __name__=='__main__':run()
