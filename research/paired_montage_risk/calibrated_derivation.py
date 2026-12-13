"""Noise-calibrated, exact montage reconstruction: CPU MNE reference.
Synthetic potentials and noise, real MNE bipolar-reference operations.
"""
import json
from pathlib import Path
import numpy as np
import mne
from sklearn.covariance import LedoitWolf, OAS


def weight(A,B,cov):
    # W A = B when B lies in the row space of A; whitening avoids inverting A^T C^-1 A.
    L=np.linalg.cholesky(cov)
    whiten=np.linalg.solve(L,A)
    W=np.linalg.solve(L.T,(B@np.linalg.pinv(whiten)).T).T
    exact=np.max(np.abs(W@A-B),axis=1)<1e-9
    return W*exact[:,None],exact


def run():
    mne.set_log_level('ERROR')
    names=['Fp1','F3','C3','P3','O1','F7','T7','P7']
    edges=[(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,4),(1,5),(2,6),(3,7),(0,4)]
    A=np.eye(8)[[a for a,b in edges]]-np.eye(8)[[b for a,b in edges]]
    B=np.vstack([np.eye(8)[0]-np.eye(8)[4],np.eye(8)[2]-np.eye(8)[6],np.eye(8)[1]-np.eye(8)[7],np.eye(8)[0]])
    rng=np.random.default_rng(62000);v=rng.normal(size=(8,512))*1e-5
    raw=mne.io.RawArray(v,mne.create_info(names,128.,'eeg'),verbose=False)
    bipolar=mne.set_bipolar_reference(raw,[names[a] for a,b in edges],[names[b] for a,b in edges],ch_name=[f'{names[a]}-{names[b]}' for a,b in edges],verbose=False)
    np.testing.assert_allclose(bipolar.get_data(),A@v,atol=1e-18,rtol=1e-12)
    W0,mask=weight(A,B,np.eye(len(A)));assert mask.tolist()==[True,True,True,False]
    np.testing.assert_allclose((W0@bipolar.get_data())[:3],(B@v)[:3],atol=1e-18,rtol=1e-12)
    rows=[];m=len(A)
    for seed in range(80):
        rng=np.random.default_rng(seed+70000)
        for regime in ('iid','heteroscedastic','correlated','shift'):
            sigma=np.ones(m) if regime=='iid' else np.exp(rng.uniform(-1.2,1.2,m))
            Q=rng.normal(size=(m,3));C=np.diag(sigma**2)
            if regime in ('correlated','shift'):C=C+.4*(Q@Q.T)
            Ct=C.copy()
            if regime=='shift':
                order=rng.permutation(m);Ct=C[np.ix_(order,order)]
            for n in (16,64,256):
                cal=rng.multivariate_normal(np.zeros(m),C,size=n)
                S=np.cov(cal,rowvar=False);d=np.maximum(np.diag(S),1e-10)
                candidates={'unweighted':np.eye(m),'diagonal':np.diag(d),'sample':S+1e-8*np.eye(m),'lw':LedoitWolf().fit(cal).covariance_,'oas':OAS().fit(cal).covariance_,'oracle':Ct}
                risks={};ref=np.trace(W0@Ct@W0.T)
                for k,c in candidates.items():
                    W,ok=weight(A,B,c);assert np.array_equal(mask,ok)
                    risks[k]=float(np.trace(W@Ct@W.T)/ref)
                assert risks['oracle']<=1+1e-10
                rows.append(dict(seed=seed,regime=regime,n=n,risks=risks))
    summary={}
    for regime in ('iid','heteroscedastic','correlated','shift'):
        summary[regime]={}
        for n in (16,64,256):
            rr=[r['risks'] for r in rows if r['regime']==regime and r['n']==n]
            summary[regime][str(n)]={k:dict(median=float(np.median([r[k] for r in rr])),worst=max(r[k] for r in rr),wins=sum(r[k]<1-1e-10 for r in rr)) for k in rr[0]}
    out=dict(mne=mne.__version__,mne_bipolar_checks=2,exact_mask=mask.tolist(),rows=rows,summary=summary)
    Path(__file__).with_name('derivation_results.json').write_text(json.dumps(out,indent=2));print(json.dumps(summary,indent=2))
if __name__=='__main__':run()
