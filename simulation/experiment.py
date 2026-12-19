"""Offline, controlled study on abstract feature arrays. No packet generation or capture."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import sys, json, time, argparse, platform
from pathlib import Path
import numpy as np
import pandas as pd
import scipy, sklearn
from scipy.spatial.distance import cdist
from scipy.special import softmax
from sklearn.cluster import KMeans
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score
from sklearn.ensemble import IsolationForest
from threadpoolctl import threadpool_limits

D,N,T,W=8,24,128,32
SCALES=(2,8,32)
SEED=102031
OUT=Path(__file__).resolve().parent/'results'
KEY='CrossPeer'
METHODS=['Raw','Snapshot','Service','Energy','Isolation','Late','Inclusive','Cosine','Short','Linear','Peer','Second','Short2','Linear2','Static2','Inclusive2','Uncentered','Covariance',KEY]
SCENARIOS=['aligned','sparse','opposed','weak','drift','tails','independent','common']
def unit(rng,shape):
    v=rng.normal(size=(*shape,D))
    return v/np.linalg.norm(v,axis=-1,keepdims=True)

def generate(seed,m,kind='clean'):
    """Unobserved normal service trajectory plus abstract two-fragment sources.
    Test scenarios share the base Gaussian draws, directions and source permutations.
    A common benign shift is observationally identical to the aligned case.
    """
    rng=np.random.default_rng(seed)
    period=rng.uniform(38.,54.,size=(m,1,1))
    phase=rng.uniform(0,2*np.pi,(m,1,1))
    j=np.arange(D)[None,None,:]; t=np.arange(T)[None,:,None]
    phi=2*np.pi*t/period+phase
    if kind=='drift':
        phi=phi+2*np.pi*np.maximum(t-64,0)/48
    b=np.sin(phi+2*np.pi*j/D)+0.45*np.cos(2*phi+6*np.pi*j/D)
    v=rng.standard_normal((m,T,D))*0.08
    v[:,0]/=np.sqrt(1-.85**2)
    for i in range(1,T):
        v[:,i]+=.85*v[:,i-1]
    b+=v
    # Two abstract flow fragments per source. Mean noise covariance is I.
    x=b[:,:,None,:]+np.sqrt(2.)*rng.normal(size=(m,T,N,2,D)).mean(axis=3)
    if kind=='tails':
        # Independent radial shocks preserve unit covariance but increase kurtosis.
        scale=np.sqrt(3./np.random.default_rng(seed+5).chisquare(5,(m,T,N,1)))
        x=b[:,:,None,:]+scale*(x-b[:,:,None,:])
    y=np.zeros((m,T,N),bool)
    foc=np.zeros_like(y); age=np.full((m,T),-1,int)
    decoy=np.zeros_like(y)
    if kind=='clean':
        return x,y,foc,age,decoy
    for g in range(m):
        # Within each block, randomize whether the independent event comes first.
        for r in range(4):
            starts=W+24*r+np.array([3,15])+rng.integers(-2,3,2)
            if rng.integers(2): starts=starts[::-1]
            for e,s in enumerate(starts):
                ids=rng.permutation(N)[:8]
                shared=unit(rng,())
                unshared=unit(rng,(8,))
                shift=np.broadcast_to(shared,(8,D)).copy()
                amp=3.5
                if e==1 or kind in ('independent','cal'):
                    shift=unshared
                elif kind=='sparse':
                    ids=ids[:2]; shift=shift[:2]
                elif kind=='opposed':
                    shift[4:]*=-1
                elif kind=='weak':
                    amp=1.75
                x[g,s:s+4][:,ids,:]+=amp*shift[None,:,:]
                if e==0:
                    age[g,s:s+4]=np.arange(4)
                    foc[g,s:s+4][:,ids]=True
                    if kind not in ('cal','independent','common'):
                        y[g,s:s+4][:,ids]=True
                else:
                    decoy[g,s:s+4][:,ids]=True
    return x,y,foc,age,decoy

def query(z,scales=SCALES):
    """All q_t coordinates depend only on data prior to t."""
    prefix=np.concatenate([np.zeros_like(z[:,:1]),np.cumsum(z,axis=1)],axis=1)
    rows=np.arange(W,T)
    return np.concatenate([(prefix[:,rows]-prefix[:,rows-s])/s for s in scales],axis=-1).reshape(-1,D*len(scales))

class Predictor:
    def __init__(self,k=0,scales=SCALES):
        self.k=k; self.scales=scales
    def expand(self,q):
        if not self.k: return q
        weights=softmax(-cdist(q,self.centres,'sqeuclidean')/self.band,axis=1)
        return np.column_stack([q,weights])
    def fit(self,z,seed):
        q=query(z,self.scales)
        if self.k:
            self.centres=KMeans(n_clusters=self.k,n_init=5,random_state=seed).fit(q).cluster_centers_
            pair=cdist(self.centres,self.centres,'sqeuclidean')
            np.fill_diagonal(pair,np.inf)
            self.band=max(float(np.median(pair.min(axis=1))),1e-9)
        self.model=Ridge(alpha=1.,solver='cholesky').fit(self.expand(q),z[:,W:].reshape(-1,D))
        return self
    def predict(self,z):
        return self.model.predict(self.expand(query(z,self.scales))).reshape(z.shape[0],T-W,D)

def mag(r):
    return (r*r).sum(axis=-1)
def agreement(r):
    """One vote per distinct source. Return zero for no available peer."""
    n=r.shape[-2]
    if n==1: return np.zeros(r.shape[:-1])
    return (r*(r.sum(axis=-2,keepdims=True)-r)).sum(axis=-1)/(n-1)

def quadratic(r):
    # Shared second moment minus the focal outer product. No dense source graph.
    n=r.shape[-2]
    if n==1: return np.zeros(r.shape[:-1])
    scat=np.swapaxes(r,-1,-2)@r
    return (((r@scat)*r).sum(-1)-mag(r)**2)/((n-1)*D)

def uncentered(r):
    return quadratic(r)+2*agreement(r)/np.sqrt(D)
def kernel(r):
    n=r.shape[-2]
    if n==1: return np.zeros(r.shape[:-1])
    e=mag(r)
    peers=(e.sum(-1,keepdims=True)-e)/(n-1)
    return uncentered(r)-(e+peers)/D+1.

def estimators(xs,xv,seed):
    z=xs.mean(2); val=xv.mean(2)
    candidates=[Predictor(k).fit(z,seed) for k in (8,32,64)]
    losses=np.array([((p.predict(val)-val[:,W:])**2).mean() for p in candidates])
    best=candidates[losses.argmin()]
    models={KEY:best,'Short':Predictor(0,(2,)).fit(z,seed),'Linear':Predictor().fit(z,seed)}
    r=xs[:,W:]-best.predict(z)[:,:,None,:]
    forests=IsolationForest(n_estimators=64,max_samples=256,random_state=seed,n_jobs=1).fit(r.reshape(-1,D))
    scales=(mag(r).std(),mag(r.mean(axis=2)).std())
    return models,forests,scales,dict(K=best.k,MSE=losses.min(),linear_mse=((models['Linear'].predict(val)-val[:,W:])**2).mean(),short_mse=((models['Short'].predict(val)-val[:,W:])**2).mean(),**{f'mse_{p.k}':a for p,a in zip(candidates,losses)})

def scores(x,est,full):
    models,forest,scales,_=est
    z=x.mean(axis=2); raw=x[:,W:]
    r=raw-models[KEY].predict(z)[:,:,None,:]
    energy=mag(r); bar=r.mean(2,keepdims=True)
    mean_energy=np.broadcast_to(mag(bar),energy.shape)
    out={KEY:kernel(r),'Second':quadratic(r),'Peer':agreement(r),'Energy':energy,'Inclusive':(r*bar).sum(-1),
         'Late':energy/scales[0]+mean_energy/scales[1]}
    # Matched contrasts. The score specification is fixed for every scenario.
    n=r.shape[-2]
    diag=2*energy/np.sqrt(D)+energy**2/D-2*energy/D+1.
    out['Inclusive2']=((n-1)*out[KEY]+diag)/n
    out['Uncentered']=uncentered(r)
    out['Covariance']=out[KEY]-2*out['Peer']/np.sqrt(D)
    if full:
        out['Static2']=kernel(raw)
        out['Raw']=mag(raw); out['Snapshot']=agreement(raw)
        out['Service']=mean_energy
        out['Isolation']=-forest.score_samples(r.reshape(-1,D)).reshape(energy.shape)
        out['Cosine']=agreement(r/np.maximum(np.linalg.norm(r,axis=-1,keepdims=True),1e-12))
        for name in ['Short','Linear']:
            out[name]=agreement(raw-models[name].predict(z)[:,:,None,:])
            out[name+"2"]=kernel(raw-models[name].predict(z)[:,:,None,:])
    return out

def performance(s,y,foc,age,dec,thr):
    a=s>thr
    row={'threshold':thr,'fpr':a[~y].mean(),'focal_rate':a[foc].mean(),'decoy_rate':a[dec].mean(),
         'prevalence':y.mean(),'alerts':int(a.sum()),'positive':int(y.sum()),'count':y.size}
    if y.any():
        mask=y.any(2)
        assert (y.sum(2)[mask]==y.sum(2)[mask][0]).all()
        pos=s[y].reshape(mask.sum(),-1)
        neg=s[mask][~y[mask]].reshape(mask.sum(),-1)
        diff=pos[:,:,None]-neg[:,None,:]
        w=((diff>0)+.5*(diff==0)).mean(axis=(1,2))
        TP=(y&a).sum()
        row.update(W=w.mean(),AP=average_precision_score(y.ravel(),s.ravel()),recall=TP/y.sum(),
                   precision=TP/max(1,a.sum()),F1=2*TP/(y.sum()+a.sum()),tp=int(TP),fp=int((a&~y).sum()))
        for l in range(4):
            row['W'+str(l)]=w[age[mask]==l].mean()
            row['R'+str(l)]=a[y & (age[:,:,None]==l)].mean()
    return row

def replicate(rep):
    base=SEED+10*rep
    xt=generate(base,16)[0]; xv=generate(base+1,6)[0]
    est=estimators(xt,xv,base+4)
    xc=generate(base+2,10,'cal')[0]
    sc=scores(xc,est,True)
    thresholds={key:np.quantile(score,.99,method='higher') for key,score in sc.items()}
    rows=[]
    for kind in SCENARIOS:
        x,y,f,a,d=generate(base+3,12,kind)
        y,f,a,d=(v[:,W:] for v in (y,f,a,d))
        ss=scores(x,est,kind=='aligned')
        for key,score in ss.items():
            rows.append(dict(rep=rep,scenario=kind,method=key,**performance(score,y,f,a,d,thresholds[key])))
    return rows,dict(rep=rep,**est[3])

def summarise(df):
    rng=np.random.default_rng(3107)
    nr=df.rep.nunique()
    ix=rng.integers(0,nr,(10000,nr))
    def ci(x):
        lo,hi=np.quantile(x[ix].mean(1),[.025,.975])
        return x.mean(),x.std(ddof=1),lo,hi
    rows=[]
    for (kind,key),g in df.groupby(['scenario','method']):
        g=g.sort_values('rep')
        peer=df[(df.scenario==kind)&(df.method==KEY)].sort_values('rep')
        for m in ['W','AP','precision','recall','F1','fpr','decoy_rate','focal_rate','W0','W1','W2','W3','R0','R1','R2','R3']:
            x=g[m].to_numpy()
            if np.isnan(x).all(): continue
            p=peer[m].to_numpy()
            assert np.isfinite(x).all() and len(x)==nr
            mu,sd,lo,hi=ci(x); diff,_,dlo,dhi=ci(p-x)
            rows.append(dict(scenario=kind,method=key,metric=m,mean=mu,sd=sd,low=lo,high=hi,
                         crosspeer_minus_method=diff,delta_low=dlo,delta_high=dhi))
    return pd.DataFrame(rows)
def validate():
    rng=np.random.default_rng(334)
    r=rng.normal(size=(2,5,7,D)); z=r.mean(2)
    p=agreement(r)
    gram=r@np.swapaxes(r,-1,-2)/np.sqrt(D)
    k=(gram+1)**2-(mag(r)[...,None]+mag(r)[:,:,None,:])/D
    e=mag(r)
    diag=2*e/np.sqrt(D)+e**2/D-2*e/D+1.
    np.testing.assert_allclose(k.mean(-1),((r.shape[2]-1)*kernel(r)+diag)/r.shape[2],atol=1e-12)
    for i in range(r.shape[2]):
        k[:,:,i,i]=0.
    np.testing.assert_allclose(kernel(r),k.sum(-1)/(r.shape[2]-1),atol=1e-12)
    np.testing.assert_allclose(kernel(r[:,:,::-1]),kernel(r)[:,:,::-1],atol=1e-12)
    assert (kernel(r[:,:,:1])==0).all()
    np.testing.assert_allclose(p.mean(-1),mag(z)-mag(r-z[:,:,None,:]).sum(2)/(7*6),atol=1e-12)
    np.testing.assert_allclose(p,(7*(r*z[:,:,None,:]).sum(-1)-mag(r))/6,atol=1e-12)
    for i in range(7):
        np.testing.assert_allclose(p[:,:,i],(r[:,:,i]*np.delete(r,i,axis=2).mean(2)).sum(-1),atol=1e-12)
    assert (agreement(r[:,:,:1])==0).all()
    q=generate(31,2,'aligned')[0]
    np.testing.assert_array_equal(q,generate(31,2,'common')[0])
    zz=q.mean(2); modified=zz.copy(); modified[:,66:]+=42.
    for s in [(2,),SCALES]:
        pre=lambda v:query(v,s).reshape(2,T-W,-1)[:,:67-W]
        np.testing.assert_allclose(pre(zz),pre(modified))
    print('Passed quadratic identity, permutation, peer exclusion, identity, singleton, paired-data and temporal-mask checks.')
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--repeats',type=int,default=40)
    parser.add_argument('--out',type=Path,default=OUT)
    args=parser.parse_args(); assert args.repeats>=2
    target=args.out;target.mkdir(parents=True,exist_ok=True)
    validate()
    runs=[]; fits=[]; start=time.time()
    with threadpool_limits(limits=1):
        for rep in range(args.repeats):
            r,f=replicate(rep);runs.extend(r);fits.append(f)
            print('Replication',rep+1,'K',f['K'],'seconds',round(time.time()-start,1),flush=True)
    df=pd.DataFrame(runs)
    df.to_csv(target/'runs.csv',index=False)
    pd.DataFrame(fits).to_csv(target/'validation.csv',index=False)
    sm=summarise(df)
    sm.to_csv(target/'summary.csv',index=False)
    main=sm[sm.scenario=='aligned'].pivot(index='method',columns='metric',values='mean').reindex(METHODS)
    print(main[['W','AP','precision','recall','F1','fpr','decoy_rate']].round(4).to_string())
    print(sm[sm.method==KEY].pivot(index='scenario',columns='metric',values='mean')[['W','AP','recall','fpr','focal_rate']].round(4))
    meta={'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__,'sklearn':sklearn.__version__,'replications':args.repeats,'seed':SEED}
    (target/'versions.json').write_text(json.dumps(meta,indent=2)+'\n')
if __name__=='__main__': main()
