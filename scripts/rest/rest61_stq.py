"""Exact transition counts for nonembedded 1-D components. No approximate thresholds."""
import numpy as np
from numba import njit
import math

@njit(cache=True)
def nst(x, thresholds):
    # For a fixed column j, rows where |xi - xj| <= t form an interval
    # after sorting xi. Changes between columns equal the size of the
    # symmetric difference of their intervals. The rows can be permuted
    # for counting, but the columns are ALWAYS compared in original order.
    order=np.argsort(x)
    n=len(x); xs=x[order]
    lo=np.empty(n,np.int64); hi=np.empty(n,np.int64)
    totals=np.empty(len(thresholds),np.float64)
    for k in range(len(thresholds)):
        t=thresholds[k]
        left=0;right=0
        for i in range(n):
            while left<i:
                d=xs[i]-xs[left]
                if math.sqrt(d*d)<=t: break
                left+=1
            right=max(right,i+1)
            while right<n:
                d=xs[right]-xs[i]
                if math.sqrt(d*d)>t: break
                right+=1
            lo[order[i]]=left;hi[order[i]]=right
        count=0
        for j in range(1,n):
            intersect=max(0,min(hi[j],hi[j-1])-max(lo[j],lo[j-1]))
            count+=hi[j]-lo[j]+hi[j-1]-lo[j-1]-2*intersect
        totals[k]=count/(n*n)
    return totals

def stq(signal,times,k,baseline_window,response_window,embed=False,n_steps=100,max_thr_p=1.0,**params):
    from PCIst import pci_st
    assert not embed and np.isfinite(signal).all() and signal.dtype==np.float64
    dim=len(signal)
    if dim==0:return dict(dNST=np.array([]),n_dims=0)
    def ix(w):return slice(*(pci_st.get_time_index(times,t) for t in w))
    bs,rs=ix(baseline_window),ix(response_window)
    b,r=signal[:,bs],signal[:,rs]
    nr=r.shape[1];assert b.shape[1]>1 and nr>1
    grid=np.empty((n_steps,dim));base=np.empty_like(grid);response=np.empty_like(grid)
    for i in range(dim):
        x=np.ascontiguousarray(b[i]);y=np.ascontiguousarray(r[i])
        distances=np.subtract.outer(x,x)
        np.square(distances,out=distances);np.sqrt(distances,out=distances)
        low=np.median(distances,overwrite_input=True)
        span=y.max()-y.min()
        high=np.sqrt(span*span)*max_thr_p
        thr=np.linspace(low,high,n_steps)
        grid[:,i]=thr
        base[:,i]=nst(x,thr)
        response[:,i]=nst(y,thr)
    diff=response-k*base
    ll=np.argmax(diff,axis=0);jj=np.arange(dim)
    dnst=np.maximum(diff[ll,jj]*nr,0)
    return dict(n_dims=dim,dNST=dnst,thresholds=grid,NST_base=base,NST_resp=response,NST_diff=diff,max_thresholds=grid[ll,jj])
