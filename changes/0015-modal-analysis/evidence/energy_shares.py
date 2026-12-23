"""Run from the root of the repository; needs NumPy and SciPy only.

Which threshold tells a real mode from a false one? Truth: the same structure with the void removed."""
import sys; sys.path.insert(0,"tools")
import numpy as np
from vibration_prototype import *
T=(0.1,0.2,0.3,0.5)
rows=[]
for n in (16,24,32):
    for stiff in (False,True):
        base=frame_design(n,1.0,0.0,stiff)
        for pr in (0.0,0.5,1.0):
            law=laws(pr)["SIMP, mass cut below 0.1"]
            # clean structure: cells whose design (without leftover) is below 0.1 removed with their loose nodes
            keep=base>=0.1
            nodes=np.zeros((base.shape[0]+1,base.shape[1]+1),bool)
            for o in ((0,0),(0,1),(1,0),(1,1)):
                nodes[o[0]:o[0]+base.shape[0],o[1]:o[1]+base.shape[1]]|=keep
            free=np.repeat(nodes[...,None],2,-1); free[0]=False
            gate=lambda f: (lambda r: np.where(keep,f(r),0.0))
            for haze in (0.0,0.01,0.02,0.05,0.08,0.1,0.12,0.15,0.2,0.3):
                rho=frame_design(n,1.0,haze,stiff)
                p=Problem(rho,(1/n,)*2,law); w2,x=p.lowest(6)
                c=Problem(rho,(1/n,)*2,(gate(law[0]),gate(law[1])),free=free); c2,y=c.lowest(12)
                yf=np.stack([c.full(y[:,j]) for j in range(12)]).reshape(12,-1)
                sel=c.free.reshape(-1)
                for i in range(6):
                    xf=p.full(x[:,i]).reshape(-1)[sel]
                    my=(c.m@yf[:,sel].T); mac=(xf@my)**2/((xf@(c.m@xf))*np.einsum("ij,ji->i",yf[:,sel],my))
                    r=np.sqrt(w2[i]/c2)
                    real=bool(np.any((mac>0.5)&(abs(r-1)<0.15)))
                    en=p.energies(x[:,i]); e=en[0]*p.k_cells; e/=e.sum(); k=en[1]*p.m_cells; k/=k.sum()
                    rows.append((n,stiff,1+2*pr,haze,i,np.sqrt(w2[i]),real,*[e[rho<t].sum() for t in T],*[k[rho<t].sum() for t in T],np.abs(r-1)[np.argmax(mac)],mac.max()))
a=np.array([[float(v) for v in r] for r in rows]); 
for pen in (3,2,1):
    q=a[:,2]==pen; b=a[q]; real=b[:,6]>0; print("p",pen,"real",real.sum(),"false",(~real).sum())
    for name,off in (("strain",7),("kinetic",11)):
        for k,t in enumerate(T):
            s_=b[:,off+k]; print(f"   {name} below {t}: missed {int(((s_<=.5)&~real).sum())}, wrongly called false {int(((s_>.5)&real).sum())}; real: 95% {np.quantile(s_[real],.95):.2f} max {s_[real].max():.2f}; false: min {s_[~real].min():.2f} 5% {np.quantile(s_[~real],.05):.2f}")
    m=np.minimum(b[:,10],b[:,14]); print(f"   both below 0.5: missed {int(((m<=.5)&~real).sum())}, wrongly {int(((m>.5)&real).sum())}")
