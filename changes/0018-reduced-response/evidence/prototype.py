"""Residual and error of the projected response. Run from the root; needs NumPy and SciPy only."""
import sys; sys.path.insert(0,"tools")
from vibration_prototype import *
def study(name,rho,n,nm=4):
    p=Problem(rho,(1/n,)*2,LAWS["SIMP, mass cut below 0.1"]); lam,x=p.lowest(nm+1); mu=1/lam
    x=x[:,:nm]; x=x/np.sqrt(np.einsum("ij,ij->j",x,p.k@x))
    f=np.zeros(p.free.shape); f[-1,n//2,1]=-1.; b=f.reshape(-1)[p.free.reshape(-1)]
    lu=spla.splu(p.k); u0=lu.solve(b); s=u0-x@(x.T@b); print(name,"static outside modes, energy share",(s@(p.k@s))/(u0@b)); s/=np.sqrt(s@(p.k@s)); V=np.column_stack([x,s])
    Mr=V.T@(p.m@V); th,Q=np.linalg.eigh(Mr); fr=V.T@b
    print(" lam/lam1",np.round(lam/lam[0],2)," last Ritz",np.round(1/th[::-1]/lam[0],2)[-1])
    for r in (0,.5,.9,1.1,2,3,4,5,6,8,10,15,20,30):
        w=r*lam[0]; a=Q@((Q.T@fr)/(1-w*th)); u=V@a; A=p.k-w*p.m; ex=spla.spsolve(A.tocsc(),b)
        res=A@u-b; est=np.sqrt(res@lu.solve(res))/np.sqrt(u@(p.k@u))
        e=u-ex; print(f"  r={r:<5} |r|/|f|={np.linalg.norm(res)/np.linalg.norm(b):.1e} est={est:.1e} err_K={np.sqrt(e@(p.k@e))/np.sqrt(ex@(p.k@ex)):.1e} err_L2={np.linalg.norm(e)/np.linalg.norm(ex):.1e} work={abs(b@u-b@ex)/abs(b@ex):.1e} margin={np.min(abs(1-w/lam)):.2f} next={1-w/lam[nm]:.2f}")
study("braced",frame_design(32,1.0),32); study("triangle",frame_design(32,1.0,0.,True),32)
