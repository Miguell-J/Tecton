"""Run from the root of the repository; needs NumPy and SciPy only.

Ratio of the first frequency to that of the same density with everything below t set to zero."""
import sys; sys.path.insert(0,"tools")
from vibration_prototype import *
def w(rho,n,law): return np.sqrt(Problem(rho,(1/n,)*2,law).lowest(4)[0])
def agg(o): return (np.sum(o**-16.0))**(-1/16)
law=laws(1.0)["SIMP, mass cut below 0.1"]
print("n struct haze | true ratio (first real) | agg/agg cleared at .1 .3 .5 | agg / black-white | share<0.1")
for n in (16,32,64):
    for stiff in (False,True):
        clean=agg(w(frame_design(n,1.0,0.0,stiff),n,law))
        for hz in (0,.01,.02,.03,.05,.08,.12,.2,.3,.4):
            r=frame_design(n,1.0,hz,stiff); p=Problem(r,(1/n,)*2,law); v,x=p.lowest(4); a=agg(np.sqrt(v))
            c=[a/agg(w(np.where(r>=t,r,0.),n,law)) for t in (.1,.3,.5)]
            bw=a/agg(w((r>=.5)*1.0,n,law))
            print(n,"tri" if stiff else "brc",hz,"| %.3f |"%(a/clean)," ".join("%.3f"%q for q in c),"| %.3f |"%bw,"%.2f"%void_fraction(p,x[:,0]))
