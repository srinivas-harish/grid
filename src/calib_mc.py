"""Calibrated-instrument check: set delta = z_sum*sqrt(true DeLong var_diff) (estimated
from a null pilot). Power should hit 0.80 -> the instrument is calibrated; HM is the
conservative screen approximation (validate.py showed HM over-powers)."""
import numpy as np, warnings; warnings.filterwarnings('ignore')
from law import fast_delong, ZSUM
from validate import simulate_pair, delong_z
rng=np.random.default_rng(7)
cells=[(72,80,0.85),(152,52,0.72),(110,674,0.79),(144,3969,0.79),(36,108,0.72)]
print(f"{'cell':22s}{'rho':>5s}{'r_real':>8s}{'delong_MDE':>11s}{'power':>7s}")
for npos,nneg,a0 in cells:
    for rho in [0.5,0.7,0.9]:
        # pilot: measure DeLong var_diff + r under null
        vds=[]; rs=[]
        for _ in range(300):
            s1,s2,y=simulate_pair(a0,a0,npos,nneg,rho)
            au,C=fast_delong(np.vstack([s1,s2]),y)
            vd=C[0,0]+C[1,1]-2*C[0,1]; vds.append(vd)
            rs.append(C[0,1]/np.sqrt(C[0,0]*C[1,1]))
        vdbar=np.mean(vds); r_real=np.nanmean(rs)
        delta=ZSUM*np.sqrt(max(vdbar,0))
        a1=min(a0+delta,0.9999); rej=0; N=1500
        for _ in range(N):
            s1,s2,y=simulate_pair(a1,a0,npos,nneg,rho)
            z,_,_=delong_z(s1,s2,y); rej+= abs(z)>1.95996
        print(f"({npos},{nneg}) a={a0}    {rho:>5.2f}{r_real:>8.3f}{delta:>11.4f}{rej/N:>7.3f}")
