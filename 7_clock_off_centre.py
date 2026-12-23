"""A clock that falls freely along a radius of a star, inside or outside but not at the centre: no symmetry about the clock, no theorem (Sec. IX).

Static star of constant density, radius 1, mass M, G = 1. V = int N h d^3x [T - d_p - d_q]_+ with d_p, d_q the optical distances from the two events, from the exact light rays.
Two resolutions, extrapolated; the printed correction shows the accuracy (mostly 1e-4, at worst 2e-3). Run time about 40 s with four processes.
"""
import math
import warnings
from multiprocessing import Pool

import numpy as np
from scipy.integrate import quad
from scipy.interpolate import LinearNDInterpolator as LI

warnings.filterwarnings("ignore")


def metric(M):
    s=math.sqrt(1-2*M)
    N=lambda r:np.where(r<1,(3*s-np.sqrt(np.maximum(1-2*M*np.minimum(r,1)**2,1e-9)))/2,np.sqrt(np.maximum(1-2*M/np.maximum(r,1),1e-9)))
    h=lambda r:np.where(r<1,1/np.sqrt(np.maximum(1-2*M*np.minimum(r,1)**2,1e-9)),1/np.sqrt(np.maximum(1-2*M/np.maximum(r,1),1e-9)))
    dN=lambda r:np.where(r<1,M*r*h(r),M/np.maximum(r,1)**2/N(np.maximum(r,1)))
    return N,h,dN
def rays(M,z0,T,na=161,nt=240):
    N,h,dN=metric(M)
    # Hamiltonian in isotropic-like Cartesian form: use polar variables with b; integrate x=(X,Z), direction by momenta: H = N^2 (pr^2/h^2 + L^2/r^2)/2
    al=np.linspace(0,math.pi,na); r=np.full(na,abs(z0)); 

    X=np.zeros(na);Z=np.full(na,z0); 
    # work with Cartesian momenta p: pr = p.x/r ; L^2 = r^2 p^2 - (p.x)^2 ; H = N^2 [ p^2 + (1/h^2-1) (p.n)^2 ]/2
    r0=abs(z0); n0=1/N(r0); PX=np.sin(al)*n0; PZ=np.cos(al)*n0*h(r0)
    g=lambda r:np.where(r<1,-2*M*np.ones_like(r),-2*M/np.maximum(r,1)**3)      # (1/h^2 -1)/r^2
    dg=lambda r:np.where(r<1,0*r,6*M/np.maximum(r,1)**4)
    def f(y):
        X,Z,PX,PZ=y; r=np.sqrt(X*X+Z*Z)+1e-12; q=X*PX+Z*PZ; n=N(r); G=g(r); k=PX*PX+PZ*PZ+G*q*q
        dHr=n*dN(r)*k+.5*n*n*dg(r)*q*q
        return np.array([n*n*(PX+G*q*X),n*n*(PZ+G*q*Z),-dHr*X/r-n*n*G*q*PX,-dHr*Z/r-n*n*G*q*PZ])
    y=np.array([X,Z,PX,PZ]); out=[y[:2].copy()]; dt=T/nt
    for _ in range(nt):
        a=f(y);b=f(y+dt/2*a);c=f(y+dt/2*b);d=f(y+dt*c); y=y+dt/6*(a+2*b+2*c+d); out.append(y[:2].copy())
    out=np.array(out); return al,np.linspace(0,T,nt+1),out[:,0],out[:,1]
def volume(M,zp,zq,T,nq=150,na=161,nt=240):
    N,h,_=metric(M); D=[]
    for z0 in (zp,zq):
        al,t,X,Z=rays(M,z0,T,na,nt); 
        if np.any(np.diff(np.unwrap(np.arctan2(X[1:],Z[1:]-z0),axis=1),axis=1)<=0): return None   # rays cross: caustic inside
        dev=(t[:,None]-np.hypot(X,Z-z0))
        pts=np.c_[np.r_[X.ravel(),-X.ravel()],np.r_[Z.ravel(),Z.ravel()]]; val=np.r_[dev.ravel(),dev.ravel()]
        pts,ix=np.unique(np.round(pts,9),axis=0,return_index=True); D.append((LI(pts,val[ix]),z0))
    zc=(zp+zq)/2
    # region: |x-zp|_opt + |x-zq|_opt < T, contained in a box from the rays of half time
    al,t,X,Z=rays(M,zc,T/2*1.02); ext=max(X.max(),abs(Z-zc).max())*1.02
    g,w=np.polynomial.legendre.leggauss(nq); rr=(g+1)/2*ext; th=(g+1)/2*math.pi; RR,TH=np.meshgrid(rr,th,indexing='ij'); XX=RR*np.sin(TH); ZZ=zc+RR*np.cos(TH)
    tot=sum(d(XX,ZZ)+np.hypot(XX,ZZ-z0) for d,z0 in D); val=np.maximum(T-np.nan_to_num(tot,nan=9e9),0); R=np.hypot(XX,ZZ)
    return 2*math.pi*np.sum(np.outer(w*ext/2,w*math.pi/2)*RR**2*np.sin(TH)*N(R)*h(R)*val)
def fall(M,zmax,z1,z2):  # released at rest at zmax; coordinate and proper time between z1>z2 on the way down
    N,h,_=metric(M); E=float(N(zmax)); v=lambda z:math.sqrt(max((E/float(N(abs(z))))**2-1,1e-300))/float(h(abs(z)))
    # z = zmax - s^2 removes the turning point
    f=lambda s,k:2*s/v(zmax-s*s)*(1 if k else E/float(N(abs(zmax-s*s)))**2); a,b=math.sqrt(max(zmax-z1,0)),math.sqrt(zmax-z2)
    pts=[math.sqrt(zmax-q) for q in (1,-1,0) if z2<q<z1]
    return quad(f,a,b,args=(1,),points=pts or None,limit=200)[0],quad(f,a,b,args=(0,),points=pts or None,limit=200)[0]


def one(a):
    M, zmax, z1, z2 = a
    tau, T = fall(M, zmax, z1, z2)
    fine, coarse = volume(M, z1, z2, T), volume(M, z1, z2, T, 150, 81, 120)
    V0 = math.pi * tau**4 / 24
    return a, tau, (4 * fine - coarse) / 3 / V0, (fine - coarse) / 3 / V0  # the interpolation has an error of second order


if __name__ == "__main__":
    q = volume(1e-9, 0.2, -0.1, 1.0) / (math.pi * (1 - 0.09) ** 2 / 24)
    print("no star: V/V0 = %.6f" % q)
    assert abs(q - 1) < 1e-5
    cases = [(M,) + c for M in (0.1, 0.25, 0.35) for c in ((0.6, 0.6, 0.3), (0.6, 0.3, -0.3), (0.9, 0.9, 0.5), (0.9, 0.6, 0.0), (1.3, 1.0, 0.6), (1.6, 1.5, 1.1))]
    with Pool(4) as pool:
        res = pool.map(one, cases, chunksize=1)
    for (M, zm, z1, z2), tau, v, c in res:
        print("M/R = %.2f, released at %.1f R, falling from %4.1f to %4.1f: tau = %.3f R, V/V0 = %.4f (correction from the coarse grid %+.4f)" % (M, zm, z1, z2, tau, v, c))
    v = [q[2] for q in res]
    print("%d cases, tau from %.2f to %.2f R, V/V0 from %.4f to %.4f" % (len(res), min(q[1] for q in res), max(q[1] for q in res), min(v), max(v)))
    assert abs(min(v) - 1.0008) < 1e-4 and abs(max(v) - 1.175) < 2e-3
