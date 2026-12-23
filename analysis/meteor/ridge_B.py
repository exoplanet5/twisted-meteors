#!/usr/bin/env python
"""ridge_B.py : method B, global forward model of the meteor streaks, plus control experiments.

Model (one colour channel c, linear light, pixel p)
    I_c(p) = sky_c(p) + Sum_j ds F_c(s_j) { G[p-r_cj; sig_c(s_j)] + q1_c G[p-r_cj; S2] + q2_c S2 (n.grad) G[p-r_cj; S2] }
    r_cj   = A + s_j u + [ d(s_j) + dl0_c + dl1_c (s_j/L-1/2) ] n
G  = circular Gaussian integrated over the square pixel; d(s), F_c(s), ln sig_c(s) = cubic B-splines
(knots 4, 4 and 30 px); sky_c = B-spline (60 px knots) x {1, b}.  q1,q2 describe the sharpening halo and the
asymmetric wing of the lens PSF; dl_c is the lateral colour shift relative to G.  All parameters are found together
by Levenberg-Marquardt on the pixels, with a weak prior on the curvature of d (rms KAPPA per px), a relative
model-error floor, Huber weights, one-sided residuals for saturated pixels, and Gaia stars masked.

Controls: straight (1) straight streaks with the measured flux, width, halo and pixel noise added to the real sky next to
the streak, written through the original JPEG tables and extracted with this same code; sine (2) the same with sinusoidal
centrelines; bayer (3) a complete synthetic camera (Bayer mosaic, demosaicing, sharpening, JPEG);
cameras: seven other processing chains; tone: other tone
curves and fit settings.

usage: ridge_B.py fit KEY | straight KEY | sine KEY | bayer KEY | cameras KEY | tone KEY | report KEY | summary     KEY = 6194 4861 1dx spiral
Order: fit, then the controls in any order, then report (CSV, PNG), then summary (JSON).  Partial results go to $RIDGEB_WORK.
astrometry KEY gaia.csv recomputes the hard-coded plate scales, end positions and star lists.
"""
import os, sys, json, math, time, io
os.environ.setdefault('OMP_NUM_THREADS','2')
import numpy as np
from numba import njit
from scipy.linalg import cho_factor, cho_solve
from PIL import Image

HERE='~/atmosphere/twisted-meteor-research'
IMG=HERE+'/twisted_meteors_images/'
OUT=os.environ.get('RIDGEB_OUT',HERE+'/analysis/meteor/')
WORK=os.environ.get('RIDGEB_WORK','/private/tmp/claude-502/s/779143648897/scratchpad/M2/out/')

# A = end nearer the Geminid radiant, B = far end (full-frame pixels, 0-based). scale_* = arcsec/px at s=0 and s=L from
# local cubic astrometry on Gaia DR3 (rms 0.24-0.35 px per axis, 187-826 stars); perp = component perpendicular to the track on the sky.
# trail = motion of a fixed star during the exposure (px).  alt, az (deg) of the streak centre for 40.68 N 117.24 E (spiral: time of 1dx assumed);
# down = angle of the flight direction from straight down (deg); bow = sagitta of the great circle through the ends in pixels (lens distortion).
# radecA, radecB = J2000 position of A and B from the same local astrometry (deg, +-0.01).  +n points to decreasing azimuth in all four images.
CFG={
 '6194':dict(file='IMG_6194.JPG',A=(3705.,1020.),B=(4050.,1007.),pad=(60,30),half=9.,sig0=0.6,S2=1.6,ds=0.75,eps=0.05,
             along=(51.13,48.75),perp=(51.69,50.42),trail=(-1.75,1.70),limG=9.6,radecA=(78.584, 5.431),radecB=(75.136, 2.106),alt=35.5,az=239.5,down=5.1,bow=-0.01),
 '4861':dict(file='IMG_4861_left_edge_nearly_undetectable.JPG',A=(110.,1603.),B=(46.,1702.),pad=(25,25),half=9.,sig0=0.9,S2=2.5,ds=0.75,eps=0.05,
             along=(43.98,43.32),perp=(38.86,38.52),trail=(-2.52,1.10),limG=9.4,radecA=(121.44, 27.326),radecB=(122.78, 26.541),alt=41.0,az=87.5,down=1.6,bow=-0.01),
 '1dx':dict(file='_44P8490-2.jpg',A=(3304.5,815.),B=(3297.5,1432.),pad=(60,30),half=10.,sig0=1.2,S2=3.0,ds=1.0,eps=0.05,
             along=(17.33,17.50),perp=(17.21,17.25),trail=(-3.19,4.11),limG=11.0,radecA=(229.64, 4.579),radecB=(232.029, 2.786),alt=9.3,az=93.2,down=-3.8,bow=-0.08),
 'spiral':dict(file='spiral_meteor.jpg',A=(452.,140.),B=(491.,660.),pad=(45,30),half=10.,sig0=1.2,S2=2.0,ds=1.0,eps=0.05,
             along=(17.31,17.47),perp=(16.92,16.93),trail=(-3.27,3.96),limG=11.1,radecA=(240.474, 13.135),radecB=(242.355, 11.421),alt=6.9,az=79.7,down=2.7,bow=0.14),
}
KAPPA=0.10     # prior rms of d''(s), 1/px
HK,HF,HS,HB=4.0,4.0,30.0,60.0

# ----------------------------------------------------------------------------------------------- numerics
S2R=math.sqrt(2.0); SP=math.sqrt(2*math.pi)

def basis(s,s0,h,n):
    t=(np.asarray(s,float)-s0)/h
    i=np.clip(np.floor(t).astype(np.int64),0,n-4);f=t-i
    v=np.stack([(1-f)**3/6,(3*f**3-6*f**2+4)/6,(-3*f**3+3*f**2+3*f+1)/6,f**3/6],1)
    return i,v

_x=np.arange(-12,12.0001,0.002)
from scipy.special import ndtr
_CDF=np.stack([ndtr(_x),np.exp(-0.5*_x*_x)/SP],1)     # table of the normal cumulative and density, linear interpolation error < 1e-6
@njit(fastmath=True)
def _t(x):
    if x<=-11.99: return 0.0,0.0
    if x>=11.99: return 1.0,0.0
    f=(x+12.0)*500.0;i=int(f);f-=i
    return _CDF[i,0]+f*(_CDF[i+1,0]-_CDF[i,0]),_CDF[i,1]+f*(_CDF[i+1,1]-_CDF[i,1])
@njit(fastmath=True)
def _g1(d,i):
    x1=(d+0.5)*i;x0=(d-0.5)*i
    c1,p1=_t(x1);c0,p0=_t(x0)
    return c1-c0,(p1-p0)*i,-(x1*p1-x0*p0)*i          # integral, d/dd, d/dsigma

@njit(fastmath=True)
def accum(px,py,ap,D,W,SAT,s,h,P0,n,u,dj,dcov,Fj,sigj,q1,q2,s2,kd,vd,kf,vf,ks,vs,kb,vb,bg,
          od,of,os_,ob,oq,ol,N,g,model,R,build):
    """model, chi2 and (build) normal equations of one channel.  dj includes the channel shift; dcov = (s/L-1/2)."""
    npix=px.size;ns=s.size;chi=0.0;nb=kb.shape[1]
    Jd=np.zeros(60);Jf=np.zeros(60);Js=np.zeros(60);idx=np.zeros(200,np.int64);val=np.zeros(200)
    n0=n[0];n1=n[1]; halo=(q1!=0.0) or (q2!=0.0) or (oq>=0)
    for p in range(npix):
        j0=int(math.floor((ap[p]-R-s[0])/h));j1=int(math.ceil((ap[p]+R-s[0])/h))
        if j0<0:j0=0
        if j1>ns-1:j1=ns-1
        m=0.0
        for t in range(nb): m+=vb[p,t]*bg[kb[p,t]]
        mq1=0.0;mq2=0.0;ml0=0.0;ml1=0.0
        some=j1>=j0
        if some:
            kd0=kd[j0];kf0=kf[j0];ks0=ks[j0]
            nd=kd[j1]+4-kd0;nf=kf[j1]+4-kf0;nsg=ks[j1]+4-ks0
            for t in range(nd):Jd[t]=0.0
            for t in range(nf):Jf[t]=0.0
            for t in range(nsg):Js[t]=0.0
            for j in range(j0,j1+1):
                dx=px[p]-(P0[0]+s[j]*u[0]+dj[j]*n0);dy=py[p]-(P0[1]+s[j]*u[1]+dj[j]*n1)
                r2=dx*dx+dy*dy;G=0.0;Gn=0.0;Gs=0.0;sg=sigj[j]
                if r2<(4.5*sg+1)**2:
                    ex,gx,sx=_g1(dx,1.0/sg);ey,gy,sy=_g1(dy,1.0/sg)
                    G=ex*ey;Gn=n0*gx*ey+n1*ex*gy;Gs=sx*ey+ex*sy
                hf=h*Fj[j]
                if halo and r2<(4.0*s2+1)**2:
                    i2=1.0/s2
                    ex,gx,sx=_g1(dx,i2);ey,gy,sy=_g1(dy,i2)
                    G2=ex*ey;G2n=(n0*gx*ey+n1*ex*gy)*s2
                    G2nn=(n0*n0*sx*ey+2*n0*n1*gx*gy*s2+n1*n1*ex*sy)   # s2 * n.HessG.n
                    mq1+=hf*G2;mq2+=hf*G2n
                    G+=q1*G2+q2*G2n
                    Gn+=q1*G2n*i2+q2*G2nn
                m+=hf*G
                if build:
                    dd=-hf*Gn;ml0+=dd;ml1+=dd*dcov[j]
                    a=kd[j]-kd0
                    for t in range(4):Jd[a+t]+=dd*vd[j,t]
                    a=kf[j]-kf0
                    for t in range(4):Jf[a+t]+=h*G*vf[j,t]
                    a=ks[j]-ks0;hs=hf*Gs*sg
                    for t in range(4):Js[a+t]+=hs*vs[j,t]
        model[p]=m
        r=D[p]-m;w=W[p]
        if SAT[p] and r<0: w=0.0
        if w<=0: continue
        chi+=w*r*r
        if build:
            c=0
            if some:
                for t in range(nd): idx[c]=od+kd0+t;val[c]=Jd[t];c+=1
                if ol>=0:
                    idx[c]=ol;val[c]=ml0;c+=1
                    idx[c]=ol+1;val[c]=ml1;c+=1
                for t in range(nf): idx[c]=of+kf0+t;val[c]=Jf[t];c+=1
                for t in range(nsg): idx[c]=os_+ks0+t;val[c]=Js[t];c+=1
                if oq>=0:
                    idx[c]=oq;val[c]=mq1;c+=1
                    idx[c]=oq+1;val[c]=mq2;c+=1
            for t in range(nb): idx[c]=ob+kb[p,t];val[c]=vb[p,t];c+=1
            for a in range(c):
                va=w*val[a];ia=idx[a];g[ia]+=va*r
                for b in range(a+1): N[ia,idx[b]]+=va*val[b]      # one triangle in packed order; symmetrised by the caller
    return chi

def d2pen(n):
    D=np.zeros((n-2,n));i=np.arange(n-2);D[i,i]=1;D[i,i+1]=-2;D[i,i+2]=1
    return D.T@D

# ----------------------------------------------------------------------------------------------- tone curve
def to_lin(v,curve='srgb'):
    v=np.asarray(v,float)/255.
    if curve=='none': return v
    l=np.where(v<=0.04045,v/12.92,((v+0.055)/1.055)**2.4)
    if curve=='srgb': return l
    if curve=='steep': return l**1.4        # sRGB followed by the inverse of a contrast-raising curve
    if curve=='gamma1.5': return v**1.5
    raise ValueError(curve)
def to_srgb(l):
    l=np.clip(l,0,None)
    return 255*np.where(l<=0.0031308,12.92*l,1.055*l**(1/2.4)-0.055)

# ----------------------------------------------------------------------------------------------- the fit
class Streak:
    def __init__(S,img,A,B,origin=(0,0),mask=None,pad=(20,20),half=9.,sig0=1.2,S2=3.0,ds=0.5,eps=0.05,channels=(0,1,2),
                 curve='srgb',satlev=250,halo=True,shift=True,kappa=KAPPA,hk=HK,**_):
        """img = JPEG values (h,w,3); origin = full-frame coordinates of its first pixel"""
        S.A=np.array(A,float);S.B=np.array(B,float);S.L=float(np.hypot(*(S.B-S.A)));S.u=(S.B-S.A)/S.L;S.n=np.array([-S.u[1],S.u[0]])
        S.ch=list(channels);nc=len(S.ch);S.pad=pad;S.half=half
        H,W=img.shape[:2];yy,xx=np.mgrid[0:H,0:W];xx=xx+origin[0];yy=yy+origin[1]
        a=(xx-S.A[0])*S.u[0]+(yy-S.A[1])*S.u[1];b=(xx-S.A[0])*S.n[0]+(yy-S.A[1])*S.n[1]
        sel=(a>-pad[0])&(a<S.L+pad[1])&(abs(b)<half);S.sel=sel;S.origin=origin
        S.px=xx[sel].astype(float);S.py=yy[sel].astype(float);S.a=a[sel];S.b=b[sel]
        S.D=np.array([to_lin(img[...,c][sel],curve) for c in S.ch]);S.sat=np.array([img[...,c][sel]>=satlev for c in S.ch])
        S.good=np.ones(S.a.size,bool) if mask is None else ~mask[sel]
        S.ds=ds;S.s=np.arange(-pad[0]-2,S.L+pad[1]+2+1e-9,ds);s0=S.s[0];rg=S.s[-1]-s0
        nk=lambda h:int(np.ceil(rg/h))+3
        S.hk=hk
        S.nd,S.nf,S.ns,S.nbk=nk(hk),nk(HF),nk(HS),nk(HB)
        S.kd,S.vd=basis(S.s,s0,hk,S.nd);S.kf,S.vf=basis(S.s,s0,HF,S.nf);S.ks,S.vs=basis(S.s,s0,HS,S.ns)
        k,v=basis(S.a,s0,HB,S.nbk)
        S.kb=np.concatenate([k[:,None]+np.arange(4),k[:,None]+np.arange(4)+S.nbk],1);S.vb=np.concatenate([v,v*(S.b/half)[:,None]],1);S.nb=2*S.nbk
        o=S.nd;S.of,S.ob,S.os,S.oq,S.ol=[],[],[],[],[]
        for i,c in enumerate(S.ch):
            S.of.append(o);o+=S.nf;S.ob.append(o);o+=S.nb;S.os.append(o);o+=S.ns
            S.oq.append(o if halo else -1);o+=2*halo
            sh=shift and nc>1 and c!=1;S.ol.append(o if sh else -1);o+=2*sh
        S.np=o;S.S2=S2;S.halo=halo;S.kappa=kappa;S.eps=eps
        S.th=np.zeros(o)
        S.sky=np.zeros(nc)
        far=abs(S.b)>half*0.55
        for i in range(nc):
            S.th[S.os[i]:S.os[i]+S.ns]=np.log(sig0);x=S.D[i][far&S.good];md=np.median(x);S.th[S.ob[i]:S.ob[i]+S.nbk]=md
            S.sky[i]=max(1.4826*np.median(abs(x-md)),1e-4)
        S.th0=S.th.copy();S._prior()
        S.W=np.array([np.where(S.good,1/S.sky[i]**2,0.0) for i in range(nc)]);S.model=np.zeros_like(S.D)
    def _prior(S):
        P=np.zeros((S.np,S.np));P[:S.nd,:S.nd]=d2pen(S.nd)/(S.hk**4*S.kappa**2)+np.eye(S.nd)/8.0**2
        for i in range(len(S.ch)):
            Fm=max(np.percentile(S.D[i],99.8)-np.median(S.D[i]),3*S.sky[i])*2.5
            j=slice(S.of[i],S.of[i]+S.nf);P[j,j]=d2pen(S.nf)/(0.5*Fm)**2+np.eye(S.nf)/(5*Fm)**2
            j=slice(S.ob[i],S.ob[i]+S.nb);P[j,j]=np.eye(S.nb)*1e-3
            j=slice(S.os[i],S.os[i]+S.ns);P[j,j]=d2pen(S.ns)/0.15**2+np.eye(S.ns)/0.6**2
            if S.oq[i]>=0:
                for k in (0,1): P[S.oq[i]+k,S.oq[i]+k]=1/0.3**2
            if S.ol[i]>=0:
                for k in (0,1): P[S.ol[i]+k,S.ol[i]+k]=1/1.0**2
        S.P=P
    def spl(S,th,o,k,v): return (th[o+k[:,None]+np.arange(4)]*v).sum(1)
    def evaluate(S,th,build=1,blur=0.0):
        N=np.zeros((S.np,S.np));g=np.zeros(S.np);chi=0.0
        d=S.spl(th,0,S.kd,S.vd);cov=S.s/S.L-0.5
        for i in range(len(S.ch)):
            F=S.spl(th,S.of[i],S.kf,S.vf);sg=np.sqrt(np.exp(2*S.spl(th,S.os[i],S.ks,S.vs))+blur**2)
            q1,q2=(th[S.oq[i]],th[S.oq[i]+1]) if S.oq[i]>=0 else (0.,0.)
            dj=d+(th[S.ol[i]]+th[S.ol[i]+1]*cov if S.ol[i]>=0 else 0.0)
            R=max(4.5*sg.max()+1,(4*S.S2+1) if S.halo else 0)
            chi+=accum(S.px,S.py,S.a,S.D[i],S.W[i],S.sat[i],S.s,S.ds,S.A,S.n,S.u,dj,cov,F,sg,q1,q2,S.S2,S.kd,S.vd,S.kf,S.vf,S.ks,S.vs,
                       S.kb,S.vb,th[S.ob[i]:S.ob[i]+S.nb],0,S.of[i],S.os[i],S.ob[i],S.oq[i],S.ol[i],N,g,S.model[i],R,build)
        N=N+N.T;N[np.diag_indices(S.np)]*=0.5
        return chi,N,g
    def light(S,i):
        """streak light (model minus sky) of channel i on the fitted pixels"""
        return S.model[i]-(S.th[S.ob[i]:S.ob[i]+S.nb][S.kb]*S.vb).sum(1)
    def reweight(S):
        for i in range(len(S.ch)):
            st=np.clip(S.light(i),0,None);var=S.sky[i]**2+(S.eps*st)**2;r=(S.D[i]-S.model[i])/np.sqrt(var);r=np.where(S.sat[i]&(r<0),0,r)
            S.W[i]=np.where(S.good,1/var*np.where(abs(r)<4,1,4/np.maximum(abs(r),1e-9)),0)
    def solve(S,niter,blur=0.0,rw=0,frozen=(),tol=2e-4,mu=1e-3):
        fr=np.ones(S.np,bool)
        for j in frozen: fr[j]=False
        ix=np.where(fr)[0];chi,N,g=S.evaluate(S.th,1,blur);dt=S.th-S.th0;cost=chi+dt@S.P@dt;k=0
        for it in range(niter):
            M=(N+S.P)[np.ix_(ix,ix)];G=(g-S.P@(S.th-S.th0))[ix];dg=np.diag(M).copy();ok=False
            while mu<1e7:
                try: dl=cho_solve(cho_factor(M+np.diag(mu*dg+1e-12)),G)
                except np.linalg.LinAlgError: mu=max(mu*10,1e-6);continue
                st=np.zeros(S.np);st[ix]=dl;st[:S.nd]=np.clip(st[:S.nd],-1.,1.)
                for i in range(len(S.ch)):
                    j=slice(S.os[i],S.os[i]+S.ns);st[j]=np.clip(st[j],-0.3,0.3)
                th=S.th+st;c2,N2,g2=S.evaluate(th,1,blur);dt=th-S.th0;co=c2+dt@S.P@dt
                if co<=cost*(1+1e-10): ok=True;break
                mu=max(mu*10,1e-6)
            if ok:
                done=(cost-co)<tol*max(cost,1.);S.th=th;chi,N,g,cost=c2,N2,g2,co;mu=max(mu/10,1e-9)
            else: done=True;mu=1e-3
            if done:
                if k<rw: k+=1;S.reweight();chi,N,g=S.evaluate(S.th,1,blur);dt=S.th-S.th0;cost=chi+dt@S.P@dt
                else: break
        S.N,S.chi,S.cost,S.nit=N,chi,cost,it+1
        return S
    def fit(S):
        extra=[slice(o,o+2) for o in S.oq+S.ol if o>=0]
        S.solve(8,blur=2.0,frozen=extra,tol=3e-3);S.solve(6,blur=1.0,frozen=extra,tol=3e-3);S.solve(30,rw=3)
        S.C=np.linalg.inv(S.N+S.P);return S
    def V(S,sout,o,h,n):
        k,v=basis(sout,S.s[0],h,n);M=np.zeros((len(sout),S.np))
        for t in range(4): M[np.arange(len(sout)),o+k+t]=v[:,t]
        return M
    def out(S,sout):
        V=S.V(sout,0,S.hk,S.nd);r=dict(s=np.asarray(sout,float),d=V@S.th,e=np.sqrt(np.einsum('ij,jk,ik->i',V,S.C,V)))
        f,fe,sg,q,dl=[],[],[],[],[];Vs=0
        for i in range(len(S.ch)):
            V=S.V(sout,S.of[i],HF,S.nf);f.append(V@S.th);fe.append(np.sqrt(np.einsum('ij,jk,ik->i',V,S.C,V)))
            k,v=basis(sout,S.s[0],HS,S.ns);sg.append(np.exp(S.spl(S.th,S.os[i],k,v)))
            q.append(S.th[S.oq[i]:S.oq[i]+2] if S.oq[i]>=0 else np.zeros(2));dl.append(S.th[S.ol[i]:S.ol[i]+2] if S.ol[i]>=0 else np.zeros(2))
        r.update(f=np.array(f),fe=np.array(fe),sg=np.array(sg),q=np.array(q),dl=np.array(dl));return r

# ----------------------------------------------------------------------------------------------- images, stars, masks
_im={}
def image(key):
    if key not in _im: _im[key]=np.asarray(Image.open(IMG+CFG[key]['file']).convert('RGB'))
    return _im[key]
def star_mask(key,shape,origin,lim=None,rad=None):
    """capsules along the diurnal trail around Gaia stars brighter than the limit"""
    c=CFG[key];lim=c['limG'] if lim is None else lim;H,W=shape;yy,xx=np.mgrid[0:H,0:W];xx=xx+origin[0];yy=yy+origin[1]
    m=np.zeros(shape,bool);t=np.array(c['trail']);T=np.hypot(*t);t=t/T
    for x,y,G in STARS[key]:
        if G>lim or x<origin[0]-12 or y<origin[1]-12 or x>origin[0]+W+12 or y>origin[1]+H+12: continue
        r=(1.9 if key in('6194','4861') else 2.4)+0.6*max(lim-1.0-G,0) if rad is None else rad
        dx,dy=xx-x,yy-y;al=np.clip(dx*t[0]+dy*t[1],-T/2,T/2);m|=np.hypot(dx-al*t[0],dy-al*t[1])<r
    return m
def crop_box(A,B,shape,margin=95,align=16):
    A,B=np.array(A),np.array(B);lo=np.floor(np.minimum(A,B)-margin).astype(int);hi=np.ceil(np.maximum(A,B)+margin).astype(int)
    x0,y0=max(lo[0]//align*align,0),max(lo[1]//align*align,0);x1,y1=min(-(-hi[0]//align)*align,shape[1]),min(-(-hi[1]//align)*align,shape[0])
    return x0,y0,x1,y1
def run_fit(key,img,origin,A,B,mask,channels=(0,1,2),**kw):
    c={k:v for k,v in CFG[key].items() if k in('pad','half','sig0','S2','ds','eps')};c.update(kw)
    return Streak(img,A,B,origin=origin,mask=mask,channels=channels,**c).fit()

# ----------------------------------------------------------------------------------------------- synthetic streaks
def smooth_noise(rng,shape,sig=0.55):
    from scipy.ndimage import gaussian_filter
    x=gaussian_filter(rng.normal(size=shape),sig);return x/x.std()
def jpeg_cycle(key,crop):
    """encode with the quantisation tables and chroma sampling of the original file and decode again"""
    from PIL import JpegImagePlugin as J
    src=Image.open(IMG+CFG[key]['file']);b=io.BytesIO()
    Image.fromarray(crop).save(b,'JPEG',qtables={k:list(v) for k,v in src.quantization.items()},subsampling=J.get_sampling(src))
    return np.asarray(Image.open(b).convert('RGB'))
def render(shape,origin,A,B,s,d,F,sg,q,dl,S2):
    """linear light of a streak, image (h,w,nc); d,F(c),sg(c) sampled on the fine grid s (px)"""
    A=np.array(A,float);B=np.array(B,float);L=np.hypot(*(B-A));u=(B-A)/L;n=np.array([-u[1],u[0]]);H,W=shape
    yy,xx=np.mgrid[0:H,0:W];xx=xx+float(origin[0]);yy=yy+float(origin[1]);a=(xx-A[0])*u[0]+(yy-A[1])*u[1];b=(xx-A[0])*n[0]+(yy-A[1])*n[1]
    sel=(a>s[0]-15)&(a<s[-1]+15)&(abs(b)<16+abs(d).max());out=np.zeros(shape+(len(F),));cov=s/L-0.5
    z4=np.zeros((len(s),4));k0=np.zeros(len(s),np.int64);kb=np.zeros((sel.sum(),1),np.int64);vb=np.zeros((sel.sum(),1));N=np.zeros((1,1));g=np.zeros(1)
    for i in range(len(F)):
        m=np.zeros(sel.sum())
        accum(xx[sel],yy[sel],a[sel],np.zeros(sel.sum()),np.zeros(sel.sum()),np.zeros(sel.sum(),bool),s,s[1]-s[0],A,n,u,d+dl[i][0]+dl[i][1]*cov,cov,
              F[i],sg[i],q[i][0],q[i][1],S2,k0,z4,k0,z4,k0,z4,kb,vb,np.zeros(1),0,0,0,0,-1,-1,N,g,m,max(4.5*sg[i].max()+1,4*S2+1),0)
        out[sel,i]=m
    return out

# ----------------------------------------------------------------------------------------------- wiggle statistics
def detrend(s,d,w,deg=2):
    t=(s-s.mean())/np.ptp(s)*2;M=np.vander(t,deg+1,increasing=True);c=np.linalg.lstsq(M*np.sqrt(w)[:,None],d*np.sqrt(w),rcond=None)[0]
    return d-M@c
def pgrid(L,Pmin=8.,Pmax=None,over=8): return 1/np.arange(1/(Pmax or L/2.0),1/Pmin,1/(over*L))
def ampspec(s,d,w,P,deg=2):
    """amplitude, phase and explained variance of the least-squares sinusoid (fitted together with a quadratic) at each period"""
    t=(s-s.mean())/np.ptp(s)*2;sw=np.sqrt(w);Q,_=np.linalg.qr(np.vander(t,deg+1,increasing=True)*sw[:,None]);y=d*sw;y=y-Q@(Q.T@y);chi0=y@y
    A=np.empty(len(P));ph=np.empty(len(P));R=np.empty(len(P))
    for i,p in enumerate(P):
        X=np.stack([np.sin(2*np.pi*s/p),np.cos(2*np.pi*s/p)],1)*sw[:,None];X=X-Q@(Q.T@X);c=np.linalg.solve(X.T@X,X.T@y)
        A[i]=np.hypot(*c);ph[i]=np.arctan2(c[1],c[0]);r=y-X@c;R[i]=1-(r@r)/chi0
    return A,ph,R
RANGE={'6194':(45,335),'4861':(4,112),'1dx':(90,606),'spiral':(35,500)}      # px along the axis where the ridge is measurable
E0=0.15                                                                      # px, error floor in all weights
def wstats(key,s,d,e,rng=None):
    """rms after removal of a quadratic, and the strongest sinusoid (largest explained variance, period refined off the grid)"""
    from scipy.optimize import minimize_scalar
    a,b=rng or RANGE[key];m=(s>=a)&(s<=b);w=1/(e[m]**2+E0**2);y=detrend(s[m],d[m],w);P=pgrid(b-a);A,ph,R=ampspec(s[m],d[m],w,P);j=R.argmax()
    lo,hi=1/P[max(j-1,0)],1/P[min(j+1,len(P)-1)];q=minimize_scalar(lambda f:-ampspec(s[m],d[m],w,np.array([1/f]))[2][0],bounds=(lo,hi),method='bounded',options=dict(xatol=1e-7))
    P1=1/q.x;A1,p1,R1=ampspec(s[m],d[m],w,np.array([P1]))
    return dict(rms=float(np.sqrt(np.average(y**2,weights=w))),A=float(A1[0]),P=float(P1),phase=float(p1[0]),R2=float(R1[0]),spec=A,periods=P,s=s[m],y=y)
def quad(s,d,w):
    """coefficients of the weighted quadratic in t = (s-mean)/half-length"""
    t=(s-s.mean())/np.ptp(s)*2;M=np.vander(t,3,increasing=True);return np.linalg.lstsq(M*np.sqrt(w)[:,None],d*np.sqrt(w),rcond=None)[0]

# ----------------------------------------------------------------------------------------------- controls
def track_ok(key,A,B,realAB,nstar,shape):
    """keep clear of the real streak, of the frame border and of bright stars; allow no more masked stars on the track than the real one has"""
    A,B=np.array(A),np.array(B);L=np.hypot(*(B-A));u=(B-A)/L;n=np.array([-u[1],u[0]]);c=CFG[key];h=c['half']
    for f in (-c['pad'][0],L+c['pad'][1]):
        for g in (-h,h):
            q=A+f*u+g*n
            if not(1<q[0]<shape[1]-2 and 1<q[1]<shape[0]-2): return False
    Ar,Br=map(np.array,realAB);Lr=np.hypot(*(Br-Ar));ur=(Br-Ar)/Lr;nr=np.array([-ur[1],ur[0]])
    q=A+np.linspace(-c['pad'][0],L+c['pad'][1],80)[:,None]*u-Ar;al=q@ur;bl=q@nr
    if np.any((abs(bl)<h+5)&(al>-c['pad'][0]-10)&(al<Lr+c['pad'][1]+10)): return False
    st=np.array([(x,y,G) for x,y,G in STARS[key]]);p=st[:,:2]-A;al=p@u;bl=p@n;m=(al>-c['pad'][0])&(al<L+c['pad'][1])
    if np.any(m&(abs(bl)<h)&(st[:,2]<c['limG']-3.0)): return False
    return (m&(abs(bl)<3.5)&(st[:,2]<c['limG'])).sum()<=nstar
def placements(key,nsame,nrand,seed=1,sep=4):
    rng=np.random.default_rng(seed);c=CFG[key];A,B=np.array(c['A']),np.array(c['B']);sh=image(key).shape;out=[];L=np.hypot(*(B-A));u=(B-A)/L;n=np.array([-u[1],u[0]])
    ns=7 if key in('1dx','spiral') else 5;D=170 if key!='4861' else 220;tries=0
    while len(out)<nsame+nrand and tries<200000:
        tries+=1;same=len(out)<nsame;b=rng.uniform(-D,D);a=rng.uniform(-60,60);t=a*u+b*n;th=0.0
        if same: t=np.round(t)
        else: th=np.radians(rng.uniform(-3,3))
        M=(A+B)/2+t;R=np.array([[np.cos(th),-np.sin(th)],[np.sin(th),np.cos(th)]]);A1=M+R@(A-(A+B)/2);B1=M+R@(B-(A+B)/2)
        if not track_ok(key,A1,B1,(A,B),ns,sh): continue
        if any(np.hypot(*(A1-o[0]))<sep for o in out): continue
        out.append((A1,B1,same))
    return out
def template(key):
    z=np.load(WORK+f'fit_{key}.npz');return z
def inject(key,A1,B1,dfun,rng,tmp,noise=True):
    """add a streak with the measured flux, width, colour shift and halo and with centreline dfun(s) to the original JPEG; returns crop, origin"""
    im=image(key);x0,y0,x1,y1=crop_box(A1,B1,im.shape,margin=40);cr=im[y0:y1,x0:x1];s=tmp['sf'];F=np.clip(tmp['Ff'],0,None)
    li=render(cr.shape[:2],(x0,y0),A1,B1,s,dfun(s),list(F),list(tmp['sgf']),tmp['q'],tmp['dl'],CFG[key]['S2'])
    base=to_lin(cr)
    if noise:
        for i in range(3):
            v=tmp['sky'][i]**2*np.clip(li[...,i],0,None)/tmp['skylev'][i]+(tmp['eta'][i]*li[...,i])**2
            li[...,i]=li[...,i]+np.sqrt(v)*smooth_noise(rng,li.shape[:2],0.55 if key in('6194','4861') else 0.35)
    new=np.where(cr>=255,cr,np.clip(np.round(to_srgb(base+li)),0,255)).astype(np.uint8)
    return jpeg_cycle(key,new),(x0,y0)
def extract(key,crop,origin,A1,B1,rng,channels=(0,1,2)):
    """same code and settings as for the real streak; the starting axis is wrong by about half a pixel at each end"""
    L=np.hypot(*(np.array(B1)-A1));u=(np.array(B1)-A1)/L;n=np.array([-u[1],u[0]]);e=rng.normal(0,0.5,2)
    S=run_fit(key,crop,origin,np.array(A1)+e[0]*n,np.array(B1)+e[1]*n,star_mask(key,crop.shape[:2],origin),channels=channels)
    s=np.arange(-CFG[key]['pad'][0],np.floor(S.L)+CFG[key]['pad'][1]+1);r=S.out(s);r['d']=r['d']+e[0]+(e[1]-e[0])*s/S.L;return S,r

def ha_demosaic(M,pat):
    """Hamilton-Adams edge-directed demosaicing of a Bayer mosaic M; pat = (row,col) parity of the red sites (RGGB family)"""
    H,W=M.shape;yy,xx=np.mgrid[0:H,0:W];Rm=(yy%2==pat[0])&(xx%2==pat[1]);Bm=(yy%2!=pat[0])&(xx%2!=pat[1]);Gm=~(Rm|Bm)
    P=np.pad(M,3,mode='reflect');c=lambda dy,dx:P[3+dy:3+dy+H,3+dx:3+dx+W]
    lh=2*c(0,0)-c(0,-2)-c(0,2);lv=2*c(0,0)-c(-2,0)-c(2,0)
    dh=abs(c(0,-1)-c(0,1))+abs(lh);dv=abs(c(-1,0)-c(1,0))+abs(lv)
    gh=(c(0,-1)+c(0,1))/2+lh/4;gv=(c(-1,0)+c(1,0))/2+lv/4
    G=np.where(Gm,M,np.where(dh<dv,gh,np.where(dv<dh,gv,(gh+gv)/2)))
    return G,Rm,Bm,Gm
def demosaic(M,pat,algo):
    from scipy.ndimage import convolve
    H,W=M.shape;yy,xx=np.mgrid[0:H,0:W];Rm=(yy%2==pat[0])&(xx%2==pat[1]);Bm=(yy%2!=pat[0])&(xx%2!=pat[1]);Gm=~(Rm|Bm)
    kr=np.array([[1,2,1],[2,4,2],[1,2,1]])/4.;kg=np.array([[0,1,0],[1,4,1],[0,1,0]])/4.
    if algo=='bilinear':
        return np.stack([convolve(M*Rm,kr,mode='reflect'),convolve(M*Gm,kg,mode='reflect'),convolve(M*Bm,kr,mode='reflect')],-1)
    G=ha_demosaic(M,pat)[0]
    return np.stack([G+convolve((M-G)*Rm,kr,mode='reflect'),G,G+convolve((M-G)*Bm,kr,mode='reflect')],-1)
def bayer_inject(key,A1,B1,dfun,rng,tmp,algo='HA',sig_opt=0.6,sharp=0.8,rsharp=1.0,noise=True,smoothF=12.0,wb=(1.9,1.0,1.65)):
    """complete synthetic camera: optics -> pixel integration -> Bayer mosaic with noise -> demosaicing -> tone curve -> sharpening -> JPEG"""
    from scipy.ndimage import gaussian_filter,gaussian_filter1d
    im=image(key);x0,y0,x1,y1=crop_box(A1,B1,im.shape,margin=40);H,W=y1-y0,x1-x0;s=tmp['sf'];ds=s[1]-s[0]
    F=gaussian_filter1d(np.clip(tmp['Ff']*(1+tmp['q'][:,:1]),0,None),smoothF/2.355/ds,axis=1)
    li=render((H,W),(x0,y0),A1,B1,s,dfun(s),list(F),[np.full(len(s),sig_opt)]*3,np.zeros((3,2)),np.zeros((3,2)),1.0)
    sc=np.array(tmp['skylev'])+li                          # scene, per-colour linear units
    pat=tuple(rng.integers(0,2,2));yy,xx=np.mgrid[0:H,0:W];Rm=(yy%2==pat[0])&(xx%2==pat[1]);Bm=(yy%2!=pat[0])&(xx%2!=pat[1]);Gm=~(Rm|Bm)
    if noise: 
        sd=np.array(tmp['sky'])*tmp.get('rawfac',1.6)*np.sqrt(sc/np.array(tmp['skylev']))
        sc=sc+sd*rng.normal(size=sc.shape)
    M=np.where(Rm,sc[...,0],np.where(Bm,sc[...,2],sc[...,1]))
    # demosaic after scaling the channels to equal sky level (white balance), as cameras do
    wbf=np.array(tmp['skylev'][1])/np.array(tmp['skylev']);D=demosaic(np.where(Rm,M*wbf[0],np.where(Bm,M*wbf[2],M)),pat,algo)/wbf
    v=to_srgb(np.clip(D,0,None));Y=v@np.array([.299,.587,.114]);v=v+sharp*(Y-gaussian_filter(Y,rsharp))[...,None]
    return jpeg_cycle(key,np.clip(np.round(v),0,255).astype(np.uint8)),(x0,y0)

# Bayer-camera settings that reproduce the core width, halo and sky noise of the real frames (tuned on straight synthetic streaks)
CAM={'6194':dict(sig_opt=0.62,sharp=0.8,rsharp=1.0,rawfac=0.70),'4861':dict(sig_opt=0.75,sharp=0.8,rsharp=1.0,rawfac=0.75),
     '1dx':dict(sig_opt=1.05,sharp=0.5,rsharp=1.0,rawfac=0.90),'spiral':dict(sig_opt=1.05,sharp=0.5,rsharp=1.0,rawfac=0.90)}
ETA={'6194':(0.18,0.18,0.20),'4861':(0.26,0.24,0.27),'1dx':(0.15,0.17,0.10),'spiral':(0.18,0.17,0.20)}   # relative pixel noise that matches the real core residual

def real_crop(key):
    c=CFG[key];im=image(key);x0,y0,x1,y1=crop_box(c['A'],c['B'],im.shape);cr=im[y0:y1,x0:x1];return cr,(x0,y0),star_mask(key,cr.shape[:2],(x0,y0))
def core_resid(S):
    dp=np.interp(S.a,S.s,S.spl(S.th,0,S.kd,S.vd));core=(abs(S.b-dp)<1.6)&S.good;o=[]
    for i in range(len(S.ch)):
        li=S.light(i);m=core&(li>0.25*np.percentile(li,99))&~S.sat[i];o.append(float(np.sqrt(np.mean(((S.D[i]-S.model[i])[m]/li[m])**2))))
    return o
def jdump(o,f):
    def dflt(x): return x.tolist() if isinstance(x,np.ndarray) else (float(x) if isinstance(x,np.floating) else int(x) if isinstance(x,np.integer) else bool(x) if isinstance(x,np.bool_) else str(x))
    json.dump(o,open(f,'w'),default=dflt)

def cmd_fit(key):
    """fit the real streak: joint and per colour; store everything the controls need"""
    c=CFG[key];cr,o,mask=real_crop(key);S=run_fit(key,cr,o,c['A'],c['B'],mask);s=np.arange(-c['pad'][0],np.floor(S.L)+c['pad'][1]+1.);J=S.out(s)
    lev=[float(np.median((S.th[S.ob[i]:S.ob[i]+S.nb][S.kb]*S.vb).sum(1))) for i in range(3)]
    z=dict(s=s,d=J['d'],e=J['e'],f=J['f'],fe=J['fe'],sg=J['sg'],q=J['q'],dl=J['dl'],sf=S.s,Ff=np.array([S.spl(S.th,S.of[i],S.kf,S.vf) for i in range(3)]),
           sgf=np.array([np.exp(S.spl(S.th,S.os[i],S.ks,S.vs)) for i in range(3)]),sky=S.sky,skylev=lev,eta=np.array(ETA[key]),chi=S.chi/(S.W>0).sum(),core=core_resid(S))
    dc,ec,fc,fec=[],[],[],[]
    for i in range(3):
        T=run_fit(key,cr,o,c['A'],c['B'],mask,channels=(i,)).out(s);dc.append(T['d']);ec.append(T['e']);fc.append(T['f'][0]);fec.append(T['fe'][0])
    z.update(dc=np.array(dc),ec=np.array(ec),fc=np.array(fc),fec=np.array(fec))
    T=run_fit(key,cr,o,c['A'],c['B'],mask,kappa=2e-5);T0=T.W>0          # same model with a centreline that cannot bend
    W=1/(S.sky[:,None]**2+(S.eps*np.clip(np.array([S.light(i) for i in range(3)]),0,None))**2)*S.good            # common weights for the comparison
    def ch(X): r=X.D-X.model;r=np.where(X.sat&(r<0),0,r);return float((W*r*r).sum())
    z.update(chi_curved=ch(S),chi_straight=ch(T),ndata=int((W>0).sum()),straight_d=T.out(s)['d'])
    img=np.full((5,)+S.sel.shape,np.nan);sky=[(S.th[S.ob[i]:S.ob[i]+S.nb][S.kb]*S.vb).sum(1) for i in range(3)]
    img[0][S.sel]=sum(S.D[i]-sky[i] for i in range(3));img[1][S.sel]=sum(S.light(i) for i in range(3));img[2][S.sel]=S.good;img[3][S.sel]=sum(T.D[i]-T.model[i] for i in range(3))
    z.update(img=img[:4],origin=o,A=S.A,B=S.B)
    np.savez(WORK+f'fit_{key}.npz',**z);w=wstats(key,s,J['d'],J['e']);print(key,'fit rms %.3f A %.3f px P %.2f px R2 %.2f'%(w['rms'],w['A'],w['P'],w['R2']),'core resid',np.round(z['core'],3))

def one(key,cr,o,A1,B1,rng,channels=(0,1,2)):
    S,r=extract(key,cr,o,A1,B1,rng,channels);a,b=RANGE[key];m=(r['s']>=a)&(r['s']<=b);return S,r['s'][m],r['d'][m],r['e'][m]
NTRIAL={'6194':(24,24),'4861':(150,150),'1dx':(24,24),'spiral':(24,24)}
def cmd_straight(key):
    """control 1: straight streaks in the real sky (first half: exact angle and pixel phase of the real streak; second half: random phase, angle within 3 deg)"""
    t=template(key);t={k:t[k] for k in t.files};res=[];w0=real_wave(key);P0=w0['P'];nc=0;nsame,nrand=NTRIAL[key]
    pl=placements(key,nsame,nrand,sep=4 if key!='4861' else 1.5);a,b=RANGE[key]
    for i,(A1,B1,same) in enumerate(pl):
        rng=np.random.default_rng(1000+i);cr,o=inject(key,A1,B1,lambda s:0*s,rng,t);S,r=extract(key,cr,o,A1,B1,rng);m=(r['s']>=a)&(r['s']<=b);s,d,e=r['s'][m],r['d'][m],r['e'][m];w=wstats(key,s,d,e);wt=1/(e**2+E0**2)
        ft=np.array([np.interp(s,t['sf'],t['Ff'][j]) for j in range(3)]);q=dict(A=A1,B=B1,same=same,rms=w['rms'],A_px=w['A'],P=w['P'],A_at_P0=float(ampspec(s,d,wt,np.array([P0]))[0][0]),quad=quad(s,d,wt),s=s,y=w['y'],e=e,spec=w['spec'],periods=w['periods'],core=core_resid(S),
               df=(r['f'][:,m]*(1+r['q'][:,:1])).sum(0)-(ft*(1+t['q'][:,:1])).sum(0),fe=np.sqrt((r['fe'][:,m]**2).sum(0)))
        if i%(len(pl)//12)==0 and nc<12:
            nc+=1;q['colour']=[];q['colour_e']=[]
            for j in range(3): _,s1,d1,e1=one(key,cr,o,A1,B1,np.random.default_rng(1),channels=(j,));q['colour'].append(detrend(s1,d1,1/(e1**2+E0**2)));q['colour_e'].append(e1)
        res.append(q)
    jdump(res,WORK+f'straight_{key}.json');r=np.array([(q['rms'],q['A_px'],q['P']) for q in res]);sm=np.array([q['same'] for q in res])
    print(key,'straight n',len(res),'rms mean %.3f max %.3f'%(r[:,0].mean(),r[:,0].max()),'peak A mean %.3f sd %.3f max %.3f'%(r[:,1].mean(),r[:,1].std(),r[:,1].max()),'same-phase mean %.3f'%r[sm,1].mean(),'core',np.mean([q['core'] for q in res],0).round(3))
def real_wave(key):
    z=template(key);return wstats(key,z['s'],z['d'],z['e'])
def cmd_sine(key,n=None,factors=(0.25,0.5,1.0,1.5)):
    """control 2: sinusoidal streaks with the measured period"""
    n=n or (24 if key in('6194','4861') else 12)
    t=template(key);t={k:t[k] for k in t.files};w0=real_wave(key);A0,P0=w0['A'],w0['P'];res=[];pl=placements(key,0,n*len(factors),seed=7,sep=4 if key!='4861' else 2)
    for i,(A1,B1,_) in enumerate(pl):
        f=factors[i%len(factors)];rng=np.random.default_rng(5000+i);ph=rng.uniform(0,2*np.pi);fun=lambda s:f*A0*np.sin(2*np.pi*s/P0+ph)
        cr,o=inject(key,A1,B1,fun,rng,t);S,s,d,e=one(key,cr,o,A1,B1,rng);w=wstats(key,s,d,e);wt=1/(e**2+E0**2);a,p,_=ampspec(s,d,wt,np.array([P0]))
        a0,p0,_=ampspec(s,fun(s),wt,np.array([P0]));err=detrend(s,d-fun(s),wt)
        # projection of the recovered wave on the injected one in the first / middle / last third
        th=[float(np.sum(d_*f_)/np.sum(f_*f_)) for d_,f_ in ((detrend(s,d,wt)[j],detrend(s,fun(s),wt)[j]) for j in np.array_split(np.arange(len(s)),3))]
        res.append(dict(f=f,A_in=f*A0,A_rec=float(a[0]),A_in_fit=float(a0[0]),dphase=float(np.angle(np.exp(1j*(p[0]-p0[0])))),A_peak=w['A'],P_peak=w['P'],rms_err=float(np.sqrt(np.mean(err**2))),thirds=th))
    jdump(dict(A0=A0,P0=P0,runs=res),WORK+f'sine_{key}.json')
    for f in factors:
        q=[r for r in res if r['f']==f];g=np.array([r['A_rec']/r['A_in_fit'] for r in q]);print(key,'x%.2f in %.3f px: gain %.3f +- %.3f (sd %.3f)'%(f,f*A0,g.mean(),g.std(ddof=1)/np.sqrt(len(g)),g.std(ddof=1)),'P %.2f +- %.2f'%(np.mean([r['P_peak'] for r in q]),np.std([r['P_peak'] for r in q])),
            'thirds',np.mean([r['thirds'] for r in q],0).round(2),'rms err %.3f'%np.mean([r['rms_err'] for r in q]))
def cmd_bayer(key,n=16):
    """control 3: complete synthetic camera (mosaic, demosaicing, sharpening, JPEG) with a straight streak at the real position and angle"""
    t=template(key);t={k:t[k] for k in t.files};c=CFG[key];w0=real_wave(key);cam=dict(CAM[key]);t['rawfac']=cam.pop('rawfac');res=[];keep=STARS[key];STARS[key]=[]
    A,B=np.array(c['A']),np.array(c['B'])
    # the true axis of the real streak: straight part of the fitted ridge
    z=template(key);a,b=RANGE[key];m=(z['s']>=a)&(z['s']<=b);p=np.polyfit(z['s'][m],z['d'][m],1);L=np.hypot(*(B-A));u=(B-A)/L;nn=np.array([-u[1],u[0]]);A2=A+np.polyval(p,0)*nn;B2=B+np.polyval(p,L)*nn
    for algo,amp,N in (('HA',0.,n),('bilinear',0.,n//2),('HA',1.,n//2)):
        for i in range(N):
            rng=np.random.default_rng(9000+i+(0 if algo=='HA' else 500)+int(1000*amp));sh=rng.uniform(-1,1,2) if i>=4 else np.zeros(2);A1,B1=A2+sh,B2+sh;ph=rng.uniform(0,2*np.pi)
            fun=lambda s:amp*w0['A']*np.sin(2*np.pi*s/w0['P']+ph);cr,o=bayer_inject(key,A1,B1,fun,rng,t,algo=algo,**cam);S,s,d,e=one(key,cr,o,A1,B1,rng);w=wstats(key,s,d,e);q=dict(algo=algo,amp=amp,rms=w['rms'],A_px=w['A'],P=w['P'],spec=w['spec'],periods=w['periods'],s=s,y=w['y'],core=core_resid(S),sky=S.sky,sig=[float(np.median(np.exp(S.spl(S.th,S.os[j],S.ks,S.vs)))) for j in range(3)])
            wt=1/(e**2+E0**2)
            if amp: q['gain']=float(ampspec(s,d,wt,np.array([w0['P']]))[0][0]/ampspec(s,fun(s),wt,np.array([w0['P']]))[0][0])
            elif i<8:
                q['colour']=[one(key,cr,o,A1,B1,np.random.default_rng(1),channels=(j,))[2] for j in range(3)]
            res.append(q)
    STARS[key]=keep;jdump(res,WORK+f'bayer_{key}.json')
    for algo,amp in (('HA',0.),('bilinear',0.),('HA',1.)):
        q=[r for r in res if r['algo']==algo and r['amp']==amp];print(key,algo,'wave' if amp else 'straight','n',len(q),'rms %.3f'%np.mean([r['rms'] for r in q]),'peak A mean %.3f max %.3f'%(np.mean([r['A_px'] for r in q]),np.max([r['A_px'] for r in q])),'P',np.round([r['P'] for r in q],1).tolist(),
            'core',np.mean([r['core'] for r in q],0).round(3),'sky',np.mean([r['sky'] for r in q],0).round(4),'sig',np.mean([r['sig'] for r in q],0).round(2),('gain %.3f +- %.3f'%(np.mean([r['gain'] for r in q]),np.std([r['gain'] for r in q])) if amp else ''))
def cmd_tone(key):
    """sensitivity of the real ridge to the tone curve and to the settings of the fit"""
    c=CFG[key];cr,o,mask=real_crop(key);z=template(key);s=z['s'];ref=wstats(key,s,z['d'],z['e']);out=[]
    H,W=cr.shape[:2]
    for name,kw,mk in (('srgb',{},mask),('none',dict(curve='none'),mask),('gamma1.5',dict(curve='gamma1.5'),mask),('steep',dict(curve='steep'),mask),('knots 3 px',dict(hk=3.),mask),('knots 5 px',dict(hk=5.),mask),
                       ('curvature prior x2',dict(kappa=0.2),mask),('curvature prior /2',dict(kappa=0.05),mask),('no halo terms',dict(halo=False),mask),('band half-width 6 px',dict(half=6.),mask),('halo width x1.4',dict(S2=c['S2']*1.4),mask),
                       ('no star masks',{},None),('masks 0.6 mag deeper',{},star_mask(key,(H,W),o,lim=c['limG']+0.6))):
        S=run_fit(key,cr,o,c['A'],c['B'],mk,**kw);r=S.out(s);w=wstats(key,s,r['d'],r['e']);df=w['y']-ref['y'];out.append(dict(name=name,A=w['A'],P=w['P'],rms=w['rms'],R2=w['R2'],diff_rms=float(np.sqrt(np.mean(df**2))),diff_max=float(abs(df).max()),chi=float(S.chi/(S.W>0).sum())))
        print(key,'%-22s'%name,'A %.3f P %.2f rms %.3f  diff rms %.3f max %.3f chi/n %.2f'%(w['A'],w['P'],w['rms'],out[-1]['diff_rms'],out[-1]['diff_max'],out[-1]['chi']),flush=True)
    jdump(out,WORK+f'tone_{key}.json')

def camera_variant(key,A1,B1,rng,tmp,algo,nr,sharp,sig_opt,rawfac,smoothF=12.0):
    """straight streak through other demosaicing (OpenCV edge-aware, VNG), noise-reduction and sharpening choices"""
    import cv2
    from scipy.ndimage import gaussian_filter,gaussian_filter1d
    cv2.setNumThreads(1);im=image(key);x0,y0,x1,y1=crop_box(A1,B1,im.shape,margin=40);H,W=y1-y0,x1-x0;s=tmp['sf'];ds=s[1]-s[0]
    F=gaussian_filter1d(np.clip(tmp['Ff']*(1+tmp['q'][:,:1]),0,None),smoothF/2.355/ds,axis=1)
    li=render((H,W),(x0,y0),A1,B1,s,0*s,list(F),[np.full(len(s),sig_opt)]*3,np.zeros((3,2)),np.zeros((3,2)),1.0)
    sl=np.array(tmp['skylev']);sc=sl+li;sc=sc+np.array(tmp['sky'])*rawfac*np.sqrt(sc/sl)*rng.normal(size=sc.shape)
    yy,xx=np.mgrid[0:H,0:W];R=(yy%2==0)&(xx%2==0);B=(yy%2==1)&(xx%2==1);wbf=sl[1]/sl;M=np.where(R,sc[...,0]*wbf[0],np.where(B,sc[...,2]*wbf[2],sc[...,1]))
    if algo=='HA': D=demosaic(M,(0,0),'HA')
    else:
        mx=np.percentile(M,99.95)*1.15
        if algo=='EA': D=cv2.cvtColor(np.clip(M/mx*65535,0,65535).astype(np.uint16),cv2.COLOR_BayerRGGB2RGB_EA).astype(float)/65535*mx
        else: D=(cv2.cvtColor(np.clip(np.sqrt(np.clip(M/mx,0,None))*255,0,255).astype(np.uint8),cv2.COLOR_BayerRGGB2RGB_VNG).astype(float)/255)**2*mx
    v=to_srgb(np.clip(D/wbf,0,None))
    if nr=='bilateral': v=cv2.bilateralFilter(v.astype(np.float32),5,12,1.2).astype(float)
    if nr=='nlm': v=cv2.fastNlMeansDenoisingColored(np.clip(np.round(v),0,255).astype(np.uint8),None,4,6,5,15).astype(float)
    if nr=='median': v=np.stack([cv2.medianBlur(v[...,i].astype(np.float32),3) for i in range(3)],-1).astype(float)*0.5+v*0.5
    Y=v@np.array([.299,.587,.114]);v=v+sharp*(Y-gaussian_filter(Y,1.0))[...,None]
    return jpeg_cycle(key,np.clip(np.round(v),0,255).astype(np.uint8)),(x0,y0)
def cmd_cameras(key,n=6):
    """control 3b: seven further camera-like processing chains, straight streak at the real place and angle"""
    t=template(key);t={k:t[k] for k in t.files};keep=STARS[key];STARS[key]=[];w0=real_wave(key);a,b=RANGE[key];m=(t['s']>=a)&(t['s']<=b);p=np.polyfit(t['s'][m],t['d'][m],1)
    A,B=np.array(CFG[key]['A']),np.array(CFG[key]['B']);L=np.hypot(*(B-A));u=(B-A)/L;nn=np.array([-u[1],u[0]]);A2=A+np.polyval(p,0)*nn;B2=B+np.polyval(p,L)*nn;f=CAM[key]['sig_opt']/0.62;g=CAM[key]['rawfac']/0.70;out=[]
    for algo,nr,sharp,so,rf in (('EA','',0.8,0.6,.7),('VNG','',0.8,0.6,.7),('HA','bilateral',0.8,0.6,1.5),('HA','nlm',0.8,0.6,1.5),('HA','median',1.2,0.6,1.0),('HA','',2.0,0.5,.7),('EA','nlm',1.5,0.45,1.5)):
        r=[]
        for i in range(n):
            rng=np.random.default_rng(100+i);sh=rng.uniform(-1,1,2);cr,o=camera_variant(key,A2+sh,B2+sh,rng,t,algo,nr,sharp,so*f,rf*g);S,s,d,e=one(key,cr,o,A2+sh,B2+sh,rng);w=wstats(key,s,d,e)
            r.append((w['rms'],w['A'],w['P'],float(ampspec(s,d,1/(e**2+E0**2),np.array([w0['P']]))[0][0])))
        r=np.array(r);out.append(dict(demosaic=algo,noise_reduction=nr or 'none',sharpening=sharp,n=n,rms=float(r[:,0].mean()),peak_max=float(r[:,1].max()),peak_period_median=float(np.median(r[:,2])),amp_at_wave_max=float(r[:,3].max())));print(key,out[-1],flush=True)
    STARS[key]=keep;jdump(out,WORK+f'cameras_{key}.json')

# linear start values of the local astrometry: tangent point (deg), pixel of the tangent point, d(x,y)/d(xi) and d(x,y)/d(eta) in px per degree
LOCAL={
 '6194':(76.8335,3.7539,(3877.5,1013.5),(-52.51,51.03),(-49.36,-48.88)),
 '4861':(122.1246,26.9441,(78.0,1652.5),(-84.72,36.79),(-47.27,-70.10)),
 '1dx':(230.8400,3.6936,(3301.0,1123.5),(-127.42,164.25),(-165.56,-125.68)),
 'spiral':(241.4131,12.2793,(471.5,400.0),(-133.43,161.87),(-165.79,-129.99))}
def cmd_astrometry(key,gaia_csv):
    """recompute the plate scales, end positions, trail vector and star list of CFG and STARS from a Gaia DR3 table
    (columns ra, dec, phot_g_mean_mag, pmra, pmdec; radius about 620 px around the streak, G < 10 for 24 mm, G < 11.6 for 85 mm)"""
    import sep
    from scipy.spatial import cKDTree
    c=CFG[key];r0,d0,C,ex,ee=LOCAL[key];C=np.array(C);g=np.genfromtxt(gaia_csv,delimiter=',',names=True);dt=2013.95-2016.0;D=np.radians
    dec=g['dec']+np.nan_to_num(g['pmdec'])*dt/3.6e6;ra=g['ra']+np.nan_to_num(g['pmra'])*dt/3.6e6/np.cos(D(g['dec']));G=g['phot_g_mean_mag']
    cc=np.sin(D(d0))*np.sin(D(dec))+np.cos(D(d0))*np.cos(D(dec))*np.cos(D(ra-r0));X=np.degrees(np.cos(D(dec))*np.sin(D(ra-r0))/cc);E=np.degrees((np.cos(D(d0))*np.sin(D(dec))-np.sin(D(d0))*np.cos(D(dec))*np.cos(D(ra-r0)))/cc)
    T=lambda x,y,o:np.stack([np.atleast_1d(x)**i*np.atleast_1d(y)**j for i in range(o+1) for j in range(o+1-i)],-1)
    im=image(key).astype(np.float32).sum(2);H,W=im.shape;x0,x1,y0,y1=int(max(C[0]-720,0)),int(min(C[0]+720,W)),int(max(C[1]-720,0)),int(min(C[1]+720,H));sub=im[y0:y1,x0:x1].copy(order='C');bk=sep.Background(sub,bw=48,bh=48)
    ob=sep.extract(sub-bk.back(),4 if key in('6194','4861') else 3,err=bk.globalrms,minarea=5);xy=np.c_[ob['x']+x0,ob['y']+y0];tree=cKDTree(xy);P=C+X[:,None]*np.array(ex)+E[:,None]*np.array(ee);bright=G<(9.0 if key in('6194','4861') else 11.0)
    for tol,o in ((8,1),(5,2),(3,2),(2.5,3),(2,3),(2,3)):
        d,j=tree.query(P);m=bright&(d<tol)&(np.hypot(*(P-C).T)<620);q=xy[j[m]]-C;M=T(X[m],E[m],o);w=np.ones(m.sum())
        for _ in range(8): cf=np.linalg.lstsq(M*w[:,None],q*w[:,None],rcond=None)[0];r=np.hypot(*(q-M@cf).T);w=1/np.sqrt(1+(r/0.4)**2)
        P=T(X,E,o)@cf+C
    f=lambda v:(T(v[0],v[1],o)@cf+C)[0]
    def inv(p):
        v=np.zeros(2)
        for _ in range(30): J=np.c_[(f(v+[1e-3,0])-f(v-[1e-3,0]))/2e-3,(f(v+[0,1e-3])-f(v-[0,1e-3]))/2e-3];v=v+np.linalg.solve(J,p-f(v))
        return v,np.linalg.inv(J)*3600
    A,B=np.array(c['A']),np.array(c['B']);L=np.hypot(*(B-A));u=(B-A)/L;n=np.array([-u[1],u[0]]);print(key,'stars',m.sum(),'rms per axis %.2f px'%np.sqrt(np.mean(r[r<2]**2)/2))
    for nm,p in (('A',A),('B',B)):
        v,Ji=inv(p);a,b=Ji@u,Ji@n;x,y=D(v);de=np.cos(D(d0))-y*np.sin(D(d0));print('  ',nm,'along %.2f across %.2f arcsec/px'%(np.hypot(*a),abs(a[0]*b[1]-a[1]*b[0])/np.hypot(*a)),'RA %.3f Dec %.3f'%((r0+np.degrees(np.arctan2(x,de)))%360,np.degrees(np.arctan2(np.sin(D(d0))+y*np.cos(D(d0)),np.hypot(x,de)))))
    h=15.041*(8 if key in('6194','4861') else 6)/7200*np.cos(D(d0));print('   trail px',np.round(f(np.array([h,0]))-f(np.array([-h,0])),2),' stars brighter than the mask limit:',int((G<c['limG']).sum()))

# ----------------------------------------------------------------------------------------------- products
def scale_at(key,s):
    """arcsec per px along and across the track at axis coordinate s (px)"""
    c=CFG[key];L=np.hypot(*(np.array(c['B'])-c['A']));f=np.asarray(s,float)/L;return c['along'][0]+f*(c['along'][1]-c['along'][0]),c['perp'][0]+f*(c['perp'][1]-c['perp'][0])
def runmed(x,k=9):
    p=np.pad(x,k//2,mode='edge');return np.median(np.lib.stride_tricks.sliding_window_view(p,k),axis=1)
def beats(t):
    """periods (px along the streak) at which the sub-pixel phase of a straight line with direction t repeats"""
    t=abs(np.asarray(t));f=lambda m,n:1/abs(m*t[0]-n*t[1])
    if min(t)<0.2: p=1/min(t);return dict(pixel=p,bayer=2*p,jpeg_block=[8/t[0],8/t[1]],note='streak nearly parallel to a pixel axis: one pixel row/column is crossed every "pixel" px')
    return dict(pixel=f(3,2),bayer=f(1.5,1),jpeg_block=[8/t[0],8/t[1]],note='oblique streak: the slope is close to 2/3, so the 3:2 lattice direction gives the slowest beat; "bayer" is the same for the 2 px colour mosaic')
def two_period(s,d,w,P0,P):
    t=(s-s.mean())/np.ptp(s)*2;M=np.stack([np.ones(len(s)),t,t*t]+[f(2*np.pi*s/p) for p in (P0,P) for f in (np.sin,np.cos)],1);c=np.linalg.lstsq(M*np.sqrt(w)[:,None],d*np.sqrt(w),rcond=None)[0];return float(np.hypot(*c[-2:]))
def offpeak(w0,st,pm,Lr):
    """significance when everything in the real spectrum outside the main peak is counted as noise (exponential statistics of the power)"""
    f=1/w0['periods'];o=abs(f-1/w0['P'])>1.5/Lr;ro=float(np.sqrt(np.mean(w0['spec'][o]**2)));ri=float(np.sqrt(np.mean(np.array([r['spec'] for r in st])[:,o]**2)));nf=(f.max()-f.min())*Lr;x=np.exp(-(w0['A']/ro)**2)
    return dict(real_offpeak_rms_amplitude_arcsec=round(ro*pm,2),injected_rms_amplitude_arcsec=round(ri*pm,2),ratio=round(ro/ri,2),independent_frequencies=round(float(nf),1),false_alarm_probability=max(float(-np.expm1(nf*np.log1p(-x))),1e-12) if x<1 else 1.0,note='off-peak power of the real streak contains real structure as well as noise, so this is an upper limit on the false-alarm probability')
def harmonics(bt,P0,Lr):
    """harmonics of the two beats nearest to the measured period; distance in units of the frequency resolution 1/length"""
    o=[]
    for nm in ('bayer','pixel'):
        n=max(1,int(round(bt[nm]/P0)));o.append(dict(beat=nm,harmonic=n,period_px=round(bt[nm]/n,2),distance_in_resolution_elements=round(abs(n/bt[nm]-1/P0)*Lr,2)))
    return o
def cmd_report(key):
    from scipy.ndimage import gaussian_filter1d
    J=lambda n:json.load(open(WORK+f'{n}_{key}.json'));cams=J('cameras')
    z=template(key);st,si,by,to=J('straight'),J('sine'),J('bayer'),J('tone');a,b=RANGE[key];m=(z['s']>=a)&(z['s']<=b);s=z['s'][m];n=len(s);d=z['d'][m];e=z['e'][m];wt=1/(e**2+E0**2);w0=wstats(key,z['s'],z['d'],z['e']);P0,A0=w0['P'],w0['A']
    # --- error calibration on the straight injections
    Y=np.array([r['y'][:n] for r in st]);E=np.array([r['e'][:n] for r in st]);mad=runmed(1.4826*np.median(abs(Y),0));ei=np.median(E,0);noise=mad*np.maximum(e/ei,1.0)
    proc=float(np.mean([t['diff_rms'] for t in to if t['name'] in('none','gamma1.5','steep')]));B=beats
    A,Bp=z['A'],z['B'];L=np.hypot(*(Bp-A));u=(Bp-A)/L;nn=np.array([-u[1],u[0]])
    X=A+s[:,None]*u+d[:,None]*nn; Xc=np.average(X,axis=0,weights=wt);C=((X-Xc)*wt[:,None]).T@(X-Xc);ev,V=np.linalg.eigh(C);t=V[:,1];t=t*np.sign(t@u);n2=np.array([-t[1],t[0]])
    sp=(X-X[0])@t;op=(X-Xc)@n2;bt=beats(t)
    ha=[r for r in by if r['algo']=='HA' and r['amp']==0];bi=[r for r in by if r['algo']=='bilinear' and r['amp']==0]
    alias=float(np.sqrt(np.mean([ampspec(np.array(r['s']),np.array(r['y']),np.ones(len(r['s'])),np.array([bt['bayer']]))[0][0]**2 for r in ha])/2)) if key=='6194' else 0.0
    err=np.sqrt(noise**2+proc**2+alias**2)
    al,pe=scale_at(key,s);sa=np.concatenate([[0],np.cumsum(np.diff(sp)*(al[1:]+al[:-1])/2)]);oa=op*pe;M=np.vander(sa,3,increasing=True);tr=np.linalg.lstsq(M/np.array([1,1e3,1e6])*np.sqrt(wt)[:,None],oa*np.sqrt(wt),rcond=None)[0]/np.array([1,1e3,1e6]);off=oa-M@tr
    # quadratic coefficient and its scatter in straight injections
    q2=quad(s,d,wt)[2];q2s=np.std([r['quad'][2] for r in st])
    # --- colours
    col=[r for r in st if 'colour' in r];oc=[];fac=[]
    for i in range(3):
        yc=np.array([r['colour'][i][:n] for r in col]);ec=np.array([r['colour_e'][i][:n] for r in col]);k=float(np.median(1.4826*np.median(abs(yc),0)/np.median(ec,0)));fac.append(k);dc=z['dc'][i][m];xc=((A+s[:,None]*u+dc[:,None]*nn)-Xc)@n2*pe-M@tr
        bad=(z['ec'][i][m]*k>0.5)|(z['fc'][i][m]<3*z['fec'][i][m]);oc.append(np.where(bad,np.nan,xc))
    q1=z['q'][:,:1];flux=(z['f'][:,m]*(1+q1)).sum(0);df=np.array([r['df'][:n] for r in st]);fe=np.sqrt((z['fe'][:,m]**2).sum(0));kf=float(np.median(1.4826*np.median(abs(df-np.median(df,0)),0)/np.median([r['fe'][:n] for r in st],0)));fe=fe*max(kf,1)
    sig=(z['sg'][:,m]*np.clip(z['f'][:,m],1e-6,None)).sum(0)/np.clip(z['f'][:,m],1e-6,None).sum(0)
    with open(OUT+f'ridge_B_{key}.csv','w') as fo:
        fo.write('s_arcsec,x_px,y_px,off_arcsec,off_err_arcsec,off_R,off_G,off_B,flux,flux_err,sigma_px\n')
        for i in range(n): fo.write(','.join(['%.2f'%sa[i],'%.3f'%X[i,0],'%.3f'%X[i,1],'%.3f'%off[i],'%.3f'%(err[i]*pe[i])]+['%.3f'%oc[j][i] if np.isfinite(oc[j][i]) else 'NaN' for j in range(3)]+['%.5f'%flux[i],'%.5f'%fe[i],'%.3f'%sig[i]])+'\n')
    # --- wave
    pm,am=float(np.average(pe,weights=wt)),float(np.average(al,weights=wt));g1=[r for r in si['runs'] if r['f']==1.0];sP=float(np.std([r['P_peak'] for r in g1],ddof=1));fA=np.array([r['A_at_P0'] for r in st]);sA=float(np.sqrt(np.mean(fA**2)/2))
    pk=np.array([r['A_px'] for r in st]);rm=np.array([r['rms'] for r in st]);sm=np.array([r['same'] for r in st]);be=float(pk.std(ddof=1)/1.2825);mu=float(pk.mean()-0.5772*be)
    colour=[]
    for i in range(3):
        wc=1/(z['ec'][i][m]**2+E0**2);x=ampspec(s,z['dc'][i][m],wc,np.array([P0]));nA=float(np.sqrt(np.mean([ampspec(s,np.array(r['colour'][i][:n]),np.ones(n),np.array([P0]))[0][0]**2 for r in col])/2));colour.append((float(x[0][0]),float(np.degrees(x[1][0])),nA))
    loc=[];W=2*P0
    for sc in np.arange(a+W/2,b-W/2+.1,P0/2):
        j=(s>=sc-W/2)&(s<=sc+W/2);x=(s[j]-sc)/W;G=np.stack([np.ones(j.sum()),x,np.sin(2*np.pi*s[j]/P0),np.cos(2*np.pi*s[j]/P0)],1);w=wt[j];Q=lambda y:np.linalg.lstsq(G*np.sqrt(w)[:,None],y*np.sqrt(w),rcond=None)[0][2:]
        c=Q(d[j]);nl=np.sqrt(np.mean([np.sum(Q(r[j])**2) for r in Y])/2);k=np.argmin(abs(s-sc));loc.append(dict(s_arcsec=round(float(sa[k]),1),amp_arcsec=round(float(np.hypot(*c)*pe[k]),2),amp_err_arcsec=round(float(nl*pe[k]),2),phase_minus_global_deg=round(float(np.degrees(np.angle(np.exp(1j*(np.arctan2(c[1],c[0])-w0['phase']))))),1),phase_err_deg=round(float(np.degrees(nl/np.hypot(*c))),1)))
    halves=[]
    for h0,h1 in ((a,(a+b)/2),((a+b)/2,b)): h=wstats(key,z['s'],z['d'],z['e'],rng=(h0,h1));halves.append(dict(period_arcsec=round(h['P']*am,1),period_px=round(h['P'],2),amplitude_arcsec=round(h['A']*pm,2),explained_variance=round(h['R2'],2)))
    # flux modulation at the wave period and the along-track amplitude it could correspond to
    F=flux;w5=P0/2.355*1.2;Fs=gaussian_filter1d(F,w5,mode='nearest');lr=np.log(np.clip(F,0.05*F.max(),None)/np.clip(Fs,0.05*F.max(),None));wf=np.clip(Fs/Fs.max(),0.1,1)**2;gn=1-np.exp(-0.5*(2*np.pi/P0*w5)**2)
    Pn=P0*np.geomspace(0.5,2,25);fm=float(ampspec(s,lr,wf,np.array([P0]))[0][0]/gn);fb=float(np.sqrt(np.mean((ampspec(s,lr,wf,Pn)[0]/(1-np.exp(-0.5*(2*np.pi/Pn*w5)**2)))**2)))
    tab=[]
    for f in (0.25,0.5,1.0,1.5):
        r=[x for x in si['runs'] if x['f']==f];g=np.array([x['A_rec']/x['A_in_fit'] for x in r]);tab.append(dict(factor=f,A_in_arcsec=round(f*si['A0']*pm,2),gain_mean=round(float(g.mean()),3),gain_sem=round(float(g.std(ddof=1)/np.sqrt(len(g))),3),gain_scatter=round(float(g.std(ddof=1)),3),period_recovered_px=round(float(np.mean([x['P_peak'] for x in r])),2),period_scatter_px=round(float(np.std([x['P_peak'] for x in r],ddof=1)),2),
                rms_error_arcsec=round(float(np.mean([x['rms_err'] for x in r])*pm),2),gain_first_mid_last_third=[round(float(v),2) for v in np.mean([x['thirds'] for x in r],0)],n=len(r)))
    bs=lambda q:dict(n=len(q),rms_arcsec=round(float(np.mean([r['rms'] for r in q])*pm),2),peak_amp_mean_arcsec=round(float(np.mean([r['A_px'] for r in q])*pm),2),peak_amp_max_arcsec=round(float(np.max([r['A_px'] for r in q])*pm),2),peak_period_median_px=round(float(np.median([r['P'] for r in q])),1),amp_at_wave_period_max_arcsec=round(float(np.max([ampspec(np.array(r['s']),np.array(r['y']),np.ones(len(r['s'])),np.array([P0]))[0][0] for r in q])*pm),2))
    bw=[r['gain'] for r in by if r['amp']==1.]
    R=dict(image=key,range_px_from_A=[a,b],rows=n,axis=dict(start_px=[float(v) for v in X[0]+(((Xc-X[0])@n2)*n2)],direction_u=[float(v) for v in t],normal_n=[float(v) for v in n2],length_arcsec=float(sa[-1]),n_on_sky='decreasing azimuth',flight_vs_straight_down_deg=CFG[key]['down'],altitude_deg=CFG[key]['alt'],azimuth_deg=CFG[key]['az']),
        nominal_points=dict(A_px=list(CFG[key]['A']),A_radec_deg=list(CFG[key]['radecA']),B_px=list(CFG[key]['B']),B_radec_deg=list(CFG[key]['radecB'])),
        plate_scale=dict(along_arcsec_per_px=[float(al[0]),float(al[-1])],across_arcsec_per_px=[float(pe[0]),float(pe[-1])]),
        trend_removed=dict(form='off_raw_arcsec = c0 + c1*s + c2*s^2 + off_arcsec, s in arcsec, off_raw measured from the fitted straight axis',c0=float(tr[0]),c1=float(tr[1]),c2=float(tr[2]),sagitta_like_quadratic_px=float(q2),sagitta_error_px=float(q2s),great_circle_bow_from_lens_px=CFG[key]['bow']),
        model=dict(reduced_chi2=float(z['chi']),core_sigma_px_RGB=[round(float(np.median(z['sg'][i][m])),2) for i in range(3)],halo_q1_RGB=np.round(z['q'][:,0],3).tolist(),wing_q2_RGB=np.round(z['q'][:,1],3).tolist(),halo_width_px=CFG[key]['S2'],colour_shift_px_R_B_minus_G=[round(float(z['dl'][0][0]),3),round(float(z['dl'][2][0]),3)],chi2_free_centreline=float(z['chi_curved']),chi2_unbent_centreline=float(z['chi_straight']),n_pixels_x_channels=int(z['ndata']),core_residual_over_light_RGB=np.round(z['core'],3).tolist()),
        wave=dict(rms_arcsec=round(w0['rms']*pm,2),rms_px=round(w0['rms'],3),period_arcsec=round(P0*am,1),period_err_arcsec=round(max(sP,0.02)*am,1),period_px=round(P0,2),period_err_px=round(max(sP,0.02),2),amplitude_arcsec=round(A0*pm,2),amplitude_err_arcsec=round(float(np.hypot(sA,proc))*pm,2),amplitude_px=round(A0,3),explained_variance=round(w0['R2'],3),cycles=round(float((b-a)/P0),1),phase_deg_sin_at_A=round(float(np.degrees(w0['phase'])),1),second_harmonic_amplitude_arcsec=round(two_period(s,d,wt,P0,P0/2)*pm,2),first_half=halves[0],second_half=halves[1],note='period_err covers measurement noise only; the difference between the halves shows how far the wave is from strictly periodic'),
        colour_check=dict(amp_px_RGB=[round(c[0],3) for c in colour],amp_err_px_RGB=[round(c[2],3) for c in colour],phase_minus_G_deg_R_B=[round(colour[0][1]-colour[1][1],1),round(colour[2][1]-colour[1][1],1)],phase_err_deg_RGB=[round(float(np.degrees(c[2]/c[0])),1) for c in colour]),
        local_wave=loc,
        off_error_budget_px=dict(noise_median=round(float(np.median(noise)),3),processing=round(proc,3),bayer_alias_rms=round(alias,3),formal_error_inflation=round(float(np.median(mad/ei)),2),formal_error_inflation_RGB=[round(v,2) for v in fac],flux_error_inflation=round(kf,2)),
        control1_straight=dict(n=len(st),n_same_pixel_phase=int(sm.sum()),false_rms_mean_arcsec=round(float(rm.mean())*pm,2),false_rms_p95_arcsec=round(float(np.percentile(rm,95))*pm,2),false_rms_max_arcsec=round(float(rm.max())*pm,2),false_peak_mean_arcsec=round(float(pk.mean())*pm,2),false_peak_sd_arcsec=round(float(pk.std(ddof=1))*pm,2),false_peak_p95_arcsec=round(float(np.percentile(pk,95))*pm,2),false_peak_max_arcsec=round(float(pk.max())*pm,2),
              false_peak_mean_same_phase_arcsec=round(float(pk[sm].mean())*pm,2),false_peak_mean_random_phase_arcsec=round(float(pk[~sm].mean())*pm,2),false_amp_at_wave_period_rms_arcsec=round(float(np.sqrt(np.mean(fA**2)))*pm,2),n_false_ge_real=int((pk>=A0).sum()),n_false_rms_ge_real=int((rm>=w0['rms']).sum()),p_empirical_upper=float((1+(pk>=A0).sum())/(len(pk)+1)),z_of_real_peak=round(float((A0-pk.mean())/pk.std(ddof=1)),1),real_over_max_false=round(float(A0/pk.max()),2),p_gumbel_extrapolated=max(float(-np.expm1(-np.exp(-(A0-mu)/be))),1e-12)),
        offpeak_noise_check=offpeak(w0,st,pm,b-a),
        control2_sinusoids=tab,
        control3_pixel_grid=dict(beat_pixel_px=round(bt['pixel'],1),beat_bayer_px=round(bt['bayer'],1),jpeg_block_px=[round(v,1) for v in bt['jpeg_block']],note=bt['note'],measured_period_px=round(P0,2),real_amp_at_bayer_beat_arcsec=round(two_period(s,d,wt,P0,bt['bayer'])*pm,2),real_amp_at_pixel_beat_arcsec=round(two_period(s,d,wt,P0,bt['pixel'])*pm,2),synthetic_camera_edge_directed=bs(ha),synthetic_camera_bilinear=bs(bi),wave_gain_through_synthetic_camera=[round(float(np.mean(bw)),3),round(float(np.std(bw,ddof=1)),3)],
              other_processing_chains=[dict(demosaic=q['demosaic'],noise_reduction=q['noise_reduction'],sharpening=q['sharpening'],n=q['n'],peak_amp_max_arcsec=round(q['peak_max']*pm,2),peak_period_median_px=round(q['peak_period_median'],1),amp_at_wave_period_max_arcsec=round(q['amp_at_wave_max']*pm,2)) for q in cams],
              nearest_harmonics=harmonics(bt,P0,b-a)),
        sensitivity=[dict(setting=t_['name'],amplitude_arcsec=round(t_['A']*pm,2),period_px=round(t_['P'],2),rms_difference_arcsec=round(t_['diff_rms']*pm,2),max_difference_arcsec=round(t_['diff_max']*pm,2)) for t_ in to],
        flux_modulation=dict(amplitude_at_wave_period=round(fm,3),typical_amplitude_0p5_to_2_periods=round(fb,3),expected_if_along_track_motion_equalled_offset=round(2*np.pi*A0*pm/(P0*am),3),implied_along_track_amplitude_arcsec=round(fm*P0*am/(2*np.pi),1)))
    jdump(R,WORK+f'report_{key}.json');figure(key,z,s,sa,off,err*pe,oc,M@tr,Xc,n2,t,w0,st,by,si,bt,pm,am,R)
    print(key,json.dumps(dict(wave=R['wave'],c1=R['control1_straight'],c3=R['control3_pixel_grid'],colour=R['colour_check'],fluxmod=R['flux_modulation'],err=R['off_error_budget_px'],chi=[R['model']['chi2_free_centreline'],R['model']['chi2_unbent_centreline'],R['model']['n_pixels_x_channels']]),indent=0,default=str))

def figure(key,z,s,sa,off,err,oc,trend,Xc,n2,t,w0,st,by,si,bt,pm,am,R):
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Helvetica Neue','Arial','DejaVu Sans'],'font.size':9,'axes.edgecolor':'#c8c8c8','axes.linewidth':0.8,'xtick.color':'#666666','ytick.color':'#666666','axes.labelcolor':'#666666','text.color':'#191919','axes.titlecolor':'#191919','axes.titlesize':10,'axes.titlelocation':'left'})
    RGB=('#e34948','#008300','#2a78d6');div=LinearSegmentedColormap.from_list('d',['#0f4a96','#519ced','#efefef','#ec6a6b','#9b1c1d'])
    fig=plt.figure(figsize=(13,13),dpi=150);gs=fig.add_gridspec(4,1,hspace=0.36,left=0.065,right=0.985,top=0.94,bottom=0.605);g2=fig.add_gridspec(2,2,height_ratios=[1,1.1],hspace=0.34,wspace=0.16,left=0.065,right=0.985,top=0.535,bottom=0.045)
    A,B=z['A'],z['B'];img=z['img'];o=z['origin'];X0=Xc+((A+s[0]*(B-A)/np.hypot(*(B-A))-Xc)@t)*t
    lo,hi=-20,s[-1]-s[0]+20;h=CFG[key]['half']-1.5;aa,bb=np.meshgrid(np.arange(lo,hi,0.33),np.arange(-h,h+.01,0.2));x=X0[0]+aa*t[0]+bb*n2[0]-o[0];y=X0[1]+aa*t[1]+bb*n2[1]-o[1]
    xi=np.clip(np.round(x).astype(int),0,img.shape[2]-1);yi=np.clip(np.round(y).astype(int),0,img.shape[1]-1);cut=lambda im:im[yi,xi]
    ex=[lo*am,hi*am,-h*pm,h*pm];good=cut(img[2])==1;D,Mo,Rs=[cut(img[i]) for i in (0,1,3)];mx=np.nanpercentile(Mo,99.5)
    names=dict([('6194','IMG_6194 (24 mm, 8 s)'),('4861','IMG_4861 (24 mm, 8 s, left edge)'),('1dx','_44P8490-2 (85 mm, 6 s)'),('spiral','spiral_meteor (web crop, 85 mm scale)')])
    P=[(D,'Data: sky-subtracted R+G+B, linear light; masked stars blank','gray',-0.12*mx,mx),(Mo,'Model: smooth centreline and light curve, pixel by pixel','gray',-0.12*mx,mx),(D-Mo,'Residual, data minus model (colour range is 1/3 of the grey range)',div,-mx/3,mx/3),(Rs,'Residual if the centreline is not allowed to bend, same colours',div,-mx/3,mx/3)]
    for i,(v,tt,cm,v0,v1) in enumerate(P):
        ax=fig.add_subplot(gs[i,0]);v=np.where(good,v,np.nan);ax.imshow(v,origin='lower',extent=ex,aspect='auto',cmap=cm,vmin=v0,vmax=v1,interpolation='nearest');ax.set_title(tt);ax.set_ylabel('offset (")')
        if i<3: ax.set_xticklabels([])
        else: ax.set_xlabel('distance along the streak in the direction of flight (arcsec)')
        ax.tick_params(length=2)
    ax=fig.add_subplot(g2[0,:]);ax.axhline(0,color='#c8c8c8',lw=0.8);ax.fill_between(sa,off-err,off+err,color='#191919',alpha=0.15,lw=0)
    ax.plot(sa,off,color='#191919',lw=2,label='all channels, band = 1 sigma');
    for j,ls in zip(range(3),((0,(5,1.5)),(0,(1.5,1)),'-')): ax.plot(sa,oc[j],color=RGB[j],lw=1.1,ls=ls,label='RGB'[j]+' alone')
    fit=w0;ph=2*np.pi*s/w0['P']+w0['phase'];ax.set_title('Ridge offset after removing a quadratic: rms %.1f", strongest period %.0f" (%.1f px), amplitude %.1f" (%.2f px)'%(R['wave']['rms_arcsec'],R['wave']['period_arcsec'],w0['P'],R['wave']['amplitude_arcsec'],w0['A']))
    ax.set_xlim(ex[0],ex[1]);ax.set_xlabel('distance along the streak (arcsec)');ax.set_ylabel('offset (")');ax.grid(color='#e8e8e8',lw=0.7);ax.legend(ncol=4,frameon=False,loc='upper left',fontsize=8.5);yl=1.55*np.nanmax(abs(off));ax.set_ylim(-yl,yl)
    ax=fig.add_subplot(g2[1,0]);f=1/w0['periods'];S=np.array([r['spec'] for r in st])*pm;sb=np.array([r['spec'] for r in by if r['amp']==0])*pm
    ax.fill_between(f,0,np.percentile(S,95,axis=0),color='#9c9c9c',alpha=0.35,lw=0,label='straight streaks in the real sky, 95 %');ax.plot(f,S.max(0),color='#9c9c9c',lw=1,label='same, maximum of %d'%len(st));ax.plot(1/np.array(by[0]['periods']),sb.max(0),color='#f47230',lw=1.4,label='straight, synthetic camera, maximum of %d'%len(sb));ax.plot(f,w0['spec']*pm,color='#191919',lw=2,label='real streak')
    top=w0['spec'].max()*pm*1.85;ax.set_ylim(0,top);ax.set_xlim(f.min(),0.125)
    for v,nm,ls in ((bt['bayer'],'colour-mosaic beat',(0,(6,4))),(bt['pixel'],'pixel beat',(0,(1.5,2.5)))):
        if f.min()*0.9<1/v<0.125: ax.axvline(1/v,color='#666666',lw=1.2,ls=ls,label='%s, %.0f px'%(nm,v),zorder=1)
    ax.set_title('Amplitude spectrum of the offset');ax.set_xlabel('spatial frequency (cycles per px along the streak)');ax.set_ylabel('amplitude (")');ax.grid(color='#e8e8e8',lw=0.7);ax.legend(frameon=True,facecolor='white',edgecolor='none',framealpha=1,fontsize=8,loc='upper right')
    ax=fig.add_subplot(g2[1,1]);x=np.array([r['A_in_fit'] for r in si['runs']])*pm;y=np.array([r['A_rec'] for r in si['runs']])*pm;mm=max(x.max(),y.max())*1.12;ax.plot([0,mm],[0,mm],color='#666666',lw=1.2,ls=(0,(6,4)));ax.plot(x,y,'o',ms=5,mfc='#9dc8f7',mec='none',label='single trials')
    fs=np.array([r['f'] for r in si['runs']]);q=[(x[fs==f].mean(),y[fs==f].mean(),y[fs==f].std(ddof=1)) for f in np.unique(fs)];ax.errorbar([v[0] for v in q],[v[1] for v in q],[v[2] for v in q],fmt='o',ms=8,mfc='#2370cd',mec='white',mew=1.5,ecolor='#2370cd',elinewidth=1.5,capsize=0,label='mean and scatter',zorder=5);ax.legend(frameon=False,fontsize=8.5,loc='lower right')
    ax.axhline(R['wave']['amplitude_arcsec'],color='#191919',lw=1.2,ls=(0,(6,4)));ax.text(mm*0.02,R['wave']['amplitude_arcsec']+mm*0.02,'real streak',fontsize=8.5,color='#666666');ax.text(mm*0.80,mm*0.90,'recovered = injected',fontsize=8.5,color='#666666',ha='right',va='bottom')
    ax.set_xlim(0,mm);ax.set_ylim(0,mm);ax.set_title('Recovery of injected sinusoids at the measured period');ax.set_xlabel('injected amplitude (")');ax.set_ylabel('recovered amplitude (")');ax.grid(color='#e8e8e8',lw=0.7)
    fig.suptitle('Ridge method B, '+names[key],x=0.065,ha='left',fontsize=13,fontweight='bold');fig.savefig(OUT+f'ridge_B_{key}.png');plt.close(fig)

def verdict(k,R):
    w,c1,c3,o=R['wave'],R['control1_straight'],R['control3_pixel_grid'],R['offpeak_noise_check'];cam=max([q['peak_amp_max_arcsec'] for q in c3['other_processing_chains']]+[c3['synthetic_camera_edge_directed']['peak_amp_max_arcsec'],c3['synthetic_camera_bilinear']['peak_amp_max_arcsec']]);cw=max([q['amp_at_wave_period_max_arcsec'] for q in c3['other_processing_chains']]+[c3['synthetic_camera_edge_directed']['amp_at_wave_period_max_arcsec'],c3['synthetic_camera_bilinear']['amp_at_wave_period_max_arcsec']])
    t='amplitude %.1f +- %.1f arcsec at %.0f arcsec (%.1f px); largest false peak in %d straight streaks %.1f arcsec (ratio %.1f, none reached the real one); largest false peak in nine synthetic cameras %.1f arcsec, at the wave period %.1f arcsec'%(w['amplitude_arcsec'],w['amplitude_err_arcsec'],w['period_arcsec'],w['period_px'],c1['n'],c1['false_peak_max_arcsec'],c1['real_over_max_false'],cam,cw)
    h={'6194':'Significant. ','4861':'Significant, but the weakest case. ','1dx':'Significant beyond doubt. ','spiral':'Significant beyond doubt. '}[k]
    e={'6194':'. Colour-mosaic aliasing does occur in this undersampled image, but at %.0f px, coloured, and %.1f to %.1f times too small in the two basic cameras.'%(c3['beat_bayer_px'],w['amplitude_arcsec']/c3['synthetic_camera_bilinear']['peak_amp_mean_arcsec'],w['amplitude_arcsec']/c3['synthetic_camera_edge_directed']['peak_amp_mean_arcsec']),
       '4861':'. Counting all other power in the real spectrum as noise gives a false-alarm probability of %.0e. The rms alone is less convincing (%d of %d straight streaks reach it). The period equals, within the resolution, the third harmonic of the colour-mosaic beat (%.1f px), which the synthetic cameras do not excite.'%(o['false_alarm_probability'],c1['n_false_rms_ge_real'],c1['n'],c3['beat_bayer_px']/3),'1dx':'.','spiral':'.'}[k]
    return h+t[0].upper()+t[1:]+e
def cmd_summary():
    R={k:json.load(open(WORK+f'report_{k}.json')) for k in CFG}
    for k in R: R[k]=dict(verdict=verdict(k,R[k]),**R[k])
    out=dict(method='B: global forward model (cubic-spline centreline, knots 4 px, times smooth light curve, circular Gaussian core of slowly varying width plus halo and wing terms, integrated over square pixels, fitted to R, G, B pixels together by regularised least squares)',
        conventions=dict(pixels='full frame, 0-based, x right, y down',s='distance along the fitted straight axis from the end nearer the Geminid radiant, arcsec on the sky',off='perpendicular offset, positive along n = (-u_y, u_x); this points to decreasing azimuth in all four images',off_err='1 sigma: scatter of the same code on straight streaks injected in the real sky, scaled to the local formal error, plus tone-curve scatter, plus (6194 only) the colour-mosaic alias; neighbouring rows are correlated over about 5 px',
            off_RGB='same axis and same quadratic removed as for off_arcsec, so constant colour shifts remain; NaN where the calibrated error exceeds 0.5 px or the channel flux is below 3 sigma',flux='sum over R, G, B of the cross-track integral of the light, in units of (linearised sRGB full scale) x px, per px along the streak',sigma_px='flux-weighted mean width of the Gaussian core before pixel integration',rows='1 px steps along the axis; the ridge is a spline with 4 px knots, so rows are not independent'),
        tone_curve='pixel values were linearised with the inverse sRGB curve only; the camera or Lightroom contrast curve is not undone. See sensitivity for other curves.',images=R)
    jdump_pretty(out,OUT+'ridge_B_summary.json');print('written',OUT+'ridge_B_summary.json')
def jdump_pretty(o,f): json.dump(o,open(f,'w'),indent=1)

# Gaia DR3 stars at epoch 2013.95 mapped to full-frame pixels with the local astrometry: 'x,y,G' (deeper within 16 px of the real streak)
STARS={k:[tuple(map(float,t.split(','))) for t in v.split()] for k,v in {
 '6194':'''4192.9,1055.8,7.5 3785.0,864.5,8.9 3900.6,859.1,8.4 3931.7,1194.5,8.2 3853.8,1128.4,8.7 3859.8,1221.6,7.2 3707.4,812.7,9.5 3938.7,881.5,9.0 4057.1,1190.9,9.6 3937.7,1079.2,7.6
3590.6,1090.4,7.2 4053.6,1052.6,9.6 4033.1,1062.6,8.5 4152.4,990.0,8.7 3938.4,1111.7,9.6 3727.7,971.4,7.8 3995.0,1152.3,8.9 3998.8,1149.5,8.5 4140.0,921.5,9.6 3969.3,833.0,9.5
3742.8,1221.9,6.7 3808.1,963.5,9.5 3877.7,1024.8,9.9 3580.1,978.3,8.7 3566.5,1212.0,8.4 3786.7,954.1,8.8 3942.1,1030.7,9.4 3671.4,1092.7,8.3 4048.9,1106.1,8.5 3643.4,871.5,9.0
3816.9,1069.2,9.2 3619.5,851.4,9.5 3721.3,984.1,9.5 4161.2,1164.6,8.4 3861.1,1206.0,9.3 4114.6,970.7,8.8 4015.0,1148.1,7.4 3754.9,1089.5,8.2 3781.2,826.3,7.3 3989.2,1160.5,7.7
3732.1,1188.1,9.4 4149.4,1021.4,8.9 3861.2,1161.6,8.3 4192.7,1016.7,9.8 3613.3,919.4,8.0 4170.0,1117.5,8.0 4079.3,1010.5,9.3 4130.3,987.6,6.9 3844.1,1120.3,9.1 3688.3,1216.1,4.9
3914.0,1006.6,9.8 3974.3,932.6,7.0 3822.3,960.8,9.6 3698.7,1011.4,9.4 3599.8,1038.1,10.1 3660.0,816.2,9.3 4044.9,1190.6,9.3 4105.7,1003.2,9.1 4041.1,944.9,8.8 4014.8,896.0,8.6
3780.4,1217.5,5.2 3852.0,1146.9,9.0 3625.2,1171.9,8.0 3974.8,1000.9,10.0 3923.8,1012.4,10.0 3875.1,1025.2,9.9 3952.8,968.8,7.3 3852.1,989.5,9.1 3964.1,826.7,8.9 3872.7,880.4,9.6
3617.1,1042.7,8.6 4168.0,947.1,6.6 4083.9,1077.5,8.2 3969.7,986.5,9.5 3842.5,1016.6,8.9 4080.9,980.5,9.0 4188.6,815.2,9.2 3656.5,987.6,7.8 3717.4,953.7,9.5 3881.8,1087.9,8.3 4195.1,927.2,6.9
3996.2,943.5,7.1 3616.0,963.0,9.5 3771.3,1031.5,10.0 3968.7,865.1,9.2 4032.7,1027.5,9.2 4068.8,816.0,9.4 3882.9,1059.7,6.8 3785.6,1154.7,8.5 3772.2,1106.4,8.9 3581.4,1203.8,9.2
3713.7,1160.4,9.4 3679.3,1023.0,10.0 3677.6,877.4,7.3 3663.8,821.1,6.4 4179.2,1157.7,6.8 4018.5,1156.4,9.4 3989.9,1093.8,9.5 4181.4,978.9,9.1 4119.0,908.0,3.7 4185.5,816.6,6.3
4067.1,856.9,9.5 3884.2,1178.3,6.7 3930.8,1065.9,9.5 3719.8,1144.2,9.1 3635.0,1148.4,9.6 3616.1,1131.7,9.2 3637.5,1081.1,8.9 3997.4,959.7,9.2 3990.2,951.4,8.1 3802.1,1021.8,9.6
3790.1,1050.1,8.6 3782.6,1039.2,9.5 3757.7,1030.7,8.9 3759.0,978.0,7.3 3968.3,815.3,8.1 3719.2,1016.5,8.5 3657.0,996.1,9.3 3589.4,1007.9,7.8 3714.5,922.4,9.1 4188.5,1147.7,9.0
4140.0,1189.4,8.4 4177.8,1140.0,9.5 4156.2,1115.6,9.6 4107.8,1079.6,8.0 4154.4,1008.1,9.6 4162.9,986.1,8.5 4136.2,971.8,6.8 4096.9,1000.5,4.0 4096.9,961.7,8.5 4127.6,893.0,4.5
4080.4,908.5,9.2 3937.2,1095.3,9.5 3792.4,1069.8,9.6 3770.6,1076.8,9.2 3634.9,1215.7,8.6 3699.1,1097.4,8.9 3880.1,917.2,8.7 3914.6,881.2,9.5 3719.8,1034.2,9.7 3662.0,1057.4,6.9
3566.9,1017.5,9.9 3598.9,1001.7,9.5 3724.5,898.7,8.7 3631.4,895.1,9.4 4083.3,1194.8,9.5 3960.1,1010.5,9.7 3822.0,1043.6,8.7 3686.3,816.5,9.0 4055.2,1050.4,6.5 3698.7,836.1,9.5
3709.7,1217.2,9.0 3570.5,1206.7,9.0 3896.5,912.4,9.0 3904.4,822.0,9.4 3627.1,1076.2,9.0 3743.8,1038.7,8.3 3834.0,812.3,8.0 3832.6,1166.4,9.5 3860.5,1027.7,8.8 4031.0,1115.1,4.6
4004.4,999.2,9.1 4155.7,1127.8,8.9 4191.9,1000.7,10.1 3685.0,1175.0,6.5 3683.7,992.2,9.2 3752.5,1194.3,8.4 3843.5,1131.8,8.4 3696.4,1205.7,6.6 3812.7,867.7,9.6 3941.7,942.1,9.2
3574.0,856.4,9.3 4108.0,1059.0,9.1 4129.0,1089.1,9.2 3757.3,1189.0,9.5 4080.7,846.5,8.8 4029.3,862.6,9.2 4122.8,1003.2,9.8 3817.1,1124.7,9.3 3778.3,882.4,9.6 3870.2,1169.2,8.8
3966.5,815.4,9.6 3595.2,1197.9,9.3 3676.2,944.0,9.2 3699.1,1097.5,9.3 4038.7,1112.7,9.2 3954.7,1215.7,8.8 3882.5,1219.2,6.8 3902.8,1076.6,9.4 3741.9,1150.4,9.5 3773.4,1070.3,8.7
3565.7,1159.2,9.5 3917.8,948.5,8.1 3884.4,885.6,9.6 3870.2,877.5,9.3 3858.9,829.2,9.4 3698.7,1033.0,8.6 3617.7,1048.3,8.6 3713.3,952.5,9.3 3643.2,879.9,8.8 3593.0,925.0,9.0 3587.5,818.8,9.1
4060.2,1157.7,9.6 4046.1,1161.4,6.6 4011.6,1173.0,8.6 4196.6,990.4,10.1 4045.9,918.3,9.3 3882.1,1071.2,8.2 3805.8,1156.5,9.2 3961.7,934.8,7.2 3943.2,937.3,9.1 3900.4,962.5,9.3
3814.2,948.1,8.6 3900.6,859.1,9.0 3879.9,856.0,7.7 3815.1,879.1,9.2 3857.5,826.5,8.9 3716.2,1037.6,8.8 3637.9,1028.6,9.1 3639.2,975.7,8.1 3577.2,1033.5,9.6 3697.1,920.0,8.1 4193.7,889.3,8.7
3765.3,970.6,8.9 4124.7,902.6,9.2 4145.7,1037.2,8.2 4200.0,1043.9,8.4 3742.3,938.7,8.4 4043.6,910.4,9.1 3731.8,889.4,9.4 3892.1,995.6,7.1 3666.3,1084.9,8.2 4196.9,963.0,6.8 3550.7,815.7,8.6
3843.6,1035.8,9.1 3678.6,904.0,9.0 4044.1,1156.6,9.3 4012.4,862.0,8.3 4054.9,1050.4,7.9 4145.7,990.0,8.5 3932.2,988.6,8.5 3980.6,1200.4,8.5 3977.5,1181.1,9.4 4013.6,1104.4,9.3
4027.3,1034.3,8.0 3953.2,1202.0,7.5 3966.8,1180.4,9.0 3840.9,1162.8,9.2 3788.6,1115.9,9.3 3839.2,1061.6,9.3 3675.4,1202.0,9.0 3972.5,972.8,9.6 3890.2,1013.4,9.3 3845.2,1001.6,10.1
3791.6,1040.5,9.6 3767.1,1011.4,8.3 3772.4,973.1,9.3 3951.0,866.7,9.4 3815.0,883.8,8.8 3867.2,812.7,8.8 3551.7,817.4,9.5 4046.4,1108.5,9.2 4180.6,994.5,10.1 4177.0,910.8,7.9
4049.2,1008.6,9.6 4019.8,997.3,10.1 4067.5,909.1,8.2 4038.7,902.2,7.3 4039.3,859.6,9.6 4090.4,798.7,8.8 3927.1,1090.0,9.2 3943.5,1054.0,7.5 3865.9,1074.0,9.2 3765.8,1147.9,8.3
3650.4,1106.5,9.4 3616.1,1073.9,9.6 3867.6,1023.3,7.2 3850.4,1035.3,9.5 3906.0,833.9,9.0 3789.3,814.0,8.5 3675.9,1028.3,9.6 3633.4,1023.7,9.4 3647.2,943.1,8.9 4038.0,1017.6,9.5
3711.9,1223.8,9.0 3834.5,1166.6,8.7 3741.9,1150.5,8.5 3578.6,1147.7,9.6 3999.2,971.7,9.6 3895.1,933.0,9.3 3878.8,922.8,8.4 3923.3,889.0,6.4 3801.1,903.4,7.6 3747.2,881.8,9.0 3552.1,823.3,9.4
3907.3,1198.2,9.6 3798.1,1094.8,9.5 3754.8,958.6,9.6 3843.6,1131.8,4.2 3936.2,1132.3,8.7 3802.9,1102.1,9.4 3589.2,1064.0,9.2 3956.5,966.5,9.0 4031.6,1201.8,9.6 4164.4,1059.8,6.9
4055.5,1073.0,9.4 3990.3,1091.5,9.5 4112.6,953.2,7.6 4162.1,799.0,9.6 3844.1,1218.4,6.4 3874.8,1195.5,8.6 3620.5,1118.1,9.6 3959.4,913.3,9.3 3877.0,979.9,9.3 3811.1,998.4,8.9
3833.3,976.2,8.6 3979.1,876.8,9.3 3953.8,896.4,9.0 3842.1,895.9,8.9 3720.9,1055.0,8.7 3728.3,838.9,8.4 4186.0,1088.6,9.4 4062.3,1047.7,9.4 4104.9,996.7,8.4 4118.0,917.2,8.9 4127.2,875.6,9.4
4142.3,856.0,9.5 3895.2,1187.3,9.4 3747.2,1207.2,9.2 3915.8,1137.8,9.1 3823.0,1174.5,9.6 3954.0,892.5,8.4 3807.8,843.9,9.3 3717.8,1010.9,9.7 4036.8,1157.7,8.0 3990.5,1088.4,8.2
4180.6,994.3,10.0 4123.7,890.2,8.9 3955.8,1135.3,9.6 3941.5,1077.5,8.7 3963.0,1038.0,8.6 3610.3,1186.2,9.4 3985.7,1024.6,8.6 3914.0,922.1,9.5 3993.7,799.0,7.8 3828.7,888.4,8.6
3803.5,919.7,9.6 3753.3,875.8,7.9 3627.6,1012.8,8.3 3735.8,890.0,8.1 3702.9,854.1,8.4 3626.5,832.0,6.8 4035.1,947.8,9.1 4054.5,897.8,7.7 4102.0,821.4,9.6 3767.1,1120.7,9.2 3809.2,1107.2,7.6
3771.2,1087.4,9.6 3712.5,1132.8,9.4 3661.0,1074.1,8.7 3879.6,970.8,9.0 3778.8,950.7,9.4 3710.5,996.8,9.5 3709.3,961.1,8.8 3569.9,969.0,7.2 3741.0,923.7,9.3 3700.4,827.7,9.4 4184.0,936.0,9.0
4064.7,926.8,7.5 4183.6,862.5,9.3 3900.5,1209.4,8.6 3956.4,1103.2,9.1 3808.2,1175.2,8.7 3696.8,1159.7,9.3 3996.4,995.9,10.1 3920.6,989.3,8.0 3968.2,949.8,8.2 3787.9,1037.8,6.9
3861.8,948.1,8.6 3978.1,839.8,9.1 3759.7,891.0,9.6 3827.8,830.0,8.9 3599.9,837.0,9.0 3583.0,833.5,8.0 4180.0,1013.6,9.0 3915.3,1222.1,8.8 3634.7,1208.2,8.6 3693.9,1186.9,9.2 3875.7,988.8,9.0
3983.0,820.0,6.9 3816.0,835.6,8.7 3698.9,993.6,7.8 3740.9,811.5,9.2 4107.6,1169.1,8.9 4073.4,1172.2,9.1 4177.9,941.7,9.2 4077.9,896.1,7.8 4157.7,820.4,9.4 4033.4,819.6,9.2 3955.1,1074.3,8.2
3767.0,1120.7,9.2 3801.7,1093.1,7.7 3689.6,1097.8,9.1 3709.6,1089.2,7.5 3651.0,1097.4,7.8 3576.7,1145.3,9.3 3558.8,1083.1,8.8 3973.8,925.7,9.2 3931.9,968.8,9.0 3826.1,1019.0,9.4
3774.0,1014.2,9.4 3835.2,978.1,8.0 3941.9,809.0,9.1 3673.7,1058.3,9.6 3674.1,1018.9,8.6 3646.2,1027.9,9.5 3612.2,955.3,8.2 3665.9,922.7,7.1 3689.5,866.5,9.5 3574.0,856.4,9.6
4102.0,1092.3,5.5 4178.4,962.3,8.3 4049.5,933.6,9.6 4067.0,927.7,9.6 4188.4,792.1,8.8 3917.1,1221.5,8.8 3865.2,1052.2,9.1 3930.6,1010.4,8.5 3851.8,1023.3,9.7 3810.6,962.9,9.1
3877.9,916.0,9.3 3979.1,827.0,9.5 3775.1,868.0,8.4 3729.4,906.1,8.5 4062.3,1190.4,8.2 4163.4,993.0,8.1 4120.7,895.3,8.8 4189.7,821.6,9.4 3953.1,1201.9,5.9 3950.7,1155.9,9.2 3750.3,1087.1,7.5
3607.8,1118.9,6.9 3570.1,1115.3,8.0 3944.3,990.9,9.2 3957.6,964.7,8.9 3910.8,835.0,8.8 3816.0,888.0,9.3 3836.4,827.8,9.6 3607.2,1057.7,8.5 3581.9,1066.4,8.5 3666.8,905.5,7.9 3680.7,884.8,9.1
3583.6,939.6,9.2 3722.6,1218.7,9.1 3973.9,932.8,6.6 3993.5,878.3,9.0 4145.6,799.8,8.0 3934.4,889.7,9.1 3656.1,1122.6,9.5 3789.0,868.7,7.6 3582.4,1027.3,9.9 4071.2,1158.8,8.1
3789.9,1122.6,9.1 4132.1,1091.8,9.4 3647.1,1111.0,9.2 3765.3,975.9,9.3 3732.8,1008.4,9.3 3939.0,1104.6,8.9 4002.3,1165.2,7.2 3628.2,996.1,9.6 3594.6,1138.6,6.3 3615.6,1085.7,8.6
3879.5,1027.3,9.8 3666.0,1149.2,8.4 4176.2,1080.1,8.6 3982.9,1151.0,8.7 4105.0,1046.2,8.8 4117.7,995.4,9.5 4104.9,996.7,8.3 4013.4,1005.1,9.8 3951.6,1171.8,8.8 3720.2,1189.5,9.4
3973.4,1146.2,8.8 3817.0,1120.8,9.5 3626.8,1213.8,8.6 3974.4,1019.1,9.2 3960.1,1010.6,9.6 3995.1,981.6,8.7 3738.1,989.6,7.2 3960.3,830.1,8.2 3713.3,1038.3,5.0 3663.4,923.1,6.9
3665.9,833.6,8.6 3588.2,825.7,9.6 4190.4,1101.2,9.1 4038.8,1058.7,9.5 4135.3,960.6,7.9 4118.9,1046.1,9.5 4153.4,936.8,8.6 3885.3,1050.4,9.5 3687.7,1215.9,7.2 3604.2,1100.3,9.2
3582.9,923.0,7.9 3686.5,1050.4,8.5 3835.8,961.7,9.2 3834.8,852.4,9.2 4037.7,1013.6,8.5 4089.9,871.2,8.7 3943.6,1187.0,9.5 3747.0,944.6,8.7''',
 '4861':'''107.2,1768.5,5.5 267.9,1799.5,8.3 163.2,1580.1,9.4 182.0,1505.8,9.9 61.0,1858.6,6.3 -3.4,1572.1,8.3 180.1,1916.3,8.6 91.5,1804.9,8.7 160.4,1918.9,9.4 127.9,1548.1,9.4 170.3,1685.4,7.8
66.0,1804.1,8.9 347.4,1658.3,9.1 294.5,1635.9,9.2 103.1,1587.6,6.7 313.1,1715.8,8.0 282.7,1788.8,8.7 80.7,1408.4,8.8 248.9,1526.6,7.5 204.7,1656.2,7.7 270.6,1740.3,7.7 270.1,1710.6,8.9
211.8,1888.1,9.2 249.9,1834.3,9.4 69.2,1670.8,9.7 129.4,1552.2,4.6 287.4,1723.0,6.3 301.0,1702.5,9.2 98.3,1834.2,9.3 224.3,1847.9,7.7 152.0,1673.3,9.2 99.3,1902.6,9.3 119.6,1480.1,8.3
196.9,1603.9,8.7 47.4,1760.7,8.9 328.6,1613.3,7.3 208.0,1621.5,7.5 299.6,1634.2,8.6 128.3,1663.5,9.3 196.9,1821.9,9.4 107.3,1801.6,9.4 103.0,1587.5,7.4 128.7,1539.9,7.9 104.2,1814.8,8.7
92.0,1740.4,8.8 232.9,1873.1,9.0 339.6,1582.7,9.2 188.9,1732.7,7.4 21.6,1525.4,8.5 238.6,1566.1,9.2 72.2,1567.7,9.2 123.8,1556.0,9.4 45.1,1617.0,6.7 71.8,1889.5,8.8 134.4,1514.6,8.9
367.4,1598.2,9.0 228.9,1751.8,9.3 62.1,1650.7,8.1 58.1,1707.9,9.3 223.4,1697.2,9.4 31.3,1737.1,8.3 260.1,1829.4,8.7 181.1,1523.3,8.8 302.5,1606.6,9.1 90.3,1602.6,9.2 303.7,1697.8,9.2
269.5,1807.2,9.3 199.0,1942.5,9.4 164.0,1709.5,8.6 321.8,1712.8,9.4 133.1,1548.0,9.7 116.4,1429.0,6.8 87.9,1641.0,7.8 122.9,1555.1,8.9 284.6,1768.6,8.9 152.9,1682.8,9.0 181.9,1912.5,9.3
114.0,1616.5,9.9 118.9,1758.5,6.9 282.3,1750.2,8.3 148.2,1586.3,8.5 204.7,1656.2,7.9 1.6,1533.3,9.0 243.5,1797.3,9.1 154.1,1572.5,9.1 187.9,1802.7,8.7 48.3,1462.9,8.7 95.9,1743.1,6.0
335.9,1715.3,8.7 51.3,1584.1,9.0 55.3,1601.0,9.1 218.3,1686.2,9.3 64.3,1661.3,9.8 145.0,1747.4,8.0 174.1,1469.1,8.3 286.6,1742.5,8.5 196.4,1703.5,8.8 64.9,1664.3,9.3 270.1,1782.8,6.9
37.0,1656.1,7.7 68.6,1536.1,8.8 241.4,1828.4,8.9 33.1,1439.0,9.4 286.1,1733.6,7.7 116.1,1575.5,8.1 83.1,1484.8,8.4 260.6,1815.4,8.4 194.6,1797.6,8.7 -0.0,1543.4,9.4 287.9,1695.8,5.6
77.8,1757.0,8.8 117.0,1686.8,8.9 177.1,1816.0,9.4 73.1,1526.6,8.0 208.0,1522.1,9.0 52.3,1582.2,9.1 369.7,1598.3,9.2 86.4,1644.0,9.2 83.9,1850.9,9.1 270.4,1805.5,9.3 22.9,1694.2,9.4
280.4,1678.5,8.5 93.8,1742.7,9.2 64.5,1705.5,9.2 269.7,1775.4,9.3 108.2,1804.7,9.4 158.3,1806.4,7.0 42.9,1645.8,9.1 141.6,1824.5,9.4 118.5,1856.9,9.1''',
 '1dx':'''3351.4,899.4,9.9 3494.5,707.1,11.0 3411.2,759.5,10.7 3472.6,1580.2,11.0 3227.6,1503.0,9.3 3309.6,1378.3,9.9 3243.8,1332.1,10.9 3439.5,927.6,9.5 3159.3,1008.8,11.0 3170.0,1500.5,10.4
3408.1,821.2,9.2 3296.5,835.1,8.6 3496.8,1325.4,9.6 3460.8,1239.2,10.9 3458.1,882.8,9.4 3307.8,914.3,10.8 3105.9,1326.1,10.5 3154.0,882.5,8.4 3230.2,1408.9,9.0 3316.9,1290.8,11.0
3114.7,1139.6,9.7 3276.5,718.5,10.5 3130.8,936.6,10.0 3371.2,1020.4,10.5 3230.9,1570.5,9.9 3357.2,1169.3,10.6 3328.4,1143.9,11.0 3091.7,1176.6,10.9 3307.4,1574.9,10.1 3360.6,934.9,9.2
3445.0,853.7,11.0 3240.1,1509.8,10.9 3416.6,1275.7,8.3 3356.9,1104.0,9.2 3349.2,1233.7,10.2 3375.6,1465.2,10.9 3308.0,1169.0,10.3 3485.7,1492.7,8.1 3485.3,1268.3,9.4 3276.3,1400.9,10.6
3176.3,1358.0,9.7 3156.4,959.3,8.7 3385.5,766.3,10.8 3189.9,883.8,10.5 3167.4,1375.5,8.2 3341.6,1439.1,9.6 3497.8,1488.8,10.6 3431.9,1108.2,9.0 3302.0,1118.8,11.3 3477.6,1082.4,9.7
3248.1,1377.6,11.0 3107.9,1161.5,10.1 3327.4,826.1,10.0 3320.2,694.2,10.2 3312.1,735.7,10.9 3393.5,1132.1,10.8 3424.1,1245.1,10.9 3320.7,853.1,10.7 3170.2,914.6,9.8 3399.3,925.5,10.5
3273.5,1359.3,9.1 3493.9,888.3,9.0 3490.6,740.5,8.8 3431.1,1380.5,10.0 3316.5,1260.8,8.4 3179.8,1356.1,9.7 3320.9,1122.4,9.0 3165.3,959.7,8.9 3481.6,904.8,10.1 3384.1,1582.7,10.3
3474.7,1019.6,8.2 3253.4,1495.1,10.0 3313.1,1154.7,9.3 3486.5,1427.3,10.5 3487.7,1351.4,9.5 3216.9,827.6,11.0 3222.0,1437.1,8.5 3350.1,1044.5,10.9 3123.3,1213.8,10.3 3393.3,1580.3,9.9
3206.1,1568.4,8.7 3334.3,1319.3,8.0 3473.2,1257.0,10.5 3406.2,1263.0,8.8 3405.3,1100.4,8.6 3285.2,926.0,10.3 3122.0,1563.5,10.7 3120.7,1228.4,10.4 3147.5,1180.9,10.3 3429.0,1535.8,11.0
3417.0,1399.7,10.8 3318.4,1038.7,10.6 3473.9,1302.6,11.0 3306.8,1337.3,10.9 3230.8,1357.3,10.6 3258.2,1266.2,9.9 3250.0,835.5,11.0 3243.4,1164.9,10.8 3464.5,880.7,7.6 3459.9,1315.6,9.8
3349.0,1288.3,10.9 3448.8,1053.3,10.0 3240.6,1003.2,9.1 3113.2,1462.6,9.5 3130.7,1251.7,10.0 3149.5,730.2,10.4 3275.2,1415.3,10.1 3155.4,990.5,10.9 3178.8,824.3,10.5 3277.9,715.4,8.9
3114.6,902.2,10.2 3245.5,945.8,9.6 3396.4,1358.9,10.8 3267.2,820.6,10.1 3332.4,1485.5,8.5 3228.0,1176.3,10.4 3436.9,1571.5,5.1 3301.3,1419.7,10.4 3139.8,1525.2,10.4 3435.0,844.1,9.9
3249.2,1510.5,10.1 3367.9,1425.3,10.8 3222.3,1388.9,9.7 3225.5,1268.4,10.3 3333.7,1087.8,9.4 3268.6,974.6,11.0 3324.8,677.3,8.2 3381.3,1020.8,10.5 3456.7,1374.5,11.0 3369.3,1248.0,9.1
3217.8,1232.2,10.8 3381.7,760.5,9.9 3175.1,890.0,11.0 3427.2,1257.4,10.1 3292.7,1239.0,11.2 3464.1,932.7,10.2 3303.9,1108.0,10.8 3282.8,1427.3,8.5 3096.7,1094.7,10.0 3323.3,1341.8,9.9''',
 'spiral':'''539.4,19.1,10.6 416.0,42.4,8.5 407.5,14.1,11.1 619.3,770.8,11.0 373.5,755.5,10.7 370.0,733.1,9.1 370.1,574.2,11.1 630.9,170.6,9.5 294.3,327.7,11.1 391.5,126.0,9.1 397.5,47.3,9.1
321.4,703.1,9.5 594.9,184.6,8.0 284.9,102.5,8.5 661.7,684.5,10.8 504.6,674.4,9.0 634.5,209.6,10.6 344.9,417.7,10.9 342.1,227.6,10.6 275.8,83.5,11.1 504.2,698.1,9.5 587.1,600.2,9.6
551.3,493.9,8.4 291.5,210.9,10.4 404.3,31.5,11.1 658.6,704.1,10.1 682.8,674.1,8.9 476.3,649.8,10.5 366.8,702.8,9.7 347.5,639.4,11.1 599.2,173.0,11.1 287.6,289.0,10.4 608.4,763.6,11.0
482.3,708.6,11.4 464.8,640.9,7.3 359.5,817.9,8.3 655.4,135.6,10.6 455.6,195.5,10.6 493.9,121.9,10.5 399.3,281.6,10.8 563.5,80.8,10.8 481.7,49.1,10.1 323.6,203.0,9.1 566.3,499.4,10.0
487.6,465.0,11.2 497.4,711.7,11.2 485.5,536.1,10.7 471.3,536.7,10.4 304.3,621.9,11.0 464.2,346.2,10.6 469.4,521.7,10.6 372.9,175.9,9.5 407.1,678.9,10.1 620.2,553.3,11.1 355.7,711.7,8.9
470.2,786.7,10.7 290.9,104.2,10.7 435.4,619.4,7.0 341.8,609.9,10.7 640.9,269.9,8.1 315.8,427.0,8.3 593.8,500.6,10.1 542.4,26.8,8.9 461.5,83.1,7.9 333.1,266.2,10.9 359.7,555.2,11.0
325.0,539.7,11.1 340.3,776.4,9.6 538.8,515.2,11.1 321.3,702.7,8.5 359.5,351.3,9.7 624.9,728.8,11.1 479.8,47.3,10.1 414.8,233.7,10.8 285.7,277.6,7.8 658.1,795.3,10.4 606.6,682.0,10.2
661.6,718.3,8.8 388.5,153.0,10.4 278.2,4.1,10.7 322.4,771.2,10.6 503.0,435.0,9.3 518.7,208.7,11.1 299.4,423.2,8.6 387.1,237.6,9.2 362.1,180.5,10.4 405.5,737.4,11.1 577.5,308.1,8.6
372.9,599.1,10.7 302.2,796.4,10.1 389.2,772.6,9.4 491.3,360.8,10.4 677.5,431.3,10.6 400.0,650.4,10.4 301.8,649.9,9.3 286.2,279.7,6.5 288.5,55.1,10.8 590.3,742.7,9.9 571.8,744.9,8.5
435.6,580.2,8.4 455.7,195.4,9.7 392.1,268.9,10.3 492.5,625.7,11.0 463.1,516.1,9.2 499.6,284.5,10.8 272.5,73.3,8.3 634.2,606.2,9.4 419.8,741.3,9.4 478.2,269.8,10.1 272.1,116.3,11.1
643.5,693.8,9.0 414.6,674.8,9.5 255.0,141.1,9.9 634.6,748.1,10.7 679.0,587.1,10.2 345.5,336.0,11.0 488.4,624.9,11.2 660.4,395.0,9.9 496.3,400.0,11.0 352.7,260.6,8.2 293.7,189.9,10.3
332.2,145.2,11.0 475.7,26.8,10.7 542.1,501.5,8.5 603.6,624.7,11.0 484.8,493.8,11.4 683.4,515.9,10.4 690.1,795.0,11.1 677.0,430.7,6.7 683.8,790.4,10.5 587.2,55.8,10.6 508.6,3.8,9.5
396.5,95.3,7.5 318.2,82.1,9.2 603.5,784.2,9.2 662.4,478.7,10.7 526.6,429.0,9.6 472.1,441.8,11.5 507.4,366.1,10.7 628.9,126.7,10.3 393.6,249.9,10.8 341.8,330.8,9.3 587.9,33.7,10.1
549.3,32.5,10.4 272.6,73.3,9.0 384.4,3.9,9.5 497.4,711.6,9.2 358.6,649.5,9.9 536.9,459.8,8.5 477.3,5.3,8.8 671.8,777.8,11.1 664.5,748.1,9.9 642.2,797.2,8.1 370.5,616.4,10.4 352.1,460.7,10.9
273.3,481.3,9.7 353.8,225.3,10.4 488.4,752.6,11.1 644.9,580.3,11.0 472.4,475.5,11.2 337.6,683.6,10.1 614.5,41.1,7.8 461.4,83.0,7.6 385.7,473.2,7.0 673.0,495.8,10.4 454.2,770.1,10.1
395.3,547.6,9.2 589.7,481.1,10.1 486.0,265.8,10.8 335.7,431.6,11.1 359.1,150.3,9.7''',
}.items()}
if __name__=='__main__':
    os.makedirs(WORK,exist_ok=True);t0=time.time();a=sys.argv[1:];f=dict(fit=cmd_fit,straight=cmd_straight,sine=cmd_sine,bayer=cmd_bayer,tone=cmd_tone,cameras=cmd_cameras,astrometry=cmd_astrometry,report=cmd_report,summary=cmd_summary)[a[0]]
    f(*a[1:]);print('   %s done in %.0f s'%(' '.join(a),time.time()-t0),flush=True)
