"""Confianza real del límite superior de tolerancia (cobertura 0,90, confianza 0,95) por simulación.

Compara tres métodos con muestras de n registros tomadas de un modelo conocido
(la ley ajustada a ejemplos/data_simul.txt):
  normal : teoría lognormal (t de Student no central)
  repo   : bootstrap «convol» de la versión anterior del repositorio (reimplementación vectorizada)
  boot_t : bootstrap-t, el método que usa la app

Uso:  python simulacion_cobertura.py n S  >> resultados.jsonl
      (n = registros por muestra, S = número de muestras simuladas)
Salida (una línea JSON): para cada método [confianza media en la malla, en el centro, en el extremo, margen medio log10].
"""
import numpy as np, scipy.stats as st, scipy.special as sp, sys, json, pathlib
nc,cob=0.95,0.90; B=1000; NP=25
ROOT=pathlib.Path(__file__).resolve().parents[2]
xr=np.loadtxt(ROOT/'ejemplos'/'data_simul.txt',skiprows=1)[:,0]
a0,b0,sig=2.9306,-1.5236,0.2337; zq=st.norm.ppf(cob)
def fitv(X,Y):
    Xm=X.mean(-1,keepdims=True); Ym=Y.mean(-1,keepdims=True); Sxx=((X-Xm)**2).sum(-1)
    b=((X-Xm)*(Y-Ym)).sum(-1)/Sxx; a=Ym[...,0]-b*Xm[...,0]; return a,b
def one(n,rng):
    x=rng.choice(xr,n)
    while np.ptp(x)<0.2: x=rng.choice(xr,n)
    y=a0+b0*x+rng.normal(0,sig,n)
    a,b=fitv(x,y); r=y-a-b*x; s=np.sqrt((r**2).sum()/(n-2)); xm=x.mean(); sxx=((x-xm)**2).sum()
    xg=np.linspace(x.min(),x.max(),NP); yh=a+b*xg; q=a0+b0*xg+zq*sig
    d=np.sqrt(1/n+(xg-xm)**2/sxx)
    tN=yh+sp.nctdtrit(n-2,zq/d,nc)*d*s
    I=rng.integers(0,n,(B,n)); ab,bb=fitv(x[I],y[I])
    sb=np.sqrt(((y[I]-ab[:,None]-bb[:,None]*x[I])**2).sum(1)/(n-2))
    ybg=ab[:,None]+bb[:,None]*xg          # B x NP
    # repo convol (vectorizado, mismo algoritmo): e = ŷ - ŷ_b ; tol: muestras (n, NP) de la convolución
    e=yh[None,:]-ybg
    tR=np.empty(NP)
    for i in range(NP):
        draws=e[rng.integers(0,B,(n,NP)),i]+r[rng.integers(0,n,(n,NP))]
        tR[i]=yh[i]+np.percentile(np.percentile(draws,cob*100,axis=1),nc*100)
    # bootstrap-t
    k=(yh[None,:]+zq*s-ybg)/np.where(sb>0,sb,np.nan)[:,None]
    tT=yh+np.nanquantile(k,nc,axis=0)*s
    out={}
    for nm,t in [('normal',tN),('repo',tR),('boot_t',tT)]:
        out[nm]=(np.mean(q<=t),q[NP//2]<=t[NP//2],q[0]<=t[0],np.mean(t-yh))
    return out
n=int(sys.argv[1]); S=int(sys.argv[2]); rng=np.random.default_rng(n*7+1)
acc={m:[] for m in ['normal','repo','boot_t']}
for _ in range(S):
    o=one(n,rng)
    for m in acc: acc[m].append(o[m])
res={m:np.array(v,float).mean(0).tolist() for m,v in acc.items()}
print(json.dumps({'n':n,'S':S,**res}))
