import asyncio, json, math, re, io, os, sys, time, random
import numpy as np, scipy.stats as st, scipy.special as sp
from playwright.async_api import async_playwright
import pathlib
HERE=pathlib.Path(__file__).resolve().parent
ROOT=HERE.parent.parent                      # raíz del repositorio
URL=(ROOT/'index.html').as_uri()
OUT=HERE/'salida'; OUT.mkdir(exist_ok=True)  # descargas y resultados de las pruebas
# Navegador: el Chromium de Playwright (playwright install chromium) o el que indique la variable CHROME
LAUNCH=dict(args=['--no-sandbox'],**({'executable_path':os.environ['CHROME']} if os.environ.get('CHROME') else {}))
RES=[]; ERRS=[]; _last=[0]
def check(tid,desc,ok,detail=''):
    ok=ok if ok=='warn' else bool(ok)
    if len(ERRS)>_last[0]: print('   >>> nuevos errores JS antes de',tid,desc,ERRS[_last[0]:_last[0]+1]); _last[0]=len(ERRS)
    RES.append((tid,desc,'OK' if ok is True else ('AVISO' if ok=='warn' else 'FALLO'),detail)); print(('OK   ' if ok is True else ('WARN ' if ok=='warn' else 'FAIL ')),tid,desc,'|',detail,flush=True)
SAMPLE=open(ROOT/'ejemplos'/'datos_D_W_PPV.txt',encoding='utf-8').read().strip()
REPO=open(ROOT/'ejemplos'/'data_simul.txt',encoding='utf-8').read().strip()
rows=[list(map(float,l.split('\t'))) for l in SAMPLE.splitlines()[1:]]
Dv=np.array([r[0] for r in rows]);Wv=np.array([r[1] for r in rows]);Pv=np.array([r[2] for r in rows])
def ref_fit(x,y):
    b,a=np.polyfit(x,y,1);n=len(x);r=y-a-b*x;s=math.sqrt((r@r)/(n-2));xm=x.mean();sxx=((x-xm)**2).sum();r2=1-(r@r)/((y-y.mean())**2).sum();return dict(a=a,b=b,s=s,r2=r2,xm=xm,sxx=sxx,n=n,r=r)
def es(v): return float(v.replace('.','').replace(',','.').replace('−','-').split()[0]) if isinstance(v,str) else v
async def S(pg,data,**f):
    await pg.evaluate("([d,f])=>{const o=__ley.getState();o.data=d;Object.assign(o.f,f);o.excl=[];o.TRUE=null;__ley.setState(o)}",[data,f]); await pg.wait_for_timeout(350)
async def fit(pg):
    return await pg.evaluate("()=>{const R=__ley.R;return R?{n:R.n,a:R.f.a,b:R.f.b,s:R.f.s,r2:R.f.r2,beta:R.beta,xm:R.f.xm,sxx:R.f.sxx,f3:R.f3?{c:R.f3.c,beta:R.f3.beta}:null,xmin:R.xmin,xmax:R.xmax,cmp:R.cmp,nc:R.nc,cob:R.cob,nat:R.nat}:null}")
async def band(pg,x,k): return await pg.evaluate("([x,k])=>__ley.R.band(x,k)",[x,k])
async def txt(pg,sel): return await pg.inner_text(sel)
