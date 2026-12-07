from harness import *
async def main():
  async with async_playwright() as p:
    b=await p.chromium.launch(**LAUNCH)
    pg=await b.new_page();errs=[];pg.on('pageerror',lambda e:errs.append(str(e)));pg.on('console',lambda m:errs.append(m.text) if m.type=='error' else None)
    await pg.goto(URL);await pg.wait_for_timeout(1500)
    R_=np.random.default_rng(2026);bad=[];ratios=[];N=60;t_max=0
    for it in range(N):
        n=int(R_.choice([5,6,8,10,15,20,30,50,100,300]));sg=float(R_.uniform(0.05,0.5));al=float(R_.uniform(1.0,2.2));be=float(R_.choice([1/3,0.5,0.4]))
        D=10**R_.uniform(1,3,n);W=R_.uniform(1,200,n);P=10**(3.1-al*(np.log10(D)-be*np.log10(W))+R_.normal(0,sg,n))
        nc=float(R_.choice([0.8,0.9,0.95,0.99]));cob=float(R_.choice([0.8,0.9,0.95,0.99]));bm=str(R_.choice(['0.5','0.3333333333','fit']))
        t='D\tW\tPPV\n'+'\n'.join(f'{a:.4g}\t{b_:.4g}\t{c:.4g}' for a,b_,c in zip(D,W,P))
        t0=time.time();await S(pg,t,fmt='nat',beta=bm,nc=str(nc),cob=str(cob),B='500',seed=str(it+1),plim='20',dIn='150',wIn='50',curve='tolB');t_max=max(t_max,time.time()-t0)
        F=await fit(pg)
        if F is None:bad.append((it,'sin ajuste'));continue
        v=await pg.evaluate("()=>{const R=__ley.R,xs=[R.xmin,R.f.xm,R.xmax];return xs.map(x=>['mean','predN','predB','tolN','tolB'].map(k=>R.band(x,k)))}")
        v=np.array(v)
        if not np.all(np.isfinite(v)):bad.append((it,'NaN en límites',n));continue
        if nc>0.5 and not np.all(v[:,1:]>v[:,[0]]):bad.append((it,'algún límite por debajo de la media',n,nc,cob))
        r=(v[:,4]-v[:,0])/(v[:,3]-v[:,0]);ratios.append((n,float(np.median(r))))
        Wm=await pg.evaluate("()=>{const R=__ley.R,o={};for(const k of ['mean','predN','tolN','tolB']){const x=__ley.solve(k,Math.log10(20));o[k]=Number.isFinite(x)?(150/10**x)**(1/R.beta):null}return o}")
        if Wm['mean'] and Wm['tolN'] and not Wm['mean']>Wm['tolN']:bad.append((it,'W media ≤ W tolerancia'))
        await pg.wait_for_timeout(250)
        nd=await pg.evaluate("()=>__ley.needData")
        if nd and not all(np.diff([r_[1] for r_ in nd['rows']])>=-1e-9):bad.append((it,'n necesario no monótono',n))
    rr=np.array(ratios)
    for lo,hi in [(5,10),(15,30),(50,300)]:
        sel=rr[(rr[:,0]>=lo)&(rr[:,0]<=hi),1]
        print(f'n {lo}-{hi}: margen bootstrap-t / normal mediana {np.median(sel):.2f} (min {sel.min():.2f}, máx {sel.max():.2f}, {len(sel)} casos)')
    print('incoherencias:',bad);print('errores JS:',errs[:3]);print('tiempo máx por cálculo %.2f s'%t_max)
    json.dump({'bad':bad,'errs':errs,'ratios':ratios,'tmax':t_max},open(OUT/'fuzz.json','w',encoding='utf-8'))
    await b.close()
asyncio.run(main())
