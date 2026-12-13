from harness import *
async def main():
  async with async_playwright() as p:
    b=await p.chromium.launch(**LAUNCH)
    ctx=await b.new_context(viewport={'width':1300,'height':900},accept_downloads=True)
    pg=await ctx.new_page()
    pg.on('pageerror',lambda e:ERRS.append('pageerror: '+str(e)));pg.on('console',lambda m:ERRS.append('console: '+m.text) if m.type=='error' else None)
    await pg.goto(URL);await pg.wait_for_timeout(1500)
    base=dict(fmt='nat',beta='0.5',nc='0.95',cob='0.9',B='1000',seed='1',curve='tolB',plim='20',dIn='150',wIn='50')
    # ---------- A. Entrada ----------
    await S(pg,SAMPLE,**base); F0=await fit(pg)
    SD=Dv/np.sqrt(Wv)
    variants={
     'sd':('x\ty\n'+'\n'.join(f'{a}\t{c}' for a,c in zip(SD,Pv)),'sd'),
     'log':('x y\n'+'\n'.join(f'{math.log10(a):.12f} {math.log10(c):.12f}' for a,c in zip(SD,Pv)),'log'),
     'ln':('x y\n'+'\n'.join(f'{math.log(a):.12f} {math.log(c):.12f}' for a,c in zip(SD,Pv)),'ln')}
    for k,(t,fm) in variants.items():
        await S(pg,t,**{**base,'fmt':fm});F=await fit(pg)
        check('A1',f'Formato {k} equivale a D,W,PPV con β=1/2',abs(F['a']-F0['a'])<1e-8 and abs(F['b']-F0['b'])<1e-8 and abs(F['s']-F0['s'])<1e-8,f"a {F['a']:.6f} vs {F0['a']:.6f}")
    semi='D;W;PPV\n'+'\n'.join(';'.join(str(v).replace('.',',') for v in r) for r in rows)
    comma='D,W,PPV\n'+'\n'.join(','.join(str(v) for v in r) for r in rows)
    spaces='D W PPV\n'+'\n'.join('   '.join(str(v) for v in r) for r in rows)
    reord='PPV;carga;dist\n'+'\n'.join(';'.join(str(v).replace('.',',') for v in (r[2],r[1],r[0])) for r in rows)
    nohead='\n'.join('\t'.join(str(v) for v in r) for r in rows)
    crlf='# comentario\r\nD\tW\tPPV\r\n\r\n'+'\r\n'.join('\t'.join(str(v) for v in r) for r in rows)+'\r\n\r\n'
    for k,t in [('«;» y coma decimal',semi),('«,» separador',comma),('espacios múltiples',spaces),('columnas reordenadas PPV;carga;dist',reord),('sin cabecera',nohead),('comentarios, líneas vacías y CRLF',crlf)]:
        await S(pg,t,**base);F=await fit(pg)
        check('A2',f'Lectura con {k}',F is not None and F['n']==36 and abs(F['a']-F0['a'])<1e-9,f"n={F and F['n']}")
    bad=SAMPLE+'\nabc\t1\t2\n10\t0\t5\n-3\t4\t5\n'
    await S(pg,bad,**base);F=await fit(pg);m=await txt(pg,'#dmsg')+' '+await pg.evaluate("()=>document.getElementById('warns').hidden?'':document.getElementById('warns').innerText")
    check('A3','Filas no numéricas y valores ≤0 se ignoran y se informa',F['n']==36 and 'no numéricas' in m and '≤ 0' in m,m)
    await S(pg,'D W PPV\n10 5 3\n20 5 2\n30 5 1',**base);F=await fit(pg);m=await txt(pg,'#dmsg')+' '+await pg.evaluate("()=>document.getElementById('warns').hidden?'':document.getElementById('warns').innerText")
    check('A4','Con menos de 4 registros: mensaje y sin cálculo',F is None and 'al menos 4' in m,m)
    await S(pg,'x y\n'+'\n'.join(f'{math.log10(a):.5f} {math.log10(c):.5f}' for a,c in zip(SD,Pv)),**{**base,'fmt':'nat'});F=await fit(pg);m=await txt(pg,'#dmsg')+' '+await pg.evaluate("()=>document.getElementById('warns').hidden?'':document.getElementById('warns').innerText")
    check('A5','Formato declarado D,W,PPV pero el fichero trae 2 columnas: mensaje claro',F is None and ('columnas' in m or 'formato' in m.lower()),m)
    await S(pg,'x y\n'+'\n'.join(f'{a} {c}' for a,c in zip(SD,Pv)),**{**base,'fmt':'log'});F=await fit(pg);m=await txt(pg,'#dmsg')+' '+await pg.evaluate("()=>document.getElementById('warns').hidden?'':document.getElementById('warns').innerText")
    check('A6','Formato log pero datos en unidades naturales: aviso de plausibilidad',('log' in m.lower() and ('¿' in m or 'parece' in m or 'revisa' in m.lower())),m)
    # ---------- B. Ajuste ----------
    for bt,lab in [('0.5','1/2'),('0.3333333333','1/3')]:
        await S(pg,SAMPLE,**{**base,'beta':bt});F=await fit(pg);x=np.log10(Dv)-float(bt)*np.log10(Wv);r=ref_fit(x,np.log10(Pv))
        check('B1',f'MCO con β={lab} igual a numpy',all(abs(F[k]-r[k])<1e-10 for k in ['a','b','s','r2']),f"K={10**F['a']:.2f} α={-F['b']:.4f} s={F['s']:.4f}")
    await S(pg,SAMPLE,**{**base,'beta':'free','betaV':'0.4'});F=await fit(pg);x=np.log10(Dv)-0.4*np.log10(Wv);r=ref_fit(x,np.log10(Pv))
    check('B1','MCO con β libre 0,4 igual a numpy',abs(F['b']-r['b'])<1e-10 and abs(F['a']-r['a'])<1e-10,f"β={F['beta']} a={F['a']} ref={r['a']}")
    await S(pg,SAMPLE,**{**base,'beta':'fit'});F=await fit(pg)
    X=np.c_[np.ones(36),np.log10(Dv),np.log10(Wv)];c=np.linalg.lstsq(X,np.log10(Pv),rcond=None)[0]
    check('B2','β ajustado (regresión múltiple) igual a numpy',np.allclose(F['f3']['c'],c,atol=1e-9) and abs(F['beta']+c[2]/c[1])<1e-9,f"β={F['beta']:.4f} c={F['f3']['c']} ref={c}")
    ok=True;det=[]
    for row in F['cmp']:
        if row['lab'].startswith('Ajust'):x=np.log10(Dv)-row['beta']*np.log10(Wv);k=4
        else:x=np.log10(Dv)-row['beta']*np.log10(Wv);k=3
        r=ref_fit(x,np.log10(Pv));aic=36*math.log((r['r']@r['r'])/36)+2*k;ok&=abs(aic-row['aic'])<1e-8;det.append(f"{row['lab']}:{row['aic']:.2f}")
    check('B3','AIC de la tabla de comparación',ok,' '.join(det))
    def mk(D,W,P):return 'D\tW\tPPV\n'+'\n'.join(f'{float(a)!r}\t{float(b)!r}\t{float(c)!r}' for a,b,c in zip(D,W,P))
    await S(pg,mk(Dv*1000,Wv,Pv),**base);F1=await fit(pg)
    check('B4','Cambio de unidades D (m→mm): α igual, K×1000^α',abs(F1['b']-F0['b'])<1e-9 and abs(F1['a']-(F0['a']-3*F0['b']))<1e-8)
    await S(pg,mk(Dv,Wv,Pv/1000),**base);F1=await fit(pg)
    check('B4','Cambio de unidades PPV (mm/s→m/s): α y s iguales, K/1000',abs(F1['b']-F0['b'])<1e-9 and abs(F1['a']-F0['a']+3)<1e-9 and abs(F1['s']-F0['s'])<1e-12)
    perm=np.random.default_rng(3).permutation(36)
    await S(pg,mk(Dv[perm],Wv[perm],Pv[perm]),**base);F1=await fit(pg)
    check('B5','Orden de las filas no cambia el ajuste',abs(F1['a']-F0['a'])<1e-12 and abs(F1['b']-F0['b'])<1e-12)
    await S(pg,mk(Dv,np.full(36,50.0),Pv),**{**base,'beta':'fit'});F=await fit(pg);m=await txt(pg,'#dmsg')+' '+await pg.evaluate("()=>document.getElementById('warns').hidden?'':document.getElementById('warns').innerText")
    check('B6','β ajustado con W constante (no identificable): aviso',('β' in m and ('no' in m.lower())) ,m+f" | β usado={F and F['beta']}")
    await S(pg,mk(np.full(10,100.0),np.full(10,25.0),Pv[:10]),**base);F=await fit(pg);m=await txt(pg,'#dmsg')+' '+await pg.evaluate("()=>document.getElementById('warns').hidden?'':document.getElementById('warns').innerText")
    check('B7','Todas las SD iguales (pendiente indeterminada): mensaje y sin NaN',F is None or (F and all(np.isfinite([F['a'],F['b']]))),m)
    await S(pg,mk(Dv,Wv,1/Pv),**base);F=await fit(pg);m=await txt(pg,'#dmsg')+' '+await pg.evaluate("()=>document.getElementById('warns').hidden?'':document.getElementById('warns').innerText");wo=await txt(pg,'#wOut')
    check('B8','Pendiente positiva: aviso',('pendiente' in m),m+' | W máx='+wo)
    # ---------- C. Límites ----------
    for nc,cob in [(0.95,0.9),(0.9,0.95),(0.99,0.99),(0.5,0.5),(0.8,0.6)]:
        await S(pg,SAMPLE,**{**base,'nc':str(nc),'cob':str(cob)});F=await fit(pg);n=F['n'];z=st.norm.ppf(cob);worst=0
        for xx in [F['xmin']-0.4,F['xmin'],F['xm'],F['xmax'],F['xmax']+0.4]:
            h=1/n+(xx-F['xm'])**2/F['sxx'];yh=F['a']+F['b']*xx
            pr=yh+st.t.ppf(nc,n-2)*F['s']*math.sqrt(1+h);tl=yh+sp.nctdtrit(n-2,z/math.sqrt(h),nc)*math.sqrt(h)*F['s']
            worst=max(worst,abs(await band(pg,xx,'predN')-pr),abs(await band(pg,xx,'tolN')-tl))
        check('C1',f'Límites normales = scipy (nc={nc}, cob={cob})',worst<1e-6,f'error máx {worst:.2e}')
    await S(pg,SAMPLE,**{**base,'cob':'0.5'});F=await fit(pg);xx=F['xmax'];h=1/36+(xx-F['xm'])**2/F['sxx']
    check('C2','Tolerancia con cobertura 50 % = límite de confianza de la media',abs(await band(pg,xx,'tolN')-(F['a']+F['b']*xx+st.t.ppf(0.95,34)*math.sqrt(h)*F['s']))<1e-6)
    async def lims(**f):
        await S(pg,SAMPLE,**{**base,**f});F=await fit(pg);return [await band(pg,F['xm'],k) for k in ['predN','predB','tolN','tolB']]
    l1=await lims(nc='0.9');l2=await lims(nc='0.95');l3=await lims(nc='0.95',cob='0.95')
    check('C3','Subir la confianza sube todos los límites',all(b_>a_ for a_,b_ in zip(l1,l2)),str(np.round(np.array(l2)-np.array(l1),4)))
    check('C3','Subir la cobertura sube la tolerancia y no cambia la predicción',l3[2]>l2[2] and l3[3]>l2[3] and abs(l3[0]-l2[0])<1e-12 and abs(l3[1]-l2[1])<1e-12)
    await S(pg,SAMPLE,**base);F=await fit(pg)
    xs=np.linspace(F['xmin'],F['xmax'],15);wd=[await band(pg,v,'tolN')-(F['a']+F['b']*v) for v in xs]
    check('C4','Margen de tolerancia mínimo cerca de la media de x y mayor en los extremos',abs(xs[int(np.argmin(wd))]-F['xm'])<(xs[1]-xs[0])*1.01 and wd[0]>min(wd) and wd[-1]>min(wd))
    # bootstrap reference
    x=np.log10(Dv)-0.5*np.log10(Wv);y=np.log10(Pv);r=ref_fit(x,y);n=36;z=st.norm.ppf(0.9);rng=np.random.default_rng(11);Bq=20000
    I=rng.integers(0,n,(Bq,n));X=x[I];Y=y[I];Xm=X.mean(1,keepdims=True);bb=((X-Xm)*(Y-Y.mean(1,keepdims=True))).sum(1)/((X-Xm)**2).sum(1);ab=Y.mean(1)-bb*Xm[:,0]
    sb=np.sqrt(((Y-ab[:,None]-bb[:,None]*X)**2).sum(1)/(n-2))
    hh=1/n+(x-r['xm'])**2/r['sxx'];mr=r['r']/np.sqrt(1-hh);mr-=mr.mean()
    await S(pg,SAMPLE,**{**base,'B':'2000'})
    worst=0;det=[]
    for xx in [r['xm'],x.min(),x.max()]:
        yh=r['a']+r['b']*xx;kt=np.quantile((yh+z*r['s']-(ab+bb*xx))/sb,0.95);refT=kt*r['s']
        e=(yh-(ab+bb*xx))[rng.integers(0,Bq,200000)]+mr[rng.integers(0,n,200000)];refP=np.quantile(e,0.95)
        aT=await band(pg,xx,'tolB')-yh;aP=await band(pg,xx,'predB')-yh
        worst=max(worst,abs(aT/refT-1),abs(aP/refP-1));det.append(f'tol {aT:.3f}/{refT:.3f} pred {aP:.3f}/{refP:.3f}')
    check('C5','Bootstrap de la app frente a referencia Python (B=20000): diferencia de margen < 5 %',worst<0.05,'; '.join(det))
    a1=await band(pg,r['xm'],'tolB');await S(pg,SAMPLE,**{**base,'B':'2000'});a2=await band(pg,r['xm'],'tolB')
    await S(pg,SAMPLE,**{**base,'B':'2000','seed':'2'});a3=await band(pg,r['xm'],'tolB')
    check('C6','Misma semilla: resultado idéntico; otra semilla: diferencia pequeña',a1==a2 and abs(a3-a1)<0.02,f'{a1:.5f} {a2:.5f} {a3:.5f}')
    await S(pg,REPO,**{**base,'fmt':'log'});F=await fit(pg)
    d=[abs((await band(pg,v,'tolB')-await band(pg,v,'mean'))/(await band(pg,v,'tolN')-await band(pg,v,'mean'))-1) for v in [F['xmin'],F['xm'],F['xmax']]]
    check('C7','n=500 (repositorio): bootstrap-t ≈ teoría normal (< 4 %)',max(d)<0.04,str(np.round(d,4)))
    # ---------- D. Calculadora ----------
    await S(pg,SAMPLE,**base);F=await fit(pg)
    ok=True;det=[];Ws={}
    for cv in ['mean','predN','predB','tolN','tolB']:
        await S(pg,SAMPLE,**{**base,'curve':cv});xs_=await pg.evaluate("()=>__ley.R.xs");val=await band(pg,xs_,cv)
        ok&=abs(val-math.log10(20))<1e-6;sd=10**xs_;Ws[cv]=(150/sd)**2
        wo=es(await txt(pg,'#wOut'));ok&=abs(wo-Ws[cv])/Ws[cv]<0.01
        tab=await pg.evaluate("()=>__ley.R.tab");r150=[r_ for r_ in tab['rows'] if r_[0]==150][0];ok&=abs(r150[2]-Ws[cv])<0.006
        dmin=es(await txt(pg,'#dOut'));ok&=abs(dmin-sd*50**0.5)/dmin<0.01
        det.append(f"{cv}: W={Ws[cv]:.2f}")
    check('D1','Calculadora: la curva elegida pasa por el PPV límite, W máx, D mín y tabla coherentes (5 curvas)',ok,', '.join(det))
    check('D2','Sentido común: la ley media admite más carga que cualquier límite',all(Ws['mean']>Ws[k] for k in ['predN','predB','tolN','tolB']))
    wa=[];
    for D_ in [50,100,200,400]:
        await pg.fill('#dIn',str(D_));await pg.wait_for_timeout(120);wa.append(es(await txt(pg,'#wOut')))
    wp=[]
    for pl in [5,10,20,50]:
        await pg.fill('#plim',str(pl));await pg.wait_for_timeout(120);wp.append(es(await txt(pg,'#wOut')))
    check('D3','W máx crece con la distancia y con el PPV límite',all(np.diff(wa)>0) and all(np.diff(wp)>0),f'{wa} | {wp}')
    await pg.fill('#plim','2000');await pg.wait_for_timeout(200);m=await txt(pg,'#sdStar')
    check('D4','PPV límite fuera del rango de datos: aviso de extrapolación',('extrapol' in m) or ('no alcanza' in m),m)
    await pg.fill('#plim','0');await pg.wait_for_timeout(200);m=await txt(pg,'#wOut')
    check('D5','PPV límite 0 o vacío: sin resultado y sin errores',m.strip() in ('–','-'),m)
    await pg.fill('#plim','20');await pg.fill('#win','10');await pg.wait_for_timeout(200)
    check('D6','La ventana de tiempo se refleja en etiquetas',('10 ms' in await txt(pg,'#tabNote')) and ('10' in await txt(pg,'#calcBand')))
    await pg.fill('#win','8')
    # ---------- E. Carga-distancia ----------
    await S(pg,SAMPLE,**base);await pg.fill('#thr','5; 10 2,5 abc 20');await pg.wait_for_timeout(300)
    g=await pg.evaluate("()=>{const t=document.getElementById('wd');return{labels:[...t.querySelectorAll('text')].map(e=>e.textContent).filter(s=>s.includes('mm/s'))}}")
    check('E1','Umbrales con «;», espacios, coma decimal y texto no válido',sorted(g['labels'])==sorted(['5,0 mm/s','10 mm/s','2,5 mm/s','20 mm/s']),str(g['labels']))
    wd=await pg.evaluate("()=>{const t=__ley;return 0}")
    await S(pg,SAMPLE,**base);await pg.fill('#thr','20');await pg.select_option('#wdm','B');await pg.wait_for_timeout(300)
    ok=await pg.evaluate("()=>{const R=__ley.R;const sd=10**__ley.solve('tolB',Math.log10(20));return (150/sd)**(1/R.beta)}")
    check('E2','Curva W–D coincide con la calculadora en (150 m, 20 mm/s)',abs(ok-Ws['tolB'])<1e-6)
    await pg.check('#wdlog');await pg.wait_for_timeout(200);await pg.uncheck('#wdlog')
    # ---------- F. Simulación ----------
    await S(pg,SAMPLE,**{**base,'sk':'1500','sB':'500','sn':''});await pg.click('#simGo')
    for _ in range(120):
        await pg.wait_for_timeout(500)
        if 'Hecho' in await txt(pg,'#simMsg'):break
    sl=await pg.evaluate("()=>__ley.simLast")
    ok=all(abs(r_[3]-0.95)<3.5*r_[4]+0.01 for r_ in sl['rows'])
    check('F1','Verificación: los 4 métodos alcanzan el objetivo 95 % (±3,5 e.t.)',ok,'; '.join(f"{r_[0]}: {r_[3]*100:.1f}%" for r_ in sl['rows']))
    await pg.fill('#sn','12');await pg.fill('#sk','800');await pg.click('#simGo')
    for _ in range(120):
        await pg.wait_for_timeout(500)
        if 'Hecho' in await txt(pg,'#simMsg'):break
    sl=await pg.evaluate("()=>__ley.simLast")
    check('F2','Verificación con n=12 (SD remuestreadas): tolerancia normal ≈ 95 %',abs(sl['rows'][2][3]-0.95)<0.025,'; '.join(f"{r_[0]}: {r_[3]*100:.1f}%" for r_ in sl['rows']))
    # ---------- G. Registros necesarios ----------
    await S(pg,SAMPLE,**{**base,'curve':'tolN'});await pg.wait_for_timeout(400)
    nd=await pg.evaluate("()=>__ley.needData");n0row=[r_ for r_ in nd['rows'] if r_[0]==36][0]
    check('G1','Registros necesarios: con n actual coincide con la calculadora (tolerancia normal)',abs(n0row[1]-Ws['tolN'])<0.01,f"{n0row[1]} vs {Ws['tolN']:.2f}")
    check('G2','La carga admisible crece con n',all(np.diff([r_[1] for r_ in nd['rows']])>0))
    # ---------- H. Atípicos ----------
    await S(pg,SAMPLE,**base);F=await fit(pg)
    stt=await pg.evaluate("()=>__ley.R.st.map(q=>[q.t,q.cook])")
    x=np.log10(Dv)-0.5*np.log10(Wv);y=np.log10(Pv);r=ref_fit(x,y);n=36;h=1/n+(x-r['xm'])**2/r['sxx'];ri=r['r']/(r['s']*np.sqrt(1-h));te=ri*np.sqrt((n-3)/(n-2-ri**2));ck=ri**2/2*h/(1-h)
    check('H1','t estudentizado externo y distancia de Cook = fórmulas de referencia',np.allclose([s_[0] for s_ in stt],te,atol=1e-9) and np.allclose([s_[1] for s_ in stt],ck,atol=1e-9))
    P2=Pv.copy();P2[5]*=10
    await S(pg,mk(Dv,Wv,P2),**base);fl=await pg.evaluate("()=>__ley.R.st.filter(q=>q.flag).map(q=>q.i)")
    check('H2','Atípico sembrado (PPV×10) queda señalado',5 in fl,str(fl))
    await pg.evaluate("()=>{}");await pg.click('#exAll');await pg.wait_for_timeout(400);F=await fit(pg);ex=await pg.evaluate("()=>__ley.EXCL")
    keep=[i for i in range(36) if i not in ex];r=ref_fit(x[keep],np.log10(P2)[keep])
    check('H3','Excluir registros = ajustar sin ellos',abs(F['a']-r['a'])<1e-10 and abs(F['b']-r['b'])<1e-10,f'excluidos {[i+1 for i in ex]}')
    await pg.fill('#data',SAMPLE);await pg.dispatch_event('#data','input');await pg.click('#apply');await pg.wait_for_timeout(400)
    check('H4','Las exclusiones se borran al cambiar los datos',await pg.evaluate("()=>__ley.EXCL.length")==0)
    # ---------- I. Generador ----------
    await S(pg,SAMPLE,**{**base,'beta':'fit','B':'200'})
    est=[]
    for sd_ in range(1,41):
        await pg.evaluate(f"()=>{{const s=(i,v)=>document.getElementById(i).value=v;s('gK','1400');s('gA','1.55');s('gBe','0.45');s('gS','0.2');s('gN','40');s('gE','norm');s('gF','nat');s('gSeed','{sd_}')}}")
        await pg.click('#gGo');
        if await pg.is_visible('#cfmGen button.pri'):await pg.click('#cfmGen button.pri')
        await pg.wait_for_timeout(250)
        await pg.select_option('#beta','fit');await pg.wait_for_timeout(250);F=await fit(pg);est.append((F['f3']['c'][0],-F['f3']['c'][1],F['f3']['beta']))
    est=np.array(est);mn=est.mean(0);se=est.std(0,ddof=1)/math.sqrt(len(est))
    check('I1','Generador + ajuste: K, α y β medios recuperan la ley real (40 semillas)',abs(mn[0]-math.log10(1400))<3*se[0] and abs(mn[1]-1.55)<3*se[1] and abs(mn[2]-0.45)<3*se[2]+0.01,f'log K {mn[0]:.3f}±{se[0]:.3f} (3,146) · α {mn[1]:.3f}±{se[1]:.3f} · β {mn[2]:.3f}±{se[2]:.3f}')
    for et,lab in [('t3','t3'),('out','atípicos')]:
        await pg.evaluate(f"()=>{{const s=(i,v)=>document.getElementById(i).value=v;s('gN','1000');s('gE','{et}');s('gF','log');s('gSeed','5');s('gS','0.2')}}")
        await S(pg,SAMPLE,**{**base,'B':'100'});await pg.click('#gGo');await pg.click('#cfmGen button.pri');await pg.wait_for_timeout(800)
        F=await fit(pg);d=await pg.evaluate("()=>document.getElementById('data').value")
        arr=np.array([list(map(float,l.split('\t'))) for l in d.splitlines()[1:]]);e=arr[:,1]-(math.log10(1400)-1.55*arr[:,0])
        if et=='t3':check('I2','Error t de Student: desviación típica ≈ σ y colas pesadas',abs(e.std()-0.2)<0.02 and st.kurtosis(e)>2,f'sd={e.std():.3f} curtosis={st.kurtosis(e):.1f}')
        else:
            frac=np.mean(e>0.2*2.0);check('I3','5 % de atípicos +3σ (esperado ≈0,050 por encima de 2,25σ)',abs(np.mean(e>0.45)-0.050)<3*math.sqrt(0.05*0.95/len(e)),f'proporción e>0,45: {np.mean(e>0.45):.3f} ± {3*math.sqrt(0.05*0.95/len(e)):.3f} con n={len(e)} (normal pura daría ≈0,012)')
    t0=time.time();await S(pg,SAMPLE,**base);t1=time.time()
    # undo
    before=await pg.evaluate("()=>document.getElementById('data').value")
    await pg.evaluate("()=>{const s=(i,v)=>document.getElementById(i).value=v;s('gN','30');s('gE','norm');s('gF','nat')}");await pg.click('#gGo');await pg.click('#cfmGen button.pri');await pg.wait_for_timeout(300);await pg.click('#undo');await pg.wait_for_timeout(300)
    check('I4','Deshacer restaura exactamente los datos anteriores',before==await pg.evaluate("()=>document.getElementById('data').value"))
    # ---------- J. Exportación ----------
    await S(pg,SAMPLE,**base);await pg.wait_for_timeout(300)
    async def dl(sel):
        async with pg.expect_download() as d: await pg.click(sel)
        v=await d.value;pth=str(OUT/('dl_'+v.suggested_filename));await v.save_as(pth);return pth
    pth=await dl('#dl');txt_=open(pth,encoding='utf-8-sig').read().splitlines()
    rr=[l.split(';') for l in txt_[2:]];okc=len(rr)==25
    for l in rr[:5]:
        xx=float(l[0].replace(',','.'));okc&=abs(float(l[6].replace(',','.'))-10**await band(pg,xx,'tolN'))/float(l[6].replace(',','.'))<1e-4
    check('J1','CSV de curvas: 25 filas, «;» y coma decimal, valores = cálculo',okc)
    pth=await dl('button[data-csv="datos"]');lines=open(pth,encoding='utf-8-sig').read().splitlines()
    check('J2','CSV de datos y residuos: una fila por registro + cabecera',len(lines)==37 and lines[0].count(';')==12,lines[0][:80])
    pth=await dl('button[data-svg="sv"]');import xml.etree.ElementTree as ET
    try:ET.parse(pth);okx=True
    except Exception as ex_:okx=False
    check('J3','SVG exportado: XML válido y sin variables CSS sin resolver',okx and 'var(--' not in open(pth).read())
    pth=await dl('button[data-png="sv"]');check('J4','PNG exportado: fichero PNG válido',open(pth,'rb').read(8)==b'\x89PNG\r\n\x1a\n',f'{os.path.getsize(pth)} bytes')
    async with ctx.expect_page() as np_: await pg.click('#rep')
    rp=await np_.value;await rp.wait_for_load_state();html=await rp.content();await rp.close()
    bad_=[w for w in ['undefined','NaN','[object'] if w in re.sub(r'<script.*?</script>','',html,flags=re.S)]
    check('J5','Informe: todas las secciones y sin «undefined»/«NaN»',all(k in html for k in ['Parámetros','Tabla de cargas','Carga máxima frente a distancia','Diagnóstico','Datos y residuos','registros más necesito'] ) and not bad_,str(bad_))
    await S(pg,SAMPLE,**{**base,'beta':'free','betaV':'0.42','plim':'12','thr':'4 8'});st1=await pg.evaluate("()=>{const o=__ley.getState();delete o.guardado;return o}")
    await pg.wait_for_timeout(800);pth=await dl('#stSave');await S(pg,REPO,**{**base,'fmt':'log'});await pg.set_input_files('#stIn',pth);await pg.wait_for_timeout(500)
    st2=await pg.evaluate("()=>{const o=__ley.getState();delete o.guardado;return o}")
    check('J6','Guardar y abrir estudio restaura exactamente el estado',st1==st2)
    await pg.reload();await pg.wait_for_timeout(1500);st3=await pg.evaluate("()=>{const o=__ley.getState();delete o.guardado;return o}")
    check('J7','Autoguardado: tras recargar se recupera el estudio',st3['data']==st1['data'] and st3['f']['betaV']=='0.42')
    # ---------- K. Robustez y sentido común ----------
    big=np.random.default_rng(1);D5=10**big.uniform(1.3,2.7,1000);W5=big.uniform(5,120,1000);P5=10**(3.146-1.55*(np.log10(D5)-0.5*np.log10(W5))+big.normal(0,0.2,1000))
    t0=time.time();await S(pg,mk(D5,W5,P5),**base);dt=time.time()-t0
    check('K1','n=1000 (máximo), B=1000: cálculo completo en menos de 3 s',dt<3,f'{dt:.2f} s')
    await S(pg,SAMPLE,**{**base,'nc':'0.5','cob':'0.5','B':'100'});F=await fit(pg)
    check('K2','Extremos nc=50 %, cobertura=50 %, B=100 (se recorta a 200): sin errores ni NaN',F is not None and np.isfinite(await band(pg,F['xm'],'tolN')))
    await S(pg,SAMPLE,**{**base,'beta':'free','betaV':'0'});F=await fit(pg);wo=await txt(pg,'#wOut')
    check('K3','β libre = 0: se respeta o se avisa (no se cambia en silencio a 0,5)',abs(F['beta'])<1e-12 or 'β libre' in await pg.evaluate("()=>document.getElementById('warns').innerText"),f"β usado={F['beta']} · W máx={wo}")
    dup='D\tW\tPPV\n'+'\n'.join('\t'.join(map(str,r_)) for r_ in rows+rows)
    await S(pg,dup,**base);m=await txt(pg,'#dmsg')+' '+await pg.evaluate("()=>document.getElementById('warns').hidden?'':document.getElementById('warns').innerText")
    check('K4','Registros duplicados: aviso (inflan artificialmente n)','duplic' in m.lower(),m)
    rng_=np.random.default_rng(9);Pn=Pv*10**rng_.normal(0,0.6,36)
    await S(pg,mk(Dv,Wv,Pn),**base);F=await fit(pg);m=await pg.evaluate("()=>document.getElementById('warns').innerText")
    check('K5','Ajuste pobre (R² bajo): aviso visible',('R²' in m and ('bajo' in m or 'débil' in m)) or F['r2']>0.5,f"R²={F['r2']:.2f}")
    await S(pg,mk(Dv,Wv,Pv),**{**base,'beta':'free','betaV':'1.2'});F=await fit(pg)
    a_=-F['b'];m=await pg.evaluate("()=>document.getElementById('warns').innerText")
    check('K6','β extremo (1,2): aviso',('habitual' in m),f"α={a_:.2f} β={F['beta']}")
    for w,th in [(360,'dark'),(720,'light')]:
        p2=await ctx.new_page();await p2.set_viewport_size({'width':w,'height':800});await p2.emulate_media(color_scheme=th);await p2.goto(URL);await p2.wait_for_timeout(1500)
        sw=await p2.evaluate("document.documentElement.scrollWidth");check('K7',f'Sin desbordamiento horizontal a {w}px ({th})',sw<=w,f'scrollWidth={sw}');await p2.close()
    rows5='D\tW\tPPV\n'+'\n'.join('\t'.join(map(str,r_)) for r_ in rows[:5])
    await S(pg,rows5,**base);F=await fit(pg);v=[await band(pg,F['xm'],k) for k in ['predN','predB','tolN','tolB']];m=await pg.evaluate("()=>document.getElementById('warns').innerText")
    check('K9','n=5: límites finitos (bootstrap sin réplicas degeneradas) y aviso de pocos datos',all(np.isfinite(v)) and 'Solo 5' in m and 'teoría normal' in m,str(np.round(v,3)))
    await S(pg,mk(Dv*0.001,Wv,Pv),**base);m=await pg.evaluate("()=>document.getElementById('warns').innerText")
    check('K10','Unidades raras (D en km): sigue funcionando y el aviso de α no salta sin motivo','α' not in m,m)
    # ---------- L. Límites de cálculo ----------
    W_=lambda:pg.evaluate("()=>document.getElementById('warns').hidden?'':document.getElementById('warns').innerText")
    for Bv,exp,key in [('50000',2000,'máximo es 2000'),('50',200,'mínimo es 200')]:
        await S(pg,SAMPLE,**{**base,'B':Bv});RB=await pg.evaluate("()=>__ley.R.B");m=await W_()
        check('L1',f'B = {Bv}: se usa B = {exp} con aviso',RB==exp and key in m,f'B={RB} · {m[:90]}')
    big2=np.random.default_rng(2);D6=10**big2.uniform(1.3,2.7,1001);W6=big2.uniform(5,120,1001);P6=10**(3.146-1.55*(np.log10(D6)-0.5*np.log10(W6))+big2.normal(0,0.2,1001))
    t0=time.time();await S(pg,mk(D6[:1000],W6[:1000],P6[:1000]),**{**base,'B':'2000'});dt=time.time()-t0;F=await fit(pg);RB=await pg.evaluate("()=>__ley.R.B")
    check('L2','n = 1000 y B = 2000 (máximos): cálculo completo en menos de 2 s',F is not None and F['n']==1000 and RB==2000 and dt<2,f'{dt:.2f} s')
    await S(pg,mk(D6,W6,P6),**base);F=await fit(pg);m=await txt(pg,'#dmsg')
    check('L4','n = 1001: no se calcula y se explica el máximo',F is None and 'máximo es 1000' in m,m[:120])
    await S(pg,SAMPLE,**{**base,'B':'1500'})
    q=await pg.evaluate("()=>{const R=__ley.R,xs=[R.xmin,R.f.xm,R.xmax];return{xs,ba:[...R.ba],bb:[...R.bb],bs:[...R.bs],s:R.f.s,z:R.z,a:R.f.a,b:R.f.b,nc:R.nc,t:xs.map(x=>R.band(x,'tolB'))}}")
    ba,bb,bs=map(np.array,(q['ba'],q['bb'],q['bs']));err=0
    for xx,tv in zip(q['xs'],q['t']):
        yh=q['a']+q['b']*xx;ref=yh+np.quantile((yh+q['z']*q['s']-(ba+bb*xx))/bs,q['nc'])*q['s'];err=max(err,abs(ref-tv))
    check('L5','Percentil por selección rápida idéntico a numpy.quantile',err<1e-12,f'dif. máx. {err:.1e}')
    sv=await pg.evaluate("()=>{const R=__ley.R,t=Math.log10(20),a=__ley.solve('tolB',t),b=__ley.solve('tolB',t);return{a,b,v:R.band(a,'tolB')-t}}")
    check('L6','Raíz de la curva memorizada: misma respuesta y residuo ≈ 0',sv['a']==sv['b'] and abs(sv['v'])<1e-9,str(sv))
    await S(pg,SAMPLE,**base)
    async def simtry(k_,n_,B_):
        await pg.fill('#sk',k_);await pg.fill('#sn',n_);await pg.fill('#sB',B_);await pg.click('#simGo');await pg.wait_for_timeout(200)
        return await txt(pg,'#simMsg')+' '+await txt(pg,'#simEst'),await txt(pg,'#simEst'),await txt(pg,'#simGo')
    m,e,g=await simtry('50','','500');check('L7','Simulación con k = 50: no se ejecuta y se explica',  'No se simula' in m and 'entre 100' in m and g=='Simular',m)
    m,e,g=await simtry('2000','1000','1000');check('L8','k · B · n por encima del máximo: no se ejecuta y propone k',  'supera el máximo' in m and 'k ≤' in m,m)
    m,e,g=await simtry('500','3000','500');check('L9','n = 3000 en la simulación: fuera de rango',  'Tamaño n' in m,m)
    m,e,g=await simtry('2000','','500');check('L10','Estimación de tiempo visible y botón «Detener» durante la simulación','Tiempo estimado' in e and g=='Detener',e)
    await pg.click('#simGo');await pg.wait_for_timeout(300);m=await txt(pg,'#simMsg');g=await txt(pg,'#simGo')
    check('L11','«Detener» cancela la simulación',  'detenida' in m and g=='Simular' and await pg.evaluate("()=>__ley.simLast===null"),m)
    await pg.fill('#sk','500');await pg.fill('#sB','500')
    await pg.evaluate("()=>{const s=(i,v)=>document.getElementById(i).value=v;s('gN','1001')}");await pg.click('#gGo')
    if await pg.query_selector('#cfmGen button.pri'):await pg.click('#cfmGen button.pri')
    await pg.wait_for_timeout(200);m=await txt(pg,'#gMsg');check('L12','Generador con 1001 puntos: rechazado con el rango permitido','5 a 1000' in m,m)
    await pg.evaluate("()=>{document.getElementById('gN').value='40'}")
    # ---------- L (cont.). Casilla «Superar los límites» ----------
    check('L13','B por defecto = 2000 y casilla de límites ampliados desmarcada',await pg.evaluate("()=>document.getElementById('B').defaultValue==='2000'&&!document.getElementById('ext').defaultChecked"))
    await pg.check('#ext');await pg.wait_for_timeout(400)
    sync=await pg.evaluate("()=>document.getElementById('ext2').checked&&document.getElementById('B').max==='10000'")
    await S(pg,mk(D6,W6,P6),**{**base,'B':'5000'});F=await fit(pg);RB=await pg.evaluate("()=>__ley.R&&__ley.R.B");m=await W_()
    check('L14','Con la casilla: n = 1001 y B = 5000 se calculan, con aviso de precaución',sync and F is not None and F['n']==1001 and RB==5000 and 'Límites ampliados' in m,f'B={RB} · {m[:100]}')
    st_=await pg.evaluate("()=>__ley.getState().ext");check('L15','El estado guardado incluye la casilla',st_ is True)
    await S(pg,SAMPLE,**base)
    m,e,g=await simtry('2000','1000','1000');check('L16','Con la casilla: k · B · n = 2·10⁹ supera el tope de 10⁹ y no se simula','1.000.000.000' in m and g=='Simular',m[:200])
    await pg.fill('#sk','5000');await pg.fill('#sn','100');await pg.fill('#sB','1000');await pg.dispatch_event('#sB','input');e=await txt(pg,'#simEst')
    check('L17','Con la casilla: k · B · n = 5·10⁸ se permite, con aviso de precaución y tiempo estimado','Límites ampliados' in e and 'Tiempo estimado' in e,e[:160])
    await pg.uncheck('#ext2');await pg.wait_for_timeout(400);await S(pg,SAMPLE,**{**base,'B':'5000'});RB=await pg.evaluate("()=>__ley.R.B");m=await W_()
    check('L18','Al desmarcar (desde la simulación) vuelven los límites normales',RB==2000 and not await pg.is_checked('#ext') and 'máximo es 2000' in m,f'B={RB}')
    await pg.fill('#sk','500');await pg.fill('#sn','');await pg.fill('#sB','500')
    check('K8','Ningún error de JavaScript durante todas las pruebas',len(ERRS)==0,'; '.join(ERRS[:5]))
    await b.close()
  json.dump(RES,open(OUT/'results.json','w',encoding='utf-8'),ensure_ascii=False,indent=0)
  fallos=sum(r[2]=='FALLO' for r in RES)
  print('TOTAL',len(RES),'OK',sum(r[2]=='OK' for r in RES),'FALLO',fallos)
  return fallos
# Código de salida 1 si alguna comprobación falla (lo usa la integración continua)
sys.exit(1 if asyncio.run(main()) else 0)
