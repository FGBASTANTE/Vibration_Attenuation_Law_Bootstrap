"""Gráfico y tabla de resultados.jsonl (generado con simulacion_cobertura.py)."""
import json,pathlib,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, numpy as np
HERE=pathlib.Path(__file__).resolve().parent
R=sorted([json.loads(l) for l in open(HERE/'resultados.jsonl',encoding='utf-8') if l.strip()],key=lambda r:r['n']); n=[r['n'] for r in R]
lab={'normal':'Teórico lognormal (t no central)','repo':'Bootstrap convol (versión anterior)','boot_t':'Bootstrap-t'}
col={'normal':'#0b4f8a','repo':'#7a5a00','boot_t':'#c1121f'}
fig,ax=plt.subplots(1,2,figsize=(12,4.6))
for m in lab:
    ax[0].plot(n,[r[m][0] for r in R],'o-',color=col[m],label=lab[m]); ax[1].plot(n,[10**r[m][3] for r in R],'o-',color=col[m],label=lab[m])
ax[0].axhline(0.95,color='k',ls=':',lw=1); ax[0].text(200,0.955,'objetivo 0,95',ha='right')
for a in ax: a.set_xscale('log'); a.set_xticks(n); a.set_xticklabels(n); a.set_xlabel('n (registros)'); a.grid(alpha=.3)
ax[0].set_ylabel('Confianza real alcanzada'); ax[0].set_title('Confianza real (cobertura p = 0,90; γ = 0,95)')
ax[1].set_ylabel('Factor sobre la ley media (10^margen)'); ax[1].set_title('Margen medio del límite de tolerancia')
ax[0].legend(loc='lower right',fontsize=9); fig.text(0.01,0.01,'2000 simulaciones por n; modelo ajustado a data_simul.txt (log PPV = 2,931 − 1,524·log SD, s = 0,234); x remuestreadas de data_simul.txt; B = 1000; 25 puntos de malla.',fontsize=8,color='#555')
plt.tight_layout(rect=(0,0.04,1,1)); plt.savefig(HERE/'simulacion_tolerancia_p90_g95.png',dpi=130)
print('| n | Teórico | Convol (anterior) | Bootstrap-t | Factor teórico | Factor convol | Factor boot-t |')
for r in R: print('| %d | %.3f | %.3f | %.3f | ×%.2f | ×%.2f | ×%.2f |'%(r['n'],r['normal'][0],r['repo'][0],r['boot_t'][0],10**r['normal'][3],10**r['repo'][3],10**r['boot_t'][3]))
