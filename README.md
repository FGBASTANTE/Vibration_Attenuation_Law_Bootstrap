<p align="center">
  <img src="docs/img/logo.svg" width="112" alt="Icono de la app: onda amortiguada">
</p>

<h1 align="center">Ley de propagación de vibraciones en el terreno</h1>

<p align="center"><b>Herramienta docente y de investigación</b> · límites de predicción y de tolerancia · teoría normal · bootstrap-t · carga máxima por ventana de tiempo</p>

<p align="center">Fernando García Bastante · <a href="https://orcid.org/0000-0003-1974-1549">ORCID 0000-0003-1974-1549</a><br>
CINTECX, Universidade de Vigo · GESSMin · Escola de Enxeñaría de Minas e Enerxía</p>

<!-- PENDIENTE: cuando Zenodo asigne el DOI común a todas las versiones, sustituya YYYYYYYY y descomente:
<p align="center"><a href="https://doi.org/10.5281/zenodo.YYYYYYYY"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.YYYYYYYY.svg" alt="DOI 10.5281/zenodo.YYYYYYYY"></a></p>
-->

Aplicación web autónoma, en un único fichero HTML, para la **docencia** y la **investigación** en la determinación de la ley de propagación de vibraciones producidas por voladuras:

$$PPV = K \cdot \left(\frac{D}{W^{\beta}}\right)^{-\alpha}$$

La ley se ajusta a partir de registros de campo. La app calcula los **límites superiores de predicción y de tolerancia** por teoría normal (modelo lognormal) y por bootstrap. Con ellos obtiene la **carga máxima por ventana de tiempo** a cada distancia, o la **distancia mínima** para una carga dada.

> [!IMPORTANT]
> **Uso docente y de investigación.** Esta aplicación se ha desarrollado para la enseñanza y para el estudio metodológico de la ley de propagación de vibraciones y de sus límites de predicción y de tolerancia (véase [Carácter docente e investigador](#carácter-docente-e-investigador)).
>
> - Sus resultados no sustituyen al estudio técnico de un profesional competente ni al cumplimiento de la normativa aplicable (por ejemplo, la norma UNE 22381 en España).
> - Se distribuye «tal cual», sin garantía de ningún tipo, bajo la [licencia MIT](LICENSE).


![Vista general de la aplicación: datos, ajuste y curvas de predicción y tolerancia](docs/img/vista_general.png)

## Índice

1. [Carácter docente e investigador](#carácter-docente-e-investigador)
2. [Cómo empezar](#cómo-empezar)
3. [Primer recorrido guiado](#primer-recorrido-guiado)
4. [Datos de entrada](#datos-de-entrada)
5. [Funciones de la aplicación](#funciones-de-la-aplicación)
6. [Fundamento estadístico](#fundamento-estadístico)
7. [Validación](#validación)
8. [Reproducibilidad](#reproducibilidad)
9. [Limitaciones y supuestos](#limitaciones-y-supuestos)
10. [Cambios respecto a la versión anterior](#cambios-respecto-a-la-versión-anterior)
11. [Estructura del repositorio](#estructura-del-repositorio)
12. [Detalles técnicos](#detalles-técnicos)
13. [Repositorio relacionado](#repositorio-relacionado)
14. [Cómo citar](#cómo-citar)
15. [Autoría y licencia](#autoría-y-licencia)

## Carácter docente e investigador

**Docencia.** La app es material de apoyo en asignaturas de voladuras, vibraciones y estadística aplicada. Permite ver cómo influye cada decisión (exponente β, nivel de confianza, cobertura, número de registros, método de cálculo) en la ley ajustada, en los límites y, en último término, en la carga admisible. El [primer recorrido guiado](#primer-recorrido-guiado) está pensado como guion para una sesión de clase.

**Investigación.** La app y el material de [`validacion/`](validacion/) permiten:

- comparar sobre los mismos registros los límites de **predicción** y de **tolerancia**, y los métodos de cálculo (teoría normal, bootstrap por pares y bootstrap-t), y cuantificar su efecto sobre la carga máxima por ventana de tiempo;
- evaluar la **confianza real** de cada método con los propios datos mediante la verificación por simulación, que toma el modelo ajustado como población;
- estudiar la sensibilidad de los resultados al tamaño de la muestra, al exponente de escala (β = 1/2, 1/3, libre o ajustado, con comparación por AIC), a los errores de cola pesada y a los registros atípicos o influyentes, con el generador de datos de ley conocida;
- planificar campañas de medida: cuánto aumenta la carga admisible al ampliar el número de registros;
- reproducir la **simulación Monte Carlo** que justifica el uso del bootstrap-t frente al método *convol* de la versión anterior (véase [Validación](#validación)), y repetirla con otros tamaños de muestra;
- reanalizar estudios con un procesado documentado y repetible: semilla fija, estudios guardados en `.json` e informe con todos los parámetros (véase [Reproducibilidad](#reproducibilidad));
- citar la versión exacta empleada (véase [Cómo citar](#cómo-citar)).

**En ambos usos:**

- Los resultados **no sustituyen** un estudio de vibraciones conforme a norma ni el criterio de un técnico competente.
- El PPV límite y la ventana de tiempo son datos del usuario: hay que tomarlos de la norma y del criterio aplicables.
- Los datos de ejemplo son simulados y no representan ninguna campaña real.

## Cómo empezar

### Opción 1: descargar y abrir (recomendada)

1. Descarga [`index.html`](index.html): en GitHub, botón *Download raw file*, o el repositorio completo con *Code → Download ZIP*.
2. Ábrelo con doble clic en un navegador actual: Chrome, Edge, Firefox o Safari.

No hace falta instalar nada ni tener un servidor.

- **Dónde se calcula:** todo se calcula en el propio navegador. Los datos no salen del equipo.
- **Sin conexión:** la app funciona igual. Solo cambia la tipografía: con conexión descarga la fuente Literata de Google Fonts, y sin ella usa Georgia o la fuente serif del sistema.

### Opción 2: en línea con GitHub Pages

En el repositorio, *Settings → Pages → Deploy from a branch*, rama `main` y carpeta `/ (root)`. Unos minutos después la app queda disponible en:

`https://fgbastante.github.io/Vibration_Attenuation_Law_Bootstrap/`

## Primer recorrido guiado

Pensado para una primera sesión de clase, de unos 15 minutos.

1. **Abre la app.** Se carga el ejemplo del Tema 10 de los apuntes: 20 registros simulados construidos para que el ajuste con β = 1/2 reproduzca la ley del ejemplo, `PPV = 323 · (D/W^0,5)^−1,45`, con s = 0,292 en log₁₀.
2. **Mira el gráfico principal.** La recta azul es la **ley media**. Por encima están los límites de **predicción** y de **tolerancia**, normal y bootstrap. Las rectas finas son las réplicas bootstrap. Pasa el cursor para leer valores.
3. **Mueve los controles de confianza y cobertura.** Observa qué límites se mueven:
   - La cobertura solo afecta a la tolerancia.
   - La confianza afecta a todos los límites.
4. **Cambia β entre 1/2, 1/3 y «ajustado».** Compara los resultados en la tabla *Comparación de exponentes de escala*, que incluye el AIC.
5. **Calculadora.** Con un PPV límite de 20 mm/s y D = 150 m, ¿qué carga máxima admite cada curva? ¿Por qué la ley media admite mucho más?
6. **Verificación por simulación.** Pulsa *Simular*. Se comprueba que, tomando el modelo ajustado como si fuese el real, los límites alcanzan el objetivo, en torno al 95 %.
7. **Generador.** Fabrica datos con una ley elegida por ti:
   - Comprueba si el ajuste recupera K, α y β.
   - Repite con pocos puntos (n = 10) y con errores de cola pesada.
   - Compara cómo se ensanchan los límites y qué ocurre con la diferencia entre bootstrap y teoría normal.
8. **¿Cuántos registros más necesito?** Observa cuánto sube la carga admisible si se duplica el número de registros.

## Datos de entrada

En el desplegable *¿Qué contiene el fichero?* se indica qué columnas trae la tabla:

| Opción | Columnas | Uso típico |
|---|---|---|
| **D, W, PPV** | distancia (m), carga por ventana de tiempo (kg), PPV (mm/s) | Registros de campo. Es la única opción que permite elegir o **ajustar β**. |
| **x = SD, y = PPV** | distancia escalada y PPV, en unidades naturales | Cuando la distancia escalada ya está calculada. |
| **x = log₁₀ SD, y = log₁₀ PPV** | logaritmos decimales | Formato de la versión anterior (`ejemplos/data_simul.txt`). |
| **x = ln SD, y = ln PPV** | logaritmos neperianos | — |

**Cómo se lee la tabla.** Los datos se pegan en el cuadro de texto o se cargan desde un fichero `.txt` o `.csv`.

- **Separadores:** tabulador, `;`, espacios o `,`. Con tabulador o `;` se admite la coma decimal, como en las hojas de cálculo en español.
- **Cabecera:** es opcional. Si existe y sus nombres se reconocen, las columnas pueden venir en cualquier orden:
  - `d` / `dist…`, `w` / `q` / `carga` / `kg`, `ppv` / `v` / `vel…` / `pico`;
  - `x` / `sd`, `y` / `ppv`.
- **Líneas ignoradas:** las vacías y las que empiezan por `#`.
- **Filas descartadas:** las filas no numéricas y las que tienen valores ≤ 0 en unidades naturales se descartan. La app indica cuántas.

**Unidades.** Se puede usar cualquier sistema coherente. α, β y s no dependen de las unidades; K sí. Las etiquetas de la app suponen m, kg y mm/s.

**Avisos automáticos.** Bajo la ecuación aparece un recuadro de avisos cuando algo no cuadra:

- formato que no casa con el número de columnas, o valores que no parecen logaritmos;
- registros duplicados;
- pendiente positiva, R² bajo, α o β fuera de lo habitual;
- β no identificable (W constante o ligada a D);
- pocos registros.

**Ejemplos incluidos:**

- Botón *Ejemplo del Tema 10* (el que se carga al abrir la app): los 20 registros de [`ejemplos/ejemplo_tema10.txt`](ejemplos/ejemplo_tema10.txt), que reproducen la ley del ejemplo de los apuntes (K = 323, α = 1,45, s = 0,292).
- Botón *Ejemplo D, W, PPV*: los 36 registros simulados de [`ejemplos/datos_D_W_PPV.txt`](ejemplos/datos_D_W_PPV.txt).
- Botón *Ejemplo del repositorio*: los 500 registros en log₁₀ de [`ejemplos/data_simul.txt`](ejemplos/data_simul.txt), el ejemplo de la versión anterior.

**Vaciar datos.** El botón *Vaciar datos* pide confirmación. *Deshacer* recupera la tabla anterior.

## Funciones de la aplicación

### Modelo

- **Exponente β** de la distancia escalada SD = D / W^β:
  - **1/2:** raíz cuadrada, cargas cilíndricas o alargadas.
  - **1/3:** raíz cúbica, cargas esféricas.
  - **Libre:** valor introducido por el usuario.
  - **Ajustado a los datos:** regresión múltiple; solo con el formato D, W, PPV.
- **Nivel de confianza** (por defecto 95 %) y **cobertura** de la tolerancia (por defecto 90 %).
- **Réplicas bootstrap B** (por defecto 2000; de 200 a 2000, o hasta 10 000 con límites ampliados) y **semilla**. Con la misma semilla se obtiene exactamente el mismo resultado. Véanse los [límites de cálculo](#límites-de-cálculo).
- **Todos los límites son unilaterales superiores**, como corresponde a un criterio de seguridad.

### Gráfico PPV frente a distancia escalada

Muestra en escala log-log:

- registros, rectas bootstrap y ley media;
- predicción normal y predicción bootstrap;
- tolerancia normal y tolerancia bootstrap-t;
- franja del rango de los datos y línea del PPV límite.

Cada serie se activa o desactiva en la leyenda. Los registros atípicos o influyentes llevan un anillo rojo, y un clic sobre cualquier punto lo excluye o lo vuelve a incluir.

### Generar datos simulados

Genera datos con una ley conocida para practicar.

- **Parámetros:** K, α, β, σ, rango de D, rango de W y número de puntos.
- **Tipo de error:**
  - normal (PPV lognormal);
  - t de Student con 3 grados de libertad (cola pesada);
  - normal con un 5 % de atípicos (+3σ).
- **Formato de salida:** D, W, PPV o log₁₀.
- **Reparto:** D se reparte de forma log-uniforme y W de forma uniforme.
- **Datos cargados:** los datos generados sustituyen a los cargados, con aviso previo y opción de deshacer.

### Calculadora: carga máxima por ventana de tiempo

![Calculadora de carga máxima](docs/img/calculadora.png)

1. Se elige la **curva de diseño**: tolerancia bootstrap-t, tolerancia normal, predicción bootstrap, predicción normal o ley media.
2. Se fija el **PPV límite**.
3. La app obtiene la distancia escalada crítica SD\* y, de ella:
   - la **carga máxima** a una distancia dada;
   - la **distancia mínima** para una carga dada;
   - una tabla de cargas máximas a varias distancias para el PPV límite, su mitad y su doble.

La carga es la **operante** (o máxima instantánea, en la terminología de la norma UNE 22381): la suma de las cargas que detonan dentro de la misma **ventana de tiempo**. La ventana se fija en milisegundos. El valor por defecto, 8 ms, es solo un ejemplo: debe ajustarse al criterio o la normativa aplicable.

### Carga máxima frente a distancia

![Curvas W máx (D) por umbral de PPV](docs/img/carga_distancia.png)

Para cada umbral de PPV se dibuja la curva W_máx(D) = (D / SD\*)^(1/β):

- **línea continua:** límite de tolerancia;
- **línea discontinua:** límite de predicción.

Se puede elegir entre el método bootstrap y la teoría normal, el rango de distancias y si los ejes son logarítmicos.

### Verificación por simulación

![Verificación por simulación](docs/img/verificacion_simulacion.png)

El modelo ajustado (K, α, β y s) se toma **como si fuese la población real**. Se generan k muestras de n registros y cada una se analiza igual que los datos. Después se comprueba con qué frecuencia sus límites cumplen lo que prometen:

- **Predicción → cobertura media.** Es la fracción media de la población verdadera que queda por debajo del límite. Debe salir igual al nivel de confianza.
- **Tolerancia → confianza alcanzada.** Es la fracción de muestras cuyo límite supera el cuantil de cobertura verdadero. Debe salir igual al nivel de confianza.

Sirve para comprobar en clase, con los datos de cada uno, que los métodos funcionan y para ver la diferencia entre ambos tipos de límite.

Antes de pulsar *Simular* la app muestra el tiempo estimado; durante el cálculo, el tiempo que queda. El botón cambia a *Detener* para cancelarla. Si k, n o B se salen de los [límites de cálculo](#límites-de-cálculo), no se simula y se explica por qué.

### ¿Cuántos registros más necesito?

![Registros necesarios](docs/img/registros_necesarios.png)

Calcula la carga máxima admisible, a la distancia y el PPV límite de la calculadora, en función del número de registros. Supone que la dispersión y la distribución de distancias escaladas se mantienen. Muestra cuánto se gana al ampliar la campaña de medidas y cuál es el máximo teórico con n → ∞.

### Diagnóstico del ajuste y registros atípicos

![Diagnóstico del ajuste](docs/img/diagnostico.png)

El diagnóstico incluye residuos frente a log₁₀ SD, gráfico Q-Q normal y distribución bootstrap de α. La tabla de registros señala:

- **Atípicos:** |t| > 3, con t el residuo estudentizado externo.
- **Influyentes:** distancia de Cook > 4/n.

Los registros se pueden excluir uno a uno o todos los señalados a la vez. Excluir un registro es una decisión técnica que hay que justificar: un error de medida, una voladura anómala u otro terreno.

### Comparación de exponentes de escala

Una tabla compara β = 1/2, β = 1/3 y β ajustado, con K, α, s, R² y AIC. El β ajustado cuenta como un parámetro más. Diferencias de AIC menores de 2 no distinguen los modelos.

### Exportar, informe y estudios

- **CSV:** curvas, tablas, datos con residuos y resultados de simulación. Usan `;` como separador y coma decimal, para Excel en español, e incluyen BOM UTF-8.
- **PNG y SVG:** cada gráfico. El SVG lleva los colores resueltos, así que se abre bien en Inkscape o Illustrator.
- **Informe para PDF:** abre un informe en formato A4 con parámetros, gráficos, tablas, diagnóstico y datos. Se guarda como PDF desde el diálogo de impresión del navegador.
- **Guardar estudio / Abrir estudio:** fichero `.json` con los datos, las opciones y los registros excluidos.
- **Autoguardado:** el último estudio se guarda en el navegador (`localStorage`) y se recupera al volver a abrir la página en el mismo navegador. *Volver al ejemplo* descarta el estudio guardado.

La app se adapta a pantallas de móvil y al modo oscuro del sistema.

<img src="docs/img/movil_oscuro.png" alt="Vista en móvil con modo oscuro" width="260">

### Límites de cálculo

> **Rama `x10` (experimental).** En esta rama todos los máximos de `main` están multiplicados por 10. El resto de esta sección describe los límites de `main`, que siguen siendo los recomendados.
>
> | Parámetro | Normal (x10) | Ampliado (x10) |
> |---|---|---|
> | Registros n (análisis y simulación) | 10 000 | 100 000 |
> | Fichero | 10 MB | 20 MB |
> | Réplicas B (análisis y simulación) | 20 000 | 100 000 |
> | B · n del análisis | ≤ 20 millones (≈1,5 s) | ≤ 1000 millones (≈1 min con la página bloqueada) |
> | Muestras k | 20 000 | 100 000 |
> | k · B · n de la simulación | ≤ 1000 millones (10 min o más) | ≤ 10 000 millones (varias horas) |

Todo se calcula en el navegador. Para que la página no se bloquee, la app limita el tamaño de los cálculos. Si un valor se sale del rango, **lo explica en pantalla**: en el análisis usa el valor permitido más cercano y lo avisa; en la simulación no la lanza y propone cómo ajustarla.

Los valores por defecto son los recomendados: **B = 2000** en el análisis y **k = 500, B = 500** en la simulación.

| Parámetro | Rango | Por qué |
|---|---|---|
| Registros válidos n | 4 a 1000 | Con 1000 registros el límite de tolerancia (cobertura 90 %, confianza 95 %, s = 0,2) ya está a un 3 % del de n → ∞; con 500, a un 5 %. Más registros apenas cambian el resultado. |
| Fichero de datos | hasta 1 MB | 1000 registros D, W, PPV ocupan unos 20 kB. |
| Réplicas bootstrap B | 200 a 2000 | Precisión de los percentiles: ver la tabla siguiente. Con B = 2000 el ruido del límite es del 0,6 % del PPV. Con menos de 200, el percentil del 95 % se apoya en menos de 10 réplicas. |
| Simulación: muestras k | 100 a 2000 | Error de simulación de la confianza (IC 95 %, en torno al 95 %): ±4,3 puntos con k = 100, ±1,9 con 500 y ±1,0 con 2000. |
| Simulación: tamaño n | 5 a 1000 | Con más registros los límites apenas cambian, y el coste crece con n. |
| Simulación: réplicas B | 200 a 2000 | En la simulación el ruido de cada percentil se promedia entre las k muestras, así que basta un B moderado. |
| Simulación: k · B · n | ≤ 100 millones | Hasta 1 min de cálculo en un ordenador medio. Por defecto (k = 500, B = 500, n = 36) son 9 millones, unos 3 s. |

**Precisión del bootstrap según B.** Con el ejemplo D, W, PPV (n = 36, cobertura 90 %, confianza 95 %), se repitió el análisis con 40 semillas para cada B. La tabla da la desviación típica del límite de tolerancia bootstrap-t, en % del PPV, debida solo al azar del remuestreo:

| B | 200 | 500 | 1000 | 2000 | 5000 | 10 000 |
|---|---|---|---|---|---|---|
| Centro de los datos | 2,2 % | 1,2 % | 1,1 % | 0,6 % | 0,4 % | 0,3 % |
| Extremo de SD pequeñas | 3,1 % | 2,2 % | 1,8 % | 1,2 % | 0,7 % | 0,5 % |

El efecto de tener solo 36 registros es mucho mayor: el límite de tolerancia queda un 20 % por encima del que se obtendría con n → ∞. Por eso B = 1000–2000 basta en la práctica. El límite de predicción bootstrap usa M = 5B combinaciones de réplica y residuo (mínimo 4000), así que su ruido también baja con B: un 0,6 % con B = 2000 (véase la explicación en [Bootstrap](#bootstrap)).

**Coste medido** en un procesador Xeon de 2,1 GHz con Chrome (recálculo completo con gráficos, tablas y curvas):

| n | B = 1000 | B = 2000 |
|---|---|---|
| 36 a 500 | 0,25 s | 0,3 s |
| 1000 | 0,8 s | 0,8 s |

Con los máximos (n = 1000, B = 2000) el análisis completo tarda menos de 1 s.

**Superar los límites (avanzado).** La casilla del mismo nombre, en *Modelo* y en *Verificación por simulación* (las dos van sincronizadas y se guardan con el estudio), amplía los límites para quien necesite más, siempre con un aviso de precaución:

| Parámetro | Normal | Ampliado |
|---|---|---|
| Registros n (análisis y simulación) | 1000 | 10 000 |
| Fichero | 1 MB | 2 MB |
| Réplicas B (análisis y simulación) | 2000 | 10 000 |
| B · n del análisis | — | ≤ 100 millones (≈7 s) |
| Muestras k | 2000 | 10 000 |
| k · B · n de la simulación | ≤ 100 millones (≈1 min) | ≤ 1000 millones (15 min o más) |

Con límites ampliados el análisis puede dejar la página sin responder varios segundos (el estudio se guarda solo, así que basta recargar si se bloquea). La simulación sigue troceada y se puede parar con *Detener*. En la simulación, cada muestra cuesta unos 3 ms más el remuestreo: unos 6 ms con n = 30 y B = 500, 60 ms con n = 300 y B = 1000, y 0,6 s con n = 1000 y B = 1000. La memoria no es el factor limitante: con estos tamaños el tiempo de cálculo lo es mucho antes.

## Fundamento estadístico

### Modelo

Con $x = \log_{10} SD$ e $y = \log_{10} PPV$, el modelo es lineal con error normal, es decir, PPV lognormal:

$$y = a + b\ x + \varepsilon, \qquad \varepsilon \sim N(0, \sigma^2), \qquad K = 10^{a}, \quad \alpha = -b$$

Se ajusta por mínimos cuadrados. Llamamos $s$ a la desviación típica residual, con $n-2$ grados de libertad, y $\hat y(x)$ a la ley media.

**β ajustado.** Se usa la regresión múltiple

$$\log_{10} PPV = c_0 + c_1 \log_{10} D + c_2 \log_{10} W,$$

de donde $\alpha = -c_1$ y $\beta = -c_2 / c_1$. Después, las bandas se calculan con ese β fijo.

### Predicción frente a tolerancia

Son dos preguntas distintas, y conviene tenerlo claro antes de elegir la curva de diseño:

| | Límite de **predicción** | Límite de **tolerancia** |
|---|---|---|
| Pregunta | ¿Qué valor no superará *el próximo* registro, con probabilidad nc? | ¿Qué valor no superará *al menos la proporción p* de todos los registros a esa distancia escalada, con confianza nc? |
| Garantía | En promedio sobre muestras: $P(PPV_{nuevo} \le L) = nc$ | Para tu muestra: $P\big(L \ge q_p\big) = nc$, con $q_p$ el cuantil p verdadero |
| Anchura | Menor | Mayor, porque da una garantía para la muestra concreta |
| Uso | Estimar el próximo registro | **Criterio de seguridad** |

Por defecto la app usa nc = 95 % y p = 90 %.

### Teoría normal (lognormal)

Con $h(x) = \frac{1}{n} + \frac{(x-\bar x)^2}{S_{xx}}$:

$$L_{pred}(x) = \hat y(x) + t_{nc,\ n-2}\  s\ \sqrt{1+h}$$

$$L_{tol}(x) = \hat y(x) + t'_{nc}\left(n-2,\ \delta\right) s\ \sqrt{h}, \qquad \delta = \frac{z_p}{\sqrt{h}}$$

Aquí $t'$ es el cuantil de la **t de Student no central** y $z_p$ el cuantil p de la normal estándar. Es el factor de tolerancia exacto para regresión lineal en un punto x. La app calcula la t no central por integración numérica sobre la distribución χ, y concuerda con `scipy.special.nctdtrit` con un error menor de 1e-8.

### Bootstrap

Se hacen B réplicas **por pares**: se remuestrean registros (x, y) con reemplazo y se reajusta la recta, de lo que salen $\hat y_b(x)$ y $s_b$. Las réplicas degeneradas, como todas las x iguales o un ajuste perfecto, se descartan.

**Predicción.** El error de un registro nuevo se aproxima por

$$e^{\ast} = \big(\hat y(x) - \hat y_b(x)\big) + \tilde r_j,$$

que suma la incertidumbre de la recta y la dispersión de un registro. Aquí $\tilde r_j = r_j/\sqrt{1-h_j}$ son los residuos corregidos por apalancamiento y centrados. El límite es $\hat y(x)$ más el percentil nc de $e^{\ast}$.

**Cuántos $e^{\ast}$ se usan y de qué depende su ruido.** Cada $e^{\ast}$ combina dos sorteos independientes: una réplica $b$ elegida al azar entre las B y un residuo $\tilde r_j$ elegido al azar entre los n. La app genera $M = 5B$ de estas combinaciones (como mínimo 4000), con la misma semilla para todas las distancias, y toma su percentil nc. Con B = 2000, por defecto, son 10 000.

El error de Monte Carlo de ese percentil depende de M, no directamente de B:

- La mayor parte de la variabilidad de $e^{\ast}$ viene del residuo, con varianza $s^2$. La de la recta, $\hat y - \hat y_b$, solo aporta del orden de $s^2 h$, donde $h \approx 1/n$ cerca del centro de los datos. Con B = 200 las réplicas ya describen bien ese término pequeño, y aumentar B apenas cambia la distribución de $e^{\ast}$.
- Lo que fija la precisión del percentil es cuántos valores de $e^{\ast}$ se ordenan, M. El error típico de un percentil p estimado con M valores es aproximadamente $\sqrt{p(1-p)/M}/f(q_p)$, donde $f(q_p)$ es la densidad de $e^{\ast}$ en ese percentil. Baja como $1/\sqrt{M}$: multiplicar M por 4 lo reduce a la mitad.

Por eso M crece con B: así la predicción bootstrap también gana precisión al subir B. Con un M fijo de 4000 (versiones anteriores), su ruido se quedaba en torno al 1,2 % fuese cual fuese B.

Con el ejemplo D, W, PPV (n = 36, s = 0,179, nc = 95 %), $e^{\ast}$ es casi normal con desviación típica de unos 0,18. Con M = 4000 la fórmula da un error típico de 0,006 en log₁₀ PPV, un 1,4 % del PPV. La tabla recoge lo medido con 40 semillas: desviación típica del límite de predicción bootstrap, en % del PPV, y tiempo del recálculo completo.

| B (M) | 1000 (5000) | 2000 (10 000) | 5000 (25 000) | 10 000 (50 000) |
|---|---|---|---|---|
| Centro de los datos | 1,2 % | 0,6 % | 0,5 % | 0,3 % |
| Extremo de SD pequeñas | 1,2 % | 0,8 % | 0,5 % | 0,4 % |
| Tiempo | 0,25 s | 0,30 s | 0,46 s | 0,78 s |

Con M = 4000 fijo, B = 2000 daba un 1,2 % y un 1,5 % en 0,25 s. Aun así, el ruido es pequeño frente a la incertidumbre de la propia muestra: con 36 registros, el límite de tolerancia queda un 20 % por encima del de n → ∞.

El límite de tolerancia bootstrap-t, en cambio, usa directamente los B valores $k_b$, uno por réplica, así que su ruido sí baja al aumentar B.

**Tolerancia: bootstrap-t.** Buscamos un factor $k$ tal que $\hat y + k\ s$ supere el cuantil verdadero $\mu + z_p\sigma$ con probabilidad nc. En el «mundo bootstrap», la muestra hace de población, así que su cuantil verdadero es $\hat y + z_p s$. Cada réplica necesitaría el factor

$$k_b = \frac{\hat y(x) + z_p\ s - \hat y_b(x)}{s_b}$$

para cubrirlo. El límite es $L_{tol} = \hat y(x) + k_{nc}\  s$, donde $k_{nc}$ es el percentil nc de los $k_b$.

Dividir por $s_b$ («estudentizar») es lo que hace que el método funcione también con muestras pequeñas. Recoge a la vez la incertidumbre de la recta y la de la propia dispersión $s$.

### De la curva a la carga máxima

Para la curva de diseño elegida $L(x)$, se resuelve $L(x^{\ast}) = \log_{10} PPV_{lím}$ por bisección, y se toma $SD^{\ast} = 10^{x^{\ast}}$. Entonces:

$$W_{máx}(D) = \left(\frac{D}{SD^{\ast}}\right)^{1/\beta}, \qquad D_{mín}(W) = SD^{\ast}\  W^{\beta}$$

### Atípicos e influencia

- **Residuo estudentizado externo:** $t_i = r_i / \big(s_{(i)}\sqrt{1-h_i}\big)$, donde $s_{(i)}$ es la desviación típica residual sin el registro i.
- **Distancia de Cook:** $D_i = \dfrac{r_i^2\  h_i}{2\  s^2 (1-h_i)^2}$.

### ¿Cuántos registros más?

Con teoría normal, se recalcula el límite de tolerancia para un n mayor manteniendo s, la media y la dispersión de las x. Después se resuelve SD\* por punto fijo. Es una estimación orientativa.

## Validación

### Confianza real alcanzada (simulación Monte Carlo)

**Planteamiento:**

- **Objetivo:** límite de tolerancia con cobertura p = 0,90 y confianza nc = 0,95.
- **Modelo verdadero:** la ley ajustada a `ejemplos/data_simul.txt`, con x remuestreadas de ese fichero.
- **Simulaciones:** 2000 por cada tamaño n, con B = 1000.

| n | Teoría normal | Bootstrap-t (esta app) | Bootstrap *convol* (versión anterior) |
|---:|---:|---:|---:|
| 10 | 0,949 | 0,974 | 0,661 |
| 15 | 0,956 | 0,969 | 0,737 |
| 20 | 0,954 | 0,963 | 0,770 |
| 30 | 0,946 | 0,953 | 0,815 |
| 50 | 0,951 | 0,955 | 0,886 |
| 100 | 0,953 | 0,957 | 0,956 |
| 200 | 0,950 | 0,953 | 0,988 |

**Resultados:**

- **Teoría normal:** alcanza el 95 % con cualquier n.
- **Bootstrap-t:** lo alcanza también, y es algo conservador con n < 20.
- **Bootstrap *convol* de la versión anterior:** su margen sobre la ley media es casi constante, en torno a ×2,45, con cualquier n:
  - con muestras pequeñas no llega al objetivo;
  - con muestras grandes lo supera: con el ejemplo original, n = 500, alcanza 0,99.

![Confianza real por simulación](validacion/simulacion/simulacion_tolerancia_p90_g95.png)

### Pruebas automáticas de la app

En [`validacion/pruebas/`](validacion/pruebas/) hay **92 comprobaciones automáticas**. Manejan la app en Chrome sin interfaz (Playwright) como lo haría un usuario y comparan cada resultado con un cálculo de referencia independiente en Python (numpy/scipy). Cubren:

- entrada de datos en todos los formatos y separadores;
- ajuste con todos los β y cambios de unidades;
- límites normales y bootstrap, este último frente a una referencia con B = 20 000;
- calculadora, curvas W–D, verificación por simulación y registros necesarios;
- atípicos, generador, exportaciones, estudios y autoguardado;
- robustez y sentido común: n = 5, n = 1000, duplicados, β extremos y pantallas de 360 px;
- límites de cálculo: B, n, fichero, simulación (k, n, B y k · B · n), botón *Detener*, casilla de límites ampliados y exactitud de los percentiles.

Una **prueba aleatoria** ([`fuzz.py`](validacion/pruebas/fuzz.py)) analiza además 60 conjuntos de datos con parámetros al azar en busca de incoherencias. El informe completo está en [`informe_pruebas.md`](validacion/pruebas/informe_pruebas.md).

## Reproducibilidad

- **Misma semilla, mismo resultado.** El bootstrap, el generador de datos y la verificación por simulación usan un generador pseudoaleatorio con semilla (mulberry32). Con los mismos datos, opciones y semilla, la app da exactamente los mismos límites.
- **Estudios guardables.** *Guardar estudio* crea un fichero `.json` con los datos, las opciones (β, confianza, cobertura, B, semilla) y los registros excluidos. Adjuntarlo a un trabajo permite que otra persona repita el análisis.
- **Informe completo.** El informe para PDF recoge los parámetros, los resultados, los gráficos, el diagnóstico y los datos empleados.
- **Simulación de la confianza real.** [`simulacion_cobertura.py`](validacion/simulacion/simulacion_cobertura.py) fija la semilla a partir de n, de modo que la tabla y el gráfico de [Validación](#validación) se regeneran exactamente con los comandos siguientes.
- **Versión del software.** Para citar un resultado conviene indicar la versión de la app (véase [Cómo citar](#cómo-citar)).

### Cómo reproducir la validación

Requisitos: Python 3.9 o superior.

```bash
pip install numpy scipy matplotlib playwright
playwright install chromium          # o usa tu Chrome: export CHROME=/ruta/a/chrome

# Pruebas de la app (unos minutos)
cd validacion/pruebas
python tests.py                      # 74 comprobaciones; resultados en salida/results.json
python fuzz.py                       # prueba aleatoria

# Simulación de la confianza real (larga: 2000 simulaciones por n)
cd ../simulacion
rm -f resultados.jsonl
for n in 10 15 20 30 50 100 200; do python simulacion_cobertura.py $n 2000 >> resultados.jsonl; done
python grafico_cobertura.py          # tabla y gráfico
```

## Limitaciones y supuestos

- **Independencia de los registros.** El bootstrap y la teoría normal tratan cada registro como independiente. Si una misma voladura se registra con varios geófonos, sus registros están correlacionados y **los límites salen demasiado estrechos**. Lo correcto sería remuestrear por voladura, y eso no está implementado.
- **Errores lognormales y homocedásticos.** Hay que revisarlo en el gráfico de residuos y en el Q-Q. El bootstrap relaja la normalidad, pero no la independencia.
- **β ajustado.** Las bandas se calculan con β fijo, sin incluir su incertidumbre.
- **Extrapolación.** Fuera del rango de distancias escaladas medido, los límites dependen solo del modelo. La app avisa, pero conviene no extrapolar.
- **Pocos registros.** Con n < 15 el bootstrap-t es inestable; la app avisa y recomienda la curva de teoría normal.
- **Frecuencia y tipo de estructura.** La app no tiene en cuenta la frecuencia dominante. El PPV límite debe elegirse según la norma aplicable, que suele depender de la frecuencia y del tipo de estructura.
- **Ventana de tiempo.** Los 8 ms por defecto son un ejemplo y deben ajustarse.
- **Registros necesarios.** Es una estimación: supone que s y el reparto de distancias se mantienen.

## Cambios respecto a la versión anterior

La versión de 2023 era un script de Python, `ppv_law_bootstrap.py`. Leía x = log₁₀ SD e y = log₁₀ PPV y calculaba las curvas de seguridad por bootstrap, con comparación lognormal. Esta versión la sustituye por completo:

| | Versión anterior (Python, 2023) | Esta versión (HTML, 2026) |
|---|---|---|
| Ejecución | Python con numpy, scipy y matplotlib | Navegador, sin instalación |
| Entrada | Solo log₁₀ SD y log₁₀ PPV | D, W, PPV · SD, PPV · log₁₀ · ln |
| Exponente β | Fijado antes, fuera del programa | 1/2, 1/3, libre o ajustado a los datos |
| Predicción | Teoría normal y bootstrap | Teoría normal y bootstrap (residuos corregidos por apalancamiento) |
| Tolerancia | Teoría normal y bootstrap *convol* | Teoría normal y **bootstrap-t** |
| Diseño | — | Carga máxima y distancia mínima por ventana de tiempo; curvas W–D |
| Comprobación | — | Verificación por simulación, diagnóstico, atípicos y registros necesarios |
| Salidas | Gráficos en pantalla | CSV, PNG, SVG, informe PDF y estudios guardables |

**Por qué se sustituyó *convol*.** Su límite de tolerancia sale de un percentil calculado sobre muestras de tamaño fijo (`n_points`), así que el margen apenas depende del número de registros. Con el ejemplo del repositorio (n = 500) es correcto, e incluso conservador. Con campañas pequeñas, que son las habituales, la confianza real queda muy por debajo de la nominal (tabla de [Validación](#validación)). Bootstrap-t la mantiene en el 95–97 % para n entre 10 y 200.

El código anterior sigue disponible en el historial de git del repositorio: el último commit de esa versión es `c3bc77f`. Su fichero de datos de ejemplo se conserva en `ejemplos/data_simul.txt`.

## Estructura del repositorio

```
├── index.html                  ← la aplicación (un solo fichero, ~100 KB)
├── README.md
├── CITATION.cff                ← datos para citar el repositorio
├── LICENSE                     ← MIT
├── ejemplos/
│   ├── ejemplo_tema10.txt      ← 20 registros (D, W, PPV) del ejemplo de los apuntes; se carga por defecto
│   ├── datos_D_W_PPV.txt       ← 36 registros simulados (D, W, PPV)
│   └── data_simul.txt          ← 500 registros en log₁₀ (ejemplo de la versión anterior)
├── docs/img/                   ← logo y capturas de este README
└── validacion/
    ├── pruebas/                ← 74 pruebas automáticas (Playwright + numpy/scipy) e informe
    └── simulacion/             ← simulación de la confianza real, resultados y gráfico
```

## Detalles técnicos

- **Lenguaje:** HTML, CSS y JavaScript puro, sin librerías ni dependencias, en un solo fichero.
- **Gráficos:** SVG generado desde JavaScript, sin bibliotecas de gráficos.
- **Funciones numéricas** implementadas en la propia página:
  - logaritmo de la función gamma, función de error, normal y su inversa;
  - t de Student y t no central, con su inversa;
  - mínimos cuadrados simple y múltiple;
  - cuantiles;
  - generador pseudoaleatorio con semilla (mulberry32), para que los resultados sean reproducibles.
- **Rendimiento:** con B = 2000 y pocos registros, un ajuste completo tarda unos 0,3 s; con el máximo de n = 1000 y B = 2000, menos de 1 s. Los percentiles se calculan por selección rápida (O(n), mismo resultado que ordenar) y las raíces de cada curva se memorizan. Véanse los [límites de cálculo](#límites-de-cálculo).
- **Para pruebas:** la página expone un gancho de solo lectura, `window.__ley`, con el estado interno del cálculo.
- **Navegadores:** probada en Chrome. Usa funciones CSS recientes (`color-mix`), disponibles en las versiones actuales de Chrome, Edge, Firefox y Safari.

## Repositorio relacionado

[**Blasting_Vibration_Frequency**](https://github.com/FGBASTANTE/Blasting_Vibration_Frequency) ([DOI 10.5281/zenodo.25018208](https://doi.org/10.5281/zenodo.25018208)) es una app del mismo autor que analiza cada registro de vibración: PPV, frecuencia principal (semiperiodo) y dominante (FFT), PPV por bandas y criterio de daños UNE 22381 o DIN 4150-3.

Las dos apps cubren pasos sucesivos del estudio de vibraciones:

| Frecuencia de vibración | Esta app |
|---|---|
| Analiza cada registro: PPV, frecuencia y criterio de daño. | Relaciona la PPV de muchos registros con la distancia D y la carga por ventana de tiempo W. |

La PPV de cada registro obtenida con aquella app, junto con su distancia y su carga, forma una fila `D, W, PPV` de la tabla que lee esta (véase [Datos de entrada](#datos-de-entrada)). Con la ley ajustada aquí se predice la PPV en un punto, y con la otra se analizan la frecuencia asociada y el criterio de daño.

## Cómo citar

Si utiliza este software en un trabajo docente o de investigación, cítelo con los datos de [`CITATION.cff`](CITATION.cff). GitHub los ofrece en formato APA y BibTeX con el botón «Cite this repository» de la columna derecha.

> García Bastante, F. (2026). *Ley de propagación de vibraciones con bootstrap: herramienta docente y de investigación (Vibration_Attenuation_Law_Bootstrap)* (versión 2.0.0) [Software]. https://github.com/FGBASTANTE/Vibration_Attenuation_Law_Bootstrap

<!-- PENDIENTE: cuando Zenodo asigne los DOI, añada «Zenodo. https://doi.org/10.5281/zenodo.XXXXXXXX» a la cita anterior, el DOI común (YYYYYYYY) en una frase aparte, y las líneas publisher, doi y url al BibTeX. -->

```bibtex
@software{garcia_bastante_2026_ppv_bootstrap,
  author  = {García Bastante, Fernando},
  title   = {Ley de propagación de vibraciones con bootstrap: herramienta docente y de investigación (Vibration\_Attenuation\_Law\_Bootstrap)},
  version = {2.0.0},
  year    = {2026},
  url     = {https://github.com/FGBASTANTE/Vibration_Attenuation_Law_Bootstrap}
}
```

## Autoría y licencia

Fernando García Bastante ([ORCID 0000-0003-1974-1549](https://orcid.org/0000-0003-1974-1549)). CINTECX, Universidade de Vigo · GESSMin · Escola de Enxeñaría de Minas e Enerxía.

Código para **uso docente y de investigación**, distribuido bajo la [licencia MIT](LICENSE): se puede usar, copiar, modificar y redistribuir libremente, manteniendo el aviso de copyright, y se ofrece sin garantía de ningún tipo.
