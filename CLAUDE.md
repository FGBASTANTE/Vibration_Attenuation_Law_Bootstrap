# CLAUDE.md

Instrucciones para Claude (y cualquier colaborador) en este repositorio.

## Qué es

App web docente y de investigación para ajustar la ley de propagación de vibraciones
por voladuras, PPV = K · (D / W^β)^(−α), con límites de predicción y de tolerancia
(teoría normal y bootstrap-t) y la carga máxima por ventana de tiempo.
Autor: Fernando García Bastante (CINTECX, Universidade de Vigo).

## Idioma y estilo

- Todo en **español**: interfaz, mensajes, README, comentarios, commits y PR.
- En la interfaz, **coma decimal** y punto de miles (0,292; 1.000.000.000). Las pruebas
  leen los números de la interfaz con ese formato: no lo cambies.
- Notación de la ley: K, α, β, s (desviación típica residual en log₁₀), D, W, PPV, SD = D/W^β.
- Mensajes de commit breves, en español, que digan qué cambia
  (p. ej. «Límites de cálculo para no saturar el navegador»).
- Trabaja en una rama y abre un pull request; no hagas push directo a `main`.

## Arquitectura (no romper)

- **Un solo fichero, `index.html`**, con HTML, CSS y JavaScript puro. Sin librerías,
  sin dependencias ni paso de compilación. Debe funcionar con doble clic y sin conexión
  (la única petición externa es la fuente Literata, con Georgia de reserva).
- Gráficos en SVG generados desde JavaScript; funciones numéricas propias
  (gamma, t no central, MCO, cuantiles…).
- **Reproducibilidad:** todo lo aleatorio usa mulberry32 con semilla. Misma semilla,
  mismo resultado: no introduzcas `Math.random()`.
- **`window.__ley`** es el gancho de solo lectura que usan las pruebas
  (`R`, `solve`, `getState`, `setState`, `needData`, `simLast`…). Si cambias nombres o
  estructuras internas, mantén el gancho o actualiza `validacion/pruebas/` a la vez.
- **Límites de cálculo fijados por el autor:** n ≤ 1000, B ≤ 2000 (2000 por defecto),
  k ≤ 2000 en la simulación, y k · B · n ≤ 10⁹ con la casilla «Superar los límites».
  No los cambies sin que el autor lo pida.

## Pruebas

```bash
pip install numpy scipy playwright
playwright install chromium        # o: export CHROME=/ruta/a/chrome
cd validacion/pruebas
python tests.py                    # 92 comprobaciones; termina con código 1 si alguna falla
python fuzz.py                     # prueba aleatoria (opcional)
```

- Ejecuta `tests.py` antes de proponer cualquier cambio en `index.html` (tarda ~2 min).
  El CI (`.github/workflows/pruebas.yml`) lo repite en cada pull request.
- Cada valor numérico se contrasta con una referencia independiente en numpy/scipy.
  Si añades una función o un cálculo, añade su comprobación en `tests.py` con el mismo
  patrón (`check('Xn', 'descripción', condición, detalle)`).
- Al cambiar el número de comprobaciones, actualiza el recuento en
  `validacion/pruebas/informe_pruebas.md` y en el `README.md`.
- La simulación de `validacion/simulacion/` es larga: no la relances salvo que se pida.

## Documentación y publicación

- `README.md`: mantener el aviso de **uso docente y de investigación** (no sustituye un
  estudio conforme a norma, p. ej. UNE 22381) y actualizar las capturas de `docs/img/`
  si cambia la interfaz de forma visible.
- `CITATION.cff`: al publicar una versión, actualizar `version` y `date-released`.
  El DOI de Zenodo aún está pendiente (comentario `PENDIENTE` en el README).
- Los datos de `ejemplos/` son simulados, salvo `ejemplo_tema10.txt` (ejemplo de los
  apuntes, cargado por defecto).
