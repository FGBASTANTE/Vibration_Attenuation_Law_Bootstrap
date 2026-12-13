# Plan de pruebas y auditoría: Ley de propagación de vibraciones (HTML)

Fecha: 6 de diciembre de 2026. Versión auditada y corregida: la de `index.html` en este repositorio (repetido el 7 de diciembre de 2026: 74 de 74; ampliado el 13 de diciembre de 2026 con los límites de cálculo: 92 de 92).

## Resultado

- **92 comprobaciones automáticas** (74 originales y 18 de límites de cálculo, sección L). La primera pasada encontró **10 debilidades reales** (y algunos falsos fallos del propio test, ya corregidos). Tras las correcciones pasan **74 de 74**, sin ningún error de JavaScript; con la sección L, **92 de 92**.
- **Prueba aleatoria masiva:** 60 conjuntos de datos con n, σ, α, β, confianza y cobertura al azar. No apareció ninguna incoherencia. Sí se detectó una debilidad de método: **el bootstrap-t es inestable con n < 15**.
- **Referencias de cálculo:** numpy/scipy para el ajuste y los límites normales, y un bootstrap independiente en Python con B = 20 000.

## Cómo se prueba

- **Ejecución:** la página se abre en Chrome sin interfaz (Playwright) y se maneja como lo haría un usuario: se escriben los datos, se cambian controles, se pulsan botones y se descargan ficheros.
- **Valores internos:** se leen mediante un gancho de solo lectura (`window.__ley`) que no modifica nada.
- **Comparación:** cada valor se compara con un cálculo de referencia independiente en Python.
- **Ficheros en `validacion/pruebas/`:**
  - `harness.py`: utilidades comunes.
  - `tests.py`: las 92 comprobaciones.
  - `fuzz.py`: la prueba aleatoria.
  - `salida/`: descargas de prueba y resultados (`results.json`, `fuzz.json`); se crea al ejecutar.

## Plan de pruebas y resultados

### A. Entrada de datos (12)
| Id | Qué se comprueba | Resultado |
|---|---|---|
| A1 | Los formatos SD/PPV, log₁₀ y ln dan exactamente el mismo ajuste que D, W, PPV | OK (diferencia < 1e-8) |
| A2 | Separadores «;» con coma decimal, «,», espacios; columnas reordenadas (PPV;carga;dist); sin cabecera; comentarios, líneas vacías, CRLF | OK (6 variantes) |
| A3 | Filas no numéricas y valores ≤ 0 se ignoran y se informa | OK |
| A4 | Menos de 4 registros: mensaje, sin cálculo | OK |
| A5 | Formato D, W, PPV con un fichero de 2 columnas | **Fallaba** (mensaje engañoso «hacen falta 4 registros»). Corregido |
| A6 | Formato log con datos en unidades naturales | **Fallaba** (sin aviso y gráficos con NaN). Corregido |

### B. Ajuste (9)
| Id | Qué se comprueba | Resultado |
|---|---|---|
| B1 | MCO con β = 1/2, 1/3 y libre = numpy | OK (< 1e-10) |
| B2 | β ajustado (regresión múltiple) = numpy | OK |
| B3 | AIC de la tabla de comparación | OK |
| B4 | Cambio de unidades (D en mm, PPV en m/s): α y s invariantes, K se transforma bien | OK |
| B5 | El orden de las filas no cambia el resultado | OK |
| B6 | β ajustado cuando W no varía (β no identificable) | **Fallaba** (usaba β = 1/2 en silencio). Corregido |
| B7 | Todas las SD iguales | **Fallaba** (NaN en todo). Corregido |
| B8 | Pendiente positiva: aviso | OK |

### C. Límites de predicción y tolerancia (11)
| Id | Qué se comprueba | Resultado |
|---|---|---|
| C1 | Límites normales = scipy en 5 puntos (incluida extrapolación) y 5 combinaciones de confianza y cobertura | OK (error máximo 8e-9) |
| C2 | Tolerancia con cobertura 50 % = límite de confianza de la media | OK |
| C3 | Subir la confianza sube todos los límites; subir la cobertura sube la tolerancia y no la predicción | OK |
| C4 | El margen es mínimo en el centro de los datos y crece en los extremos | OK |
| C5 | Bootstrap de la app frente a la referencia Python (B = 20 000): diferencia < 5 % | OK (< 1 %) |
| C6 | Misma semilla, mismo resultado; otra semilla, diferencia pequeña | OK |
| C7 | Con n = 500 (repositorio), bootstrap-t ≈ teoría normal | OK (< 0,5 %) |

### D. Calculadora (6)
| Id | Qué se comprueba | Resultado |
|---|---|---|
| D1 | Para las 5 curvas, la curva pasa por el PPV límite y W máx, D mín y la tabla son coherentes entre sí | OK |
| D2 | Sentido común: la ley media admite más carga que cualquier límite | OK |
| D3 | W máx crece con la distancia y con el PPV límite | OK |
| D4 | PPV límite fuera del rango de datos: aviso de extrapolación | OK |
| D5 | PPV límite 0 o vacío | OK |
| D6 | La ventana de tiempo aparece en las etiquetas | OK |

### E–G. Carga–distancia, verificación por simulación y registros necesarios (6)
| Id | Qué se comprueba | Resultado |
|---|---|---|
| E1 | Umbrales separados con «;», espacios, coma decimal y texto inválido | OK |
| E2 | La curva W–D coincide con la calculadora | OK |
| F1 | Verificación (k = 1500): los 4 métodos alcanzan el 95 % (± error de simulación) | OK (94,1–95,4 %) |
| F2 | Verificación con n = 12 y SD remuestreadas | OK (tolerancia normal 95,3 %) |
| G1 | Registros necesarios: para el n actual coincide con la calculadora | OK |
| G2 | La carga admisible crece con n | OK |

### H. Atípicos (4)
| Id | Qué se comprueba | Resultado |
|---|---|---|
| H1 | t estudentizado externo y distancia de Cook = fórmulas de referencia | OK |
| H2 | Un atípico sembrado (PPV × 10) queda señalado | OK |
| H3 | Excluir registros = ajustar sin ellos | OK |
| H4 | Las exclusiones se borran al cambiar los datos | OK |

### I. Generador de datos (4)
| Id | Qué se comprueba | Resultado |
|---|---|---|
| I1 | Media de 40 simulaciones: el ajuste recupera log K, α y β sin sesgo | OK (α 1,565 ± 0,014; β 0,443 ± 0,011) |
| I2 | Error t de Student: desviación ≈ σ y colas pesadas | OK |
| I3 | Proporción de atípicos +3σ | OK (0,063 ± 0,021 con 1000 puntos, esperado 0,050) |
| I4 | «Deshacer» restaura exactamente los datos | OK |

### J. Exportación y estudios (7)
| Id | Qué se comprueba | Resultado |
|---|---|---|
| J1–J2 | CSV de curvas y de datos: filas, separador, coma decimal y valores | OK |
| J3 | SVG: XML válido y sin variables CSS sin resolver | **Fallaba** (dejaba `var(--…)` en los atributos; se veía bien en el navegador pero podía fallar en Inkscape o Illustrator). Corregido |
| J4 | PNG válido | OK |
| J5 | Informe: todas las secciones, sin «undefined» ni «NaN» | OK |
| J6 | Guardar y abrir un estudio restaura exactamente el estado | OK |
| J7 | Autoguardado tras recargar | **Débil**: se perdían los cambios de los últimos 0,6 s antes de cerrar. Corregido (se guarda también al cerrar o al ocultar la página) |

### K. Robustez y sentido común (11)
| Id | Qué se comprueba | Resultado |
|---|---|---|
| K1 | n = 1000 (máximo) | OK (0,8 s) |
| K2 | Extremos: confianza 50 %, cobertura 50 %, B = 100 (se recorta a 200 con aviso) | OK |
| K3 | β libre = 0 | **Fallaba** (se cambiaba a 0,5 en silencio). Ahora avisa |
| K4 | Registros duplicados | **Fallaba** (sin aviso; inflan n y estrechan los límites). Ahora avisa |
| K5–K6 | Ajuste pobre (R² < 0,5), α fuera de 1–2,5 o β poco habitual | Añadidos avisos |
| K7 | Sin desbordamiento horizontal a 360 y 720 px, en modo claro y oscuro | OK |
| K9 | n = 5 | **Fallaba gravemente**: la página se colgaba. Algunas réplicas bootstrap con solo 2 puntos distintos daban s_b = 0 y un límite infinito, y el dibujo de ejes entraba en un bucle infinito. Corregido |
| K10 | Unidades poco habituales (D en km) | OK |
| K8 | Ningún error de JavaScript en toda la batería | OK (antes había errores con NaN) |

### L. Límites de cálculo (18)
| Id | Qué se comprueba | Resultado |
|---|---|---|
| L1 | B = 50 000 y B = 50: se usan 2000 y 200, con aviso | OK |
| L2 | n = 1000 y B = 2000 (máximos): cálculo completo | OK (0,8 s) |
| L4 | n = 1001: no se calcula y se explica el máximo | OK |
| L5 | El percentil por selección rápida es idéntico a `numpy.quantile` | OK (diferencia 0) |
| L6 | La raíz memorizada de cada curva es estable y su residuo ≈ 0 | OK |
| L7–L9 | Simulación con k = 50 (rango 100–2000), con k · B · n excesivo o con n = 3000: no se lanza, se explica y se propone un k válido | OK |
| L10–L11 | Estimación de tiempo visible; el botón *Detener* cancela la simulación | OK |
| L12 | Generador con 1001 puntos: rechazado con el rango permitido | OK |
| L13 | B = 2000 por defecto; casilla «Superar los límites» desmarcada | OK |
| L14 | Con la casilla: n = 1001 y B = 5000 se calculan, con aviso de precaución | OK |
| L15 | El estudio guardado incluye la casilla | OK |
| L16–L17 | Con la casilla: k · B · n = 2·10⁹ se rechaza (tope 10⁹); 5·10⁸ se permite con aviso y tiempo estimado | OK |
| L18 | Al desmarcar la casilla (desde la simulación) vuelven los límites normales | OK |

## Debilidades encontradas y cómo quedan

1. **Bloqueo con muy pocos datos (n = 5).** Grave. Las réplicas bootstrap degeneradas (2 puntos distintos, ajuste perfecto, s_b = 0) daban un límite infinito y un bucle infinito al dibujar los ejes. Ahora se descartan las réplicas degeneradas, en la app y en la verificación por simulación, y el dibujo de ejes está protegido.
2. **El bootstrap-t es inestable con n < 15** (prueba aleatoria). Para n entre 5 y 10, su margen fue en mediana 1,3 veces el normal y llegó a 11 veces en algún caso. Con n de 15 a 30 la mediana fue 1,02 y con n ≥ 50 fue 1,00. Ahora, con menos de 15 registros, la app recomienda la curva de teoría normal. La causa es intrínseca al método: con tan pocos datos, s_b varía mucho entre réplicas.
3. **β ajustado no identificable** (W constante o ligado a D). Antes se usaba β = 1/2 en silencio; ahora se avisa. También se avisa si el β ajustado sale fuera de 0,1–1,5.
4. **Formato equivocado.** Ahora hay un mensaje claro si faltan columnas, un aviso si sobran, un aviso si hay muchos valores ≤ 0 («¿están en logaritmos?») y un aviso si en formato log aparecen valores imposibles.
5. **SD todas iguales.** Antes producía NaN en todo; ahora sale un mensaje y no se calcula.
6. **Avisos de sentido común nuevos**, en un recuadro visible bajo la ley: duplicados, R² bajo, α fuera de 1–2,5, β libre ≤ 0 o poco habitual, pendiente positiva y pocos registros.
7. **SVG** exportado con colores resueltos, compatible con editores vectoriales.
8. **Autoguardado** también al cerrar la página.
9. **Gráfico de registros necesarios** protegido frente a datos absurdos: muestra un mensaje en lugar de dibujar valores NaN.
10. **Bloqueo del navegador con B grande** (13 de diciembre de 2026). Con B = 20 000 cada recálculo congelaba la página unos 20 s, porque la calculadora resolvía 54 veces cada curva y ordenaba las B réplicas en cada paso. Ahora cada raíz se memoriza y el percentil se obtiene por selección rápida. El resultado es idéntico y el cálculo, de 5 a 20 veces más rápido. Además hay límites: n ≤ 1000, B ≤ 2000, k ≤ 2000 y k · B · n ≤ 10⁸ en la simulación, ampliables con aviso hasta n, B, k ≤ 10 000 y k · B · n ≤ 10⁹ (sección L). La prueba I3 usa ahora 1000 puntos y una tolerancia de 3 errores típicos.

## Limitaciones que siguen (no son errores)

- **β ajustado:** las bandas se calculan con β fijo, sin su incertidumbre.
- **Registros no independientes:** el bootstrap trata cada registro como independiente. Si una voladura se registra con varios geófonos, las bandas salen demasiado estrechas; la solución es el bootstrap por voladura, que está pendiente.
- **Registros necesarios:** es un cálculo aproximado. Supone que s y la distribución de las SD se mantienen al añadir datos.
