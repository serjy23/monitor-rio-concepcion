# Resultados (2027-01-01)

Según [PROTOCOLO.md](PROTOCOLO.md). Errores en cm (MAE), **sin lluvia futura** salvo indicación.

## Hipótesis
| | Resultado |
|---|---|
| **H1** La mezcla supera a la regresión lineal | **Se confirma en el conjunto de los días**, con ventaja chica: 0,3 cm a 3 días, 0,9 a 7 y 2,1 a 15 (Holm p = 0,006). Con nivel alto no hay diferencia demostrable |
| **H2** El híbrido supera a la mezcla en nivel alto | **No se confirma** (Holm p = 0,13; 1,0; 1,0) |
| **H3** El rango adaptativo cubre mejor | **Parcial.** Cubre 80 % contra 76 % del fijo, pero es más ancho, desde 5 días tiene peor puntaje de intervalo y en la crecida de 2026 su ancho (8,5 m a 7 días) no es utilizable |
| **H4** Los fenómenos climáticos mejoran el pronóstico estacional | **No se confirma** (−0,6 cm a 1–3 meses y −1,9 cm a 4–6 meses; Holm p = 0,78) |

## 1990–2025
| Situación | Días | Persistencia | Tendencia | Lineal | Mezcla | Híbrido |
|---|---|---|---|---|---|---|
| Todos | 3 | 9,4 | 6,6 | 6,0 | 5,7 | 5,7 |
| Todos | 7 | 19,6 | 16,4 | 14,8 | 13,9 | 14,2 |
| Todos | 15 | 34,5 | 32,1 | 29,3 | 27,3 | 28,2 |
| Alto en subida | 3 | 16,7 | 9,5 | 8,9 | 9,5 | 9,2 |
| Alto en subida | 7 | 31,5 | 25,2 | 22,6 | 23,9 | 23,7 |
| Alto en subida | 15 | 47,5 | 46,7 | 39,7 | 43,7 | 41,8 |

## Crecida de 2026 (nivel ≥ 5,50 m, entrenamiento hasta 2025)
| Días | Casos | Persistencia | Tendencia | Lineal | Mezcla | Híbrido | Lineal con lluvia observada | Mezcla con lluvia observada |
|---|---|---|---|---|---|---|---|---|
| 3 | 30 | 42,5 | 18,2 | 16,3 | 17,8 | 18,9 | 14,8 | 14,3 |
| 7 | 26 | 94,2 | 62,7 | 60,0 | 77,4 | 99,7 | 52,0 | 56,2 |
| 10 | 23 | 134,1 | 98,2 | 103,0 | 141,9 | 161,1 | 86,5 | 90,0 |
| 15 | 18 | 210,2 | 165,0 | 183,6 | 253,3 | 271,2 | 156,4 | 177,1 |

Es una sola crecida: no admite pruebas de significancia. Todos los métodos subestimaron la subida. A 10 y 15 días, sin lluvia futura, la mezcla fue peor que suponer que el nivel no cambia.

## Aviso de cruce de 5,50 m (1990–2025)
A 7 días la mezcla detecta 38 de 125 casos (30 %) con 17 % de falsas alarmas; la lineal, 45 de 125 (36 %) con 36 %. Ninguna detecta ni la mitad. Son días, no crecidas independientes.

## Aporte de los datos
Aguas arriba es lo que más aporta (quitarlo empeora 0,9 cm a 7 días y 1,6 a 15). La lluvia pasada aporta 0,45 cm. Rosario y Asunción no aportan en promedio y, con el río alto en subida, quitarlas mejoró el error (exploratorio, sin corregir por comparaciones múltiples).

## Fenómenos climáticos
Hubo crecida (≥ 5,50 m entre enero y julio) en 6 de 11 años posteriores a Niño 3.4 ≥ 1,0 °C y en 16 de 58 del resto (Fisher p = 0,15).

## Notas
- `analisis.py` se escribió con la corrida en marcha y se probó con datos inventados antes de abrir los resultados.
- Después de registrar el protocolo solo se agregó a `evaluacion.py` el guardado de tareas para poder retomar.
- El protocolo no fijó qué ancho usar cuando el rango adaptativo pide más cobertura que todo lo visto. Se usó el error máximo ampliado 50 %, y eso explica parte de su ancho excesivo.
- `resultados/pronosticos.csv.gz` (7 MB) no está en el repositorio: se regenera con `evaluacion.py` en unos 30 minutos. Luego se corren `analisis.py` y `estacional.py`.
- Todo lo que se pruebe a partir de estos resultados es exploratorio y debe declararse así.

---

# Resultados de la ampliación 2 (2027-01-01)

Con la serie corregida. Errores en cm (MAE), sin lluvia futura.

| | Resultado |
|---|---|
| **H1** (repetida) | **Se confirma**: −0,3, −0,8 y −1,8 cm a 3, 7 y 15 días (Holm p = 0,006) |
| **H2** (repetida) | **No se confirma** (Holm p = 1,0) |
| **H5** Afluentes | **Se confirma, con efecto chico**: la lluvia del Apa y el Aquidabán baja el error de la mezcla con el río en subida 0,06, 0,67 y 0,35 cm a 3, 7 y 15 días (Holm p = 0,032, 0,003 y 0,008). En el lineal no hay mejora demostrable |
| **H6** Crecidas nunca vistas | **Se confirma a 7 y 15 días** (+0,51 y +1,59 cm de deterioro extra de la mezcla; Holm p = 0,006), **no a 3** (p = 0,18) |

Corregir Vallemí cambió poco el error de la mezcla (menos de 0,5 cm en el conjunto de los días de 1990–2025) y no mejoró la crecida de 2026 (mezcla a 7 días: 77,4 antes, 79,3 después).

## H6: nueve estaciones, 28 años con crecida
Días con nivel alto y en subida (exploratorio; la medida principal es nivel alto):

| Plazo | Lineal: control | Lineal: nunca vista | Mezcla: control | Mezcla: nunca vista |
|---|---|---|---|---|
| 3 | 5,5 | 5,8 | 5,3 | 5,8 |
| 7 | 13,3 | 14,5 | 12,4 | 14,7 |
| 15 | 28,6 | 31,6 | 26,8 | 33,8 |

A 15 días la ventaja se invierte: con crecidas conocidas la mezcla gana por 2,1 cm (IC −4,1 a 0,1); sin ellas pierde por 2,2 cm (IC 0,4 a 4,4). En la medida principal (todo nivel alto) la mezcla pierde su ventaja, pero no queda peor que el lineal.

El deterioro no es igual en todos lados: es mayor en Concepción, Fuerte Olimpo, Rosario y Vallemí. En Alberdi y Villeta ocurre lo contrario, al menos en algún plazo.

![Figura 1](figuras/fig1_crecidas_nunca_vistas.png)

## Crecida de 2026 en Concepción, nivel ≥ 5,50 m (una sola crecida, sin pruebas de significancia)
| Plazo | Mezcla | + lluvia de afluentes | + caudal simulado | Lineal | Lineal + caudal simulado |
|---|---|---|---|---|---|
| 3 | 18,2 | 16,5 | 14,8 | 16,5 | 14,6 |
| 7 | 79,3 | 69,5 | 64,0 | 60,7 | 53,0 |
| 15 | 254,5 | 235,6 | 208,6 | 186,3 | 172,4 |

## Límites
- Las estaciones comparten río y crecidas: el remuestreo es por año, no por estación.
- El subconjunto "supera lo visto" de las tablas se define con el nivel que finalmente ocurrió; solo describe.
- El caudal simulado (GloFAS) y la lluvia son productos de reanálisis. En tiempo real estarían disponibles con otra calidad.
- Las columnas "caudal simulado" incluyen también la lluvia de afluentes.
