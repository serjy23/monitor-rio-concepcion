# Protocolo de evaluación (versión 1, 2027-01-01)

Escrito antes de ejecutar `evaluacion.py`. Todo cambio posterior se anota al final, con fecha y motivo.

## Pregunta
¿Cuánto mejora un modelo de aprendizaje automático el pronóstico del nivel del río Paraguay en Concepción, de 1 a 15 días, frente a métodos simples, y qué ocurre ante una crecida que supera todo lo registrado?

## Hipótesis
- **H1.** La mezcla actual (lineal robusto + HistGB + XGBoost) tiene menor error absoluto medio (MAE) que una regresión lineal con las mismas estaciones.
- **H2.** Un modelo lineal de propagación con corrección por árboles ("híbrido") tiene menor MAE que la mezcla en niveles altos (≥ 5,50 m).
- **H3.** Un rango adaptativo mantiene mejor la cobertura nominal del 80 % que un rango fijo por régimen.

Comparaciones principales: H1 y H2 a 3, 7 y 15 días. El resto es exploratorio.

## Datos
Nivel diario (DMH) y lluvia diaria de reanálisis y pronóstico (Open-Meteo), congelados en `datos/` con su huella SHA-256.

## Diseño
- **Solo hacia adelante.** Prueba 1990–2025 en bloques de 4 años. Cada bloque se pronostica con modelos entrenados únicamente con objetivos ya observados al comenzar el bloque.
- **Examen 2026.** Entrenamiento hasta el 31/12/2025 y prueba sobre 2026. Se informa aparte.
- **Horizontes:** 1, 3, 5, 7, 10 y 15 días.
- **Lluvia futura, dos escenarios:** observada (límite optimista) y ninguna (límite pesimista). Las hipótesis se evalúan **sin** lluvia futura, porque es lo único que se podía conocer en todo el período.

## Métodos
1. Persistencia: el nivel no cambia.
2. Tendencia: regresión lineal con los cambios recientes de Concepción.
3. Lineal: regresión robusta (Huber) con todas las estaciones y la lluvia.
4. Mezcla: modelo en uso, sin cambiar sus parámetros.
5. Híbrido: el modelo 3 más un HistGB entrenado sobre sus residuos, con los mismos parámetros que el HistGB de la mezcla.

## Medidas
MAE, RMSE, NSE y KGE sobre el nivel, y habilidad frente a la persistencia. Se informan para todos los días, para nivel alto (≥ 5,50 m) y para nivel alto en subida (más de 3 cm en 3 días).
Aviso de cruce de 5,50 m estando por debajo: proporción detectada y proporción de falsas alarmas.
Rango del 80 %: cobertura, ancho medio y puntaje de intervalo.

## Incertidumbre
Remuestreo por años completos (2.000 repeticiones, intervalo del 95 %), porque los días de una misma crecida no son independientes. Una diferencia se declara solo si su intervalo no incluye el cero. Las seis comparaciones principales se corrigen con Holm.

## Rangos
- Fijo: cuantiles 10 y 90 de los errores de bloques anteriores, por régimen.
- Adaptativo: conforme adaptativo con los últimos 730 errores ya conocidos y paso 0,02. Ningún error se usa antes de la fecha en que se habría conocido.
Ambos se evalúan desde 1994.

## Aporte de los datos
Se quita un grupo por vez (aguas arriba, aguas abajo, lluvia, época del año) y se mide el cambio de MAE a 3, 7 y 15 días.

## Limitaciones conocidas de antemano
- Los parámetros de la mezcla se eligieron mirando nueve crecidas, varias dentro del período de prueba. El resultado de la mezcla puede ser optimista.
- La crecida de 2026 ya se miró en pruebas anteriores: no es un examen a ciegas.
- La lluvia es de reanálisis, no de pluviómetros.
- El "híbrido" es estadístico. No resuelve ecuaciones hidráulicas.

---

# Ampliación 1 (2027-01-01): fenómenos climáticos a escala de meses

Agregada con la evaluación principal en curso y **sin haber visto sus resultados**. Motivo: El Niño y el Atlántico actúan a través de la lluvia de varios meses. A 15 días su efecto ya está en los niveles y la lluvia observados, pero a escala estacional podrían aportar información propia.

**H4.** Agregar los fenómenos climáticos reduce el MAE del nivel máximo de los próximos meses frente a un modelo que solo conoce el estado del río y la lluvia caída.

- **Emisión:** el primer día de cada mes, 1990–2025, reentrenando cada año solo con objetivos ya observados (desde 1966).
- **Objetivos:** nivel máximo en Concepción en los meses 1 a 3 y 4 a 6, y si ese máximo llega a 5,50 m.
- **Modelos:** (0) climatología del mes; (A) estado del río: nivel en Concepción y Bahía Negra, cambio de 30 días, lluvia de 90 días y época; (B) A más Niño 3.4, Atlántico tropical norte (TNA), Atlántico tropical sur (TSA) y Niño 3.4 por época. Regresión ridge y logística, con penalización 10 fija sobre variables estandarizadas.
- **Sin información futura:** los índices entran con dos meses de atraso, para usar solo valores ya publicados.
- **Comparaciones principales:** B contra A en MAE, para los dos objetivos, con remuestreo por años y corrección de Holm. Exploratorio: puntaje de Brier.
- **Descriptivo:** frecuencia de años con máximo de enero a julio ≥ 5,50 m según Niño 3.4 de octubre a diciembre (≥ 1,0 °C, ≥ 1,5 °C, resto), con prueba exacta de Fisher.
- **Limitación:** ya se sabía que 1982/83, 1997/98 y 2015/16 tuvieron crecidas, y una prueba previa con árboles a 30, 60 y 90 días no mostró mejora al agregar El Niño.
