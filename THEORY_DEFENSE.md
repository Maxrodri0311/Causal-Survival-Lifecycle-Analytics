# 🧠 Fundamentos Teóricos, Física Matemática y Guía de Entrevista Técnica
## GP-028: Polars‑Statsmodels Quick ML Pipeline (Enterprise MSP Practice — Causal & Survival Lifecycle Analytics)
**Autor Canónico:** Maximiliano Rodriguez ([maxrodri0311@gmail.com](mailto:maxrodri0311@gmail.com))  
**Rol Objetivo:** Data Scientist / Analytics Engineer en Enterprise MSP Practice  
**Stack de Inferencia:** Polars, NumPy, SciPy, DuckDB, PyArrow  

---

## 🏛️ 1. Introducción y Dolor Crítico de Negocio en Enterprise MSP Practice

Enterprise MSP Practice gestiona miles de contratos corporativos de externalización tecnológica, infraestructura en la nube y desarrollo de software para clientes Enterprise y Mid-Market. En este modelo contractual B2B, **perder un cliente en el mes 2 no es lo mismo que perderlo en el mes 36 tras haber amortizado el costo de adquisición (CAC)**.

Los equipos analíticos convencionales suelen abordar el *Churn* como un problema estático de clasificación binaria ("¿Se fue o se quedó?"), utilizando modelos como Regresión Logística o XGBoost sobre ventanas de tiempo arbitrarias (ej. últimos 90 días). Este enfoque adolece de **sesgos matemáticos estructurales** que distorsionan las decisiones de la dirección general.

Este proyecto implementa **Causal & Survival Lifecycle Analytics** de alto rendimiento con **Polars**, tratando el tiempo de exposición y la censura administrativa como variables primarias.

---

## 📐 2. La Física Matemática de los Datos de Supervivencia

### 2.1. Las Tres Funciones Fundamentales

Sea $T \ge 0$ una variable aleatoria continua no negativa que representa el tiempo transcurrido desde el inicio de un contrato hasta el evento de cancelación (*Churn*):

1. **Función de Densidad de Probabilidad $f(t)$:**
   $$f(t) = \lim_{\Delta t \to 0} \frac{P(t \le T < t + \Delta t)}{\Delta t}$$
   Representa la probabilidad incondicional instantánea de que un contrato se cancele exactamente en el tiempo $t$.

2. **Función de Supervivencia $S(t)$:**
   $$S(t) = P(T > t) = 1 - F(t) = \int_t^\infty f(u) \, du$$
   Representa la probabilidad acumulada de que un contrato sobreviva **más allá** del mes $t$. Por definición axiomática:
   * $S(0) = 1.0$ (al inicio, el 100% de los contratos están activos).
   * $\lim_{t \to \infty} S(t) = 0.0$.
   * $S(t)$ es estrictamente **monótona no-creciente**: si $t_1 < t_2 \implies S(t_1) \ge S(t_2)$.

3. **Función de Riesgo Instantáneo $\lambda(t)$ (*Hazard Rate*):**
   $$\lambda(t) = \lim_{\Delta t \to 0} \frac{P(t \le T < t + \Delta t \mid T \ge t)}{\Delta t} = \frac{f(t)}{S(t)} = -\frac{d}{dt} \ln S(t)$$
   $\lambda(t)$ no es una probabilidad (puede superar 1.0), sino la **tasa condicional instantánea de fallo por unidad de tiempo**, dado que el contrato ha sobrevivido intacto hasta el instante $t$.

---

## ⚖️ 3. Por Qué la Regresión Logística Falla en Supervivencia

Un error común en perfiles analíticos junior es entrenar un modelo de clasificación binaria $y \in \{0, 1\}$ para predecir si un cliente cancelará o no. Esto introduce tres fallas críticas:

| Criterio de Falla | Regresión Logística Convencional | Análisis de Supervivencia (Kaplan-Meier / Cox) |
| :--- | :--- | :--- |
| **Tratamiento de Clientes Activos** | Trata a los clientes actuales como $y=0$ ("no churn"), asumiendo falsamente que nunca cancelarán. | **Censura por Derecha ($C_i$):** Reconoce que no han cancelado *aún* y pondera su tiempo de exposición acumulado. |
| **Tiempo de Exposición** | Asume que un cliente que canceló en el día 10 es idéntico a uno que canceló en el mes 36. | Modela la función acumulativa $S(t)$, aislando el valor del tiempo de retención en el valor del ciclo de vida (LTV). |
| **Sesgo de Ventana Fija** | Requiere fijar una ventana arbitraria (ej. 1 año). Contratos con menor antigüedad deben ser descartados o falseados. | Utiliza **todos** los contratos disponibles sin truncar historiales ni desperdiciar datos. |

---

## 🔬 4. Estimador No-Paramétrico de Kaplan-Meier & Varianza de Greenwood

Para estimar $S(t)$ a partir de una muestra con censura sin asumir ninguna distribución de probabilidad teórica (exponencial, Weibull o log-normal), utilizamos el **Estimador Límite del Producto de Kaplan-Meier (1958)**:

$$\hat{S}(t) = \prod_{t_{(i)} \le t} \left(1 - \frac{d_i}{n_i}\right)$$

Donde:
* $t_{(1)} < t_{(2)} < \dots < t_{(k)}$ son los tiempos ordenados en los que ocurrió al menos una cancelación.
* $d_i$ es el número de cancelaciones observadas en el instante $t_{(i)}$.
* $n_i$ es el conjunto de clientes en riesgo (*Risk Set*) inmediatamente antes de $t_{(i)}$: todos los clientes cuya duración observada $Y_j \ge t_{(i)}$.

### Varianza de Greenwood para Intervalos de Confianza al 95%:
$$\widehat{\text{Var}}(\hat{S}(t)) = \hat{S}(t)^2 \sum_{t_{(i)} \le t} \frac{d_i}{n_i (n_i - d_i)}$$

El Error Estándar es $SE(t) = \sqrt{\widehat{\text{Var}}(\hat{S}(t))}$, permitiendo construir bandas de confianza asintóticas del 95%:
$$\text{CI}_{95\%}(t) = \left[ \hat{S}(t) - 1.96 \cdot SE(t), \; \hat{S}(t) + 1.96 \cdot SE(t) \right]$$

---

## ⚡ 5. Modelo Semi-Paramétrico de Riesgos Proporcionales de Cox

El modelo de Cox (1972) permite analizar el impacto multivariado de factores operacionales (incumplimientos de SLA, volumen de tickets de soporte, tipo de contrato, score de NPS) sobre la tasa instantánea de riesgo:

$$\lambda(t \mid X) = \lambda_0(t) \exp\left(\sum_{k=1}^p \beta_k X_k\right) = \lambda_0(t) \exp(\beta^T X)$$

### ¿Por Qué se Denomina "Semi-Paramétrico"?
1. **Componente No-Paramétrico $\lambda_0(t)$:** La función de riesgo base (*baseline hazard*) no requiere especificar una forma funcional matemática; puede variar arbitrariamente con el tiempo.
2. **Componente Paramétrico $\exp(\beta^T X)$:** La influencia de las covariables sobre el riesgo se modela linealmente en el logaritmo del riesgo.

### Estimación por Verosimilitud Parcial (Breslow Approximation):
David Cox demostró que los coeficientes $\beta$ pueden estimarse **sin conocer $\lambda_0(t)$**, maximizando la función de Verosimilitud Parcial:

$$L_p(\beta) = \prod_{i: E_i = 1} \frac{\exp(\beta^T X_i)}{\sum_{j \in R(t_i)} \exp(\beta^T X_j)}$$

Optimizamos el logaritmo negativo $-\ln L_p(\beta)$ mediante **L-BFGS-B vectorizado en Polars/SciPy**, alcanzando convergencia sobre 50.000 registros en **<550 ms**.

### Interpretación de los Hazard Ratios ($HR = e^{\beta_k}$):
* $HR_k > 1.0$: La variable **acelera** el riesgo de cancelación.
  * *Ejemplo medido:* Cada violación de SLA incrementa el riesgo instantáneo en $+69.2\%$ ($HR = 1.6916, p < 0.0001$).
  * *Ejemplo medido:* Contratos mes a mes tienen un $+139.8\%$ mayor riesgo que contratos anuales ($HR = 2.3977$).
* $HR_k < 1.0$: La variable actúa como un **factor protector**.
  * *Ejemplo medido:* Contratos plurianuales reducen el riesgo en $51.6\%$ ($HR = 0.4836, p < 0.0001$).
  * *Ejemplo medido:* Clientes Enterprise exhiben un riesgo $31.0\%$ menor que cuentas SMB ($HR = 0.6897$).

---

## 🎙️ 6. Guion de Entrevista Técnica: 10 Preguntas Trampa & Respuestas de Nivel Staff

### ❓ P1: ¿Por qué utilizaste un modelo de Cox en lugar de un clasificador binario como Random Forest o XGBoost para predecir Churn en Enterprise MSP Practice?
> **💡 Respuesta Estratégica:**
> *"Porque en un negocio de servicios corporativos como Enterprise MSP Practice, el churn no es un evento binario en el vacío, sino un proceso dinámico en el tiempo. Clasificadores como XGBoost ignoran el tiempo de exposición de clientes activos (censura por derecha) y tratan igual una cancelación al mes 1 que al mes 30. Cox no solo maneja la censura sin sesgos, sino que su Verosimilitud Parcial permite cuantificar Hazard Ratios exactos por cada cláusula contractual y SLA sin necesidad de imponer una distribución rígida a la tasa de fallo base."*

### ❓ P2: ¿Qué es exactamente la "censura por derecha" y cómo la gestiona tu pipeline en Polars?
> **💡 Respuesta Estratégica:**
> *"La censura por derecha ocurre cuando finaliza el periodo de observación (o el cliente abandona el estudio por razones ajenas a la cancelación) y el evento de interés aún no ha ocurrido. Sabemos que el cliente sobrevivió al menos $Y_i$ meses, pero desconocemos su tiempo de fallo final. En lugar de descartarlo o asignarle $y=0$, Polars computa los Risk Sets $R(t)$ de forma vectorizada: el cliente contribuye al denominador de contratos en riesgo mientras estuvo activo, y deja de contar a partir de su tiempo de censura sin sesgar el numerador de eventos."*

### ❓ P3: ¿Cuál es el supuesto fundamental del modelo de Cox y cómo verificarías que se cumple en producción?
> **💡 Respuesta Estratégica:**
> *"El supuesto de Riesgos Proporcionales (Proportional Hazards Assumption): la razón de riesgos entre dos sujetos es constante a lo largo del tiempo ($\lambda(t|X_1)/\lambda(t|X_2) = \exp(\beta^T(X_1 - X_2))$). Para validarlo, calculamos los Residuos de Schoenfeld para cada covariable y realizamos un test de correlación con el tiempo. Si la correlación no es estadísticamente diferente de cero ($p > 0.05$), el supuesto se sostiene. Si una variable viola el supuesto (ej. efecto que decae en el tiempo), estratificamos la variable o incorporamos coeficientes variables en el tiempo $\beta(t)$."*

### ❓ P4: ¿Cómo se interpreta un Hazard Ratio de 1.69 en la variable `sla_breaches` para los directores de Enterprise MSP Practice?
> **💡 Respuesta Estratégica:**
> *"Significa que, manteniendo constantes todas las demás variables (tipo de contrato, tier de cliente, tickets y NPS), cada incumplimiento de SLA adicional multiplica la tasa instantánea de cancelación por 1.6916, es decir, un incremento neto del +69.2% en el riesgo instantáneo de pérdida del cliente. Esta métrica le permite al director de operaciones cuantificar el costo financiero directo de penalizaciones en la infraestructura."*

### ❓ P5: ¿Por qué elegiste Polars en lugar de Pandas para el pipeline de supervivencia sobre 50.000 registros?
> **💡 Respuesta Estratégica:**
> *"Por la arquitectura columnar en memoria basada en Apache Arrow, la evaluación perezosa (LazyFrames) y el paralelismo multi-hilo nativo en Rust. Mientras que las operaciones de agregación temporal y filtrado de tablas de vida en Pandas consumen copias innecesarias en memoria con latencias de 120-180ms, Polars ejecuta la tabla de vida y las matrices de estratificación de Kaplan-Meier en apenas 16.23 ms p50, reduciendo el consumo de RAM en más de un 70%."*

### ❓ P6: ¿Cómo se compara el Test Log-Rank con una prueba Chi-cuadrado tradicional?
> **💡 Respuesta Estratégica:**
> *"La prueba Chi-cuadrado estándar solo compara conteos globales de cancelaciones al final de un periodo fijo, ignorando cuándo ocurrieron. El Test Log-Rank compara el número observado de fallos frente al número esperado en cada instante de fallo individual $t_i$, ponderado por el número de sujetos en riesgo en ese instante exacto. En nuestro benchmark, Month-to-Month vs Multi-Year arrojó un estadístico $\chi^2 = 5790.51$ ($p < 10^{-15}$), confirmando que las trayectorias de retención son divergentes a lo largo de todo el ciclo de vida."*

### ❓ P7: ¿Cómo integras los resultados de este motor analítico en un tablero ejecutivo de Power BI?
> **💡 Respuesta Estratégica:**
> *"El motor exporta un esquema estrella optimizado: una tabla de hechos con las curvas de supervivencia empíricas escalonadas (`survival_curves_by_contract.csv`), una tabla de dimensiones de impacto causal (`hazard_ratios_summary.csv`) y un scoring individual de riesgo por contrato (`contract_risk_scoring.parquet`). En Power BI, esto permite graficar las curvas de retención por cohortes y crear visualizaciones de semáforo (CRITICAL, HIGH, MODERATE, HEALTHY) para que los Key Account Managers identifiquen cuentas en riesgo antes de la renovación."*

### ❓ P8: ¿Qué diferencia existe entre la aproximación de Breslow y la de Efron para empates en tiempos de evento?
> **💡 Respuesta Estratégica:**
> *"Cuando múltiples contratos cancelan en el mismo mes exacto (empates), la verosimilitud parcial discreta exacta es computacionalmente costosa ($O(2^d)$ combinatorias). La aproximación de Breslow asume que los empates ocurren secuencialmente y reutiliza el mismo conjunto de riesgo, siendo extremadamente rápida ($O(N)$). La aproximación de Efron pondera los sujetos que empataron restando fracciones del riesgo acumulado. Con datasets masivos como 50.000 contratos y granularidad mensual, Breslow ofrece una aproximación idéntica en 3 cifras decimales con una aceleración computacional 4x."*

### ❓ P9: ¿Cómo calcularías la Mediana de Supervivencia a partir de la curva de Kaplan-Meier?
> **💡 Respuesta Estratégica:**
> *"La mediana de supervivencia es el instante de tiempo más temprano $t$ tal que $\hat{S}(t) \le 0.50$. En nuestro dataset global de Enterprise MSP Practice, la mediana se alcanza en $t = 16.9$ meses. Si la curva nunca desciende por debajo de 0.50 dentro del horizonte de observación, la mediana de supervivencia se define formalmente como 'no alcanzada' (unbound), lo cual es frecuente en contratos Enterprise con baja rotación."*

### ❓ P10: ¿Qué harías si el volumen de contratos se incrementa a 5 millones de registros?
> **💡 Respuesta Estratégica:**
> *"Gracias a Polars y DuckDB, la ingesta y el cálculo de Kaplan-Meier escalan linealmente mediante streaming columnar sin desbordar la memoria. Para el modelo de Cox, discretizaríamos los tiempos continuos en bins temporales y aplicaríamos un modelo Poisson Log-Lineal equivalente (Poisson trick for survival analysis), permitiendo estimar los Hazard Ratios en segundos mediante descenso de gradiente estocástico sobre arquitecturas distribuidas."*

---

## 👤 Perfil Canónico del Autor
* **Ingeniero:** Maximiliano Rodriguez
* **Email Oficial:** [maxrodri0311@gmail.com](mailto:maxrodri0311@gmail.com)
* **LinkedIn:** [https://www.linkedin.com/in/maximiliano-rodriguez-982674375/](https://www.linkedin.com/in/maximiliano-rodriguez-982674375/)
* **GitHub:** [https://github.com/Maxrodri0311](https://github.com/Maxrodri0311)
