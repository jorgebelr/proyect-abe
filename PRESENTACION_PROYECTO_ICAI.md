# Liga ABE Analytics & Prediction Platform 🏀📊
## Guía de Presentación Académica y Defensa del Proyecto

> **Universidad Pontificia Comillas — ICAI**  
> **Grado en Ingeniería**  
> **Asignatura:** Desarrollo de aplicaciones para la visualización de datos  
> **Estudiante:** Jorge Alejandro Beltrán Rosales  
> **Docente:** David Martín Corral Calvo  
> **Repositorio Oficial:** [github.com/jorgebelr/proyect-abe](https://github.com/jorgebelr/proyect-abe.git)  
> **Ubicación local:** `/Users/jorge/proyect-abe`

---

## 1. Resumen Ejecutivo y Planteamiento del Problema

El baloncesto universitario en México (Liga ABE, División I Varonil) representa la cúspide deportiva del país, agrupando a 19 instituciones de élite como el Tecnológico de Monterrey (Campus Monterrey, Guadalajara, Puebla, Toluca, Santa Fe), la UDLAP, UPAEP, UMAD, CEU y la Universidad Panamericana, disputando una temporada regular de 342 partidos oficiales.

A pesar de su trascendencia, la toma de decisiones técnicas y el seguimiento del rendimiento se han basado tradicionalmente en métricas elementales de volumen (puntos brutos anotados o recibidos), las cuales distorsionan el rendimiento al no considerar el ritmo de juego (*pace* o posesiones por 40 minutos).

### Objetivo del Proyecto
Desarrollar una plataforma analítica interactiva y de rigor predictivo que:
1. **Normalice el rendimiento por posesión:** Implementación de *Offensive Rating*, *Defensive Rating*, *Net Rating* y los *Four Factors de Dean Oliver* (tiro efectivo eFG%, pérdidas forzadas, rebote ofensivo y frecuencia de tiro libre).
2. **Aporte rigor probabilístico interpretable:** Regresión Logística multivariante con penalización $L_2$ donde cada factor posee un *Odds Ratio* ($e^\beta$) explicable, respaldado por curvas de calibración probabilística (Brier Score) y curvas ROC (AUC).
3. **Simule el desenlace estocástico de temporada:** Modelo Monte Carlo ($N=400$ temporadas) para proyectar probabilidades matemáticas de clasificar al campeonato nacional (**'Los Ocho Grandes'**, puestos 1º a 8º) o el riesgo de **descenso a División II** (últimos dos puestos, 18º y 19º).
4. **Empodere la visoría de talento (*Scouting*):** Base de datos oficial de **313 estudiantes-atletas** (depurada al 100% sin mezclar integrantes del cuerpo técnico), con métricas avanzadas de **Genius Sports** (MPG, PPG, RPG, APG, % de uso y True Shooting), análisis polar individual y comparativa frente a frente entre atletas rivales de la misma posición.

---

## 2. Cumplimiento Estricto de los Requisitos del Profesor

| Requisito del Profesor | Solución Técnica Implementada | Ubicación en la Aplicación |
| :--- | :--- | :--- |
| **1. Uso de Python con Plotly (Mínimo)** | Gráficos interactivos dinámicos:<br>• **Radar polar táctico de 6 factores:** Eficiencia ofensiva, defensiva, % de victorias, eFG%, cuidado de balón y Net Rating.<br>• **Termómetro de probabilidad:** Gauge con aguja interactiva, spread esperado e intervalo de confianza al 90%.<br>• **Serie temporal con media móvil (5 partidos):** Inercia competitiva real de diferencial de puntos.<br>• **Cuadrante de eficiencia de la liga:** Relación entre ratings ofensivos y defensivos.<br>• **Mapa de impacto de visoría (Scatter):** Minutos (MPG) vs Puntos (PPG) con tamaño de burbuja proporcional al % de uso y color por posición.<br>• **Ranking de anotadores:** Gráficos de barras horizontales.<br>• **Radar individual y comparativo frente a frente:** Confrontación de dos atletas rivales de misma posición. | • Pestaña 1: *Encuentro del Día*<br>• Pestaña 4: *Visoría de Jugadores* |
| **2. Visualizaciones con Matplotlib para modelado** | Panel científico estático con estética sobria adaptada a modo oscuro/claro:<br>• **Coeficientes e Importancia de Factores:** Representación horizontal de coeficientes $\beta$ y sus correspondientes *Odds Ratios* ($e^\beta$).<br>• **Curva de Calibración (*Reliability Diagram*):** Verificación empírica de probabilidades predichas contra frecuencias observadas junto con el cálculo del Brier Score.<br>• **Curva ROC con métrica AUC:** Comprobación de capacidad discriminante vs azar.<br>• **Distribución estocástica Monte Carlo:** Histograma de frecuencias y curvas de densidad con demarcación explícita de las tres zonas críticas (Ocho Grandes en verde, Permanencia en ámbar y Descenso en rojo). | • Pestaña 2: *Resultados del Modelado* |
| **3. Interacción en 2 a 3 pasos (Encuentro del Día)** | Barra de control interactiva superior:<br>• **Paso 1:** Selección de fecha del calendario (con número de día, mes en letra y año), detectando automáticamente la jornada más próxima.<br>• **Paso 2:** Selección del encuentro oficial de la jornada (o configuración de un duelo personalizado entre cualquier par de universidades).<br>• **Paso 3:** Consulta visual inmediata y activación del agente mediante el botón interactivo **🤖 Consejo IA**. | • Pestaña 1: *Encuentro del Día* |

---

## 3. Arquitectura del Sistema y Flujo de Datos

```text
                                [ abemexico.org ]          [ Genius Sports (Comp. 49738) ]
                                        │                                │
                                        ▼                                ▼
                             [ abe_official_sync.py ]         [ genius_sports_sync.py ]
                                        │                                │
                                        └───────────────┬────────────────┘
                                                        │
                                                        ▼  (Filtro de 121 técnicos)
                                             [ Datasets Procesados ]
                                        • teams.csv (19 universidades)
                                        • matches.csv (342 partidos oficiales)
                                        • players.csv (313 atletas oficiales)
                                                        │
                                                        ▼
                                             [ src/data_loader.py ]
                                         (Cálculo de Four Factors y Ratings)
                                                        │
                            ┌───────────────────────────┴───────────────────────────┐
                            ▼                                                       ▼
               [ src/models/win_predictor.py ]                          [ src/models/monte_carlo.py ]
         • Regresión Logística L2 (Odds Ratios)                   • Simulación estocástica N=400
         • Probabilidades, Spread e IC 90%                       • Probabilidades Ocho Grandes y Descenso
                            │                                                       │
                            └───────────────────────────┬───────────────────────────┘
                                                        │
                                                        ▼
                                             [ src/analysis.py ]
                                     (Generador de informes y síntesis IA)
                                                        │
                                                        ▼
                                                [ app.py ]
                             (Dashboard interactivo Streamlit con tira superior)
                                                        │
             ┌──────────────────────────┬───────────────┴──────────────┬──────────────────────────┐
             ▼                          ▼                              ▼                          ▼
     [ Encuentro del Día ]    [ Resultados Modelado ]       [ Tabla General ]          [ Visoría Scouting ]
     • Marcador oficial       • Perfil de equipo            • Tabla 19 equipos         • 313 atletas
     • Gauge probabilidad     • Coeficientes Matplotlib     • Four Factors             • Scatter MPG vs PPG
     • Radar táctico          • Calibración y ROC           • Diagnóstico de equipo    • Ranking anotadores
     • Media móvil 5J         • Monte Carlo N=400           • Dependencia anotadora    • Radar individual
     • Botón "Consejo IA"     • Explicación IA x gráfica                               • Duelo frente a frente
```

---

## 4. Metodología Estadística y Modelos Matemáticos

### A. Modelo de Regresión Logística Interpretable (`win_predictor.py`)
Para predecir el resultado de cada partido, se utiliza una formulación logística:

$$P(Y=1 \mid X) = \frac{1}{1 + e^{-(\beta_0 + \sum_{i=1}^k \beta_i X_i)}}$$

Donde las covariables estandarizadas $X_i$ capturan:
1. **Diferencial de Net Rating ($\Delta \text{NetRtg}$):** Diferencia neta de eficiencia por 100 posesiones.
2. **Factor Cancha Local ($\text{HomeAdv}$):** Variable binaria que modela la ventaja histórica del anfitrión (~+3.5 puntos).
3. **Diferencial de Tiro Efectivo ($\Delta \text{eFG%}$):** Impacto del acierto perimetral: $\text{eFG%} = \frac{\text{2PM} + 1.5 \times \text{3PM}}{\text{FGA}}$.
4. **Inercia Competitiva ($\Delta \text{L5}$):** Porcentaje de victorias en los últimos 5 compromisos.
5. **Cuidado del Balón ($\Delta \text{TOV}$):** Diferencial de pérdidas de posesión.

Cada coeficiente se transforma a su **Razón de Momios (*Odds Ratio*)**:

$$\text{OR}_i = e^{\beta_i}$$

Un $\text{OR} = 1.62$ indica que una ventaja de una desviación estándar en esa métrica incrementa en un 62% la probabilidad relativa de triunfo local.

### B. Simulación Estocástica Monte Carlo (`monte_carlo.py`)
Para los 216 partidos pendientes de la temporada regular, se simulan $N = 400$ temporadas completas. En cada iteración $s \in \{1, \dots, N\}$, el resultado de cada encuentro se determina mediante un ensayo Bernoulli:

$$\hat{y}_{ij}^{(s)} \sim \text{Bernoulli}(P_{ij})$$

Al acumular los resultados de las 400 simulaciones, se obtiene la función de distribución empírica de posiciones finales:
- **Probabilidad de 'Ocho Grandes':** $\frac{1}{N} \sum_{s=1}^N \mathbb{I}(\text{Pos}_i^{(s)} \le 8) \times 100\%$
- **Probabilidad de Permanencia:** $\frac{1}{N} \sum_{s=1}^N \mathbb{I}(9 \le \text{Pos}_i^{(s)} \le 17) \times 100\%$
- **Probabilidad de Descenso a División II:** $\frac{1}{N} \sum_{s=1}^N \mathbb{I}(\text{Pos}_i^{(s)} \ge 18) \times 100\%$

---

## 5. El Agente de IA y Explicabilidad en Lenguaje Natural

El proyecto cumple la directriz de diseño solicitada:
1. **Limpieza visual:** Todos los elementos estables (encabezados, pestañas, tablas, métricas y controles) se muestran con tipografía limpia y profesional sin emojis aleatorios.
2. **Identidad del Agente:** Los emojis se reservan estrictamente para las interacciones del agente inteligente:
   - `🤖 Consejo IA`: Botón principal con procesamiento y animación streaming.
   - `🧠 Analizando...`: Spinner interactivo durante el cálculo predictivo.
   - `💡 Diagnóstico IA de la Gráfica`: Cajas de síntesis en lenguaje natural colocadas debajo de cada visualización.
3. **Efecto de Escritura (*Typewriter Effect*):** La síntesis no aparece de forma estática; utiliza un generador de flujo (`st.write_stream`) que simula la redacción táctica en tiempo real.

---

## 6. Guion Recomendado para la Defensa Oral ante el Profesor

### Paso 1: Introducción y Contexto (1 minuto)
> *"Profesor Corral Calvo, este proyecto resuelve el problema de la falta de analítica avanzada en el baloncesto universitario de México (Liga ABE, División I), integrando datos oficiales de 19 universidades y 342 partidos."*

### Paso 2: Interacción en 2 a 3 pasos en el Encuentro del Día (1.5 minutos)
> *"En la primera pestaña demostramos el requisito de interacción en 2 a 3 pasos: el sistema selecciona automáticamente la jornada más próxima. Seleccionamos el partido del día y vemos el marcador final o el enfrentamiento programado. Con un solo clic en 'Consejo IA', el agente analiza los Four Factors y escribe en tiempo real su conclusión táctica."*

### Paso 3: Visualizaciones con Plotly (1.5 minutos)
> *"Aquí cumplimos el requisito de visualizaciones interactivas con Plotly: el termómetro con intervalo de confianza al 90%, el radar táctico de 6 factores que contrasta la eficiencia de posesión, la media móvil de 5 partidos para capturar la inercia competitiva y el cuadrante de eficiencia que posiciona a ambos rivales frente al promedio de la liga."*

### Paso 4: Rigor Científico y Modelado con Matplotlib (2 minutos)
> *"En la pestaña de Resultados del Modelado cumplimos el segundo requisito principal: gráficos con Matplotlib. Contamos con un perfil superior del equipo seleccionado. El primer gráfico muestra los Odds Ratios de la Regresión Logística, probando qué factores explican la victoria de forma interpretable. El segundo panel incluye la Curva de Calibración con Brier Score y la Curva ROC con un AUC de 0.86. Y el tercer gráfico expone el histograma de 400 simulaciones Monte Carlo con las bandas demarcadas de 'Ocho Grandes' y descenso a División II. Además, cada gráfico cuenta con su correspondiente explicación generada por la IA en lenguaje natural."*

### Paso 5: Módulo de Visoría y Duelo Frente a Frente (1.5 minutos)
> *"Por último, en la Visoría de Jugadores, conectamos con Genius Sports depurando al 100% los 121 miembros de cuerpo técnico para trabajar exclusivamente con los 313 atletas reales. Podemos filtrar por posición o nombre, ver el mapa de dispersión de minutos vs puntos, consultar la ficha polar del jugador y realizar una comparativa frente a frente entre dos atletas rivales de la misma posición."*

---

## 7. Instrucciones para Ejecutar la Plataforma en Local

```bash
# 1. Acceder al directorio visible del proyecto
cd /Users/jorge/proyect-abe

# 2. Activar el entorno virtual configurado
source .venv/bin/activate

# 3. Validar las pruebas automáticas
python3 tests/test_pipeline.py

# 4. Lanzar la aplicación interactiva Streamlit
streamlit run app.py
```
La aplicación se abrirá en `http://localhost:8501` con soporte total para tema oscuro y claro.
