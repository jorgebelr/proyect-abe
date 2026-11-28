# Arquitectura del Sistema, Tecnologías y Funcionamiento
## Proyecto ABE Analytics - Liga ABE División I (Varonil)

Este documento detalla la estructura completa de la aplicación, el stack tecnológico utilizado, el flujo de datos y el funcionamiento interno de cada módulo. Está redactado con rigor técnico pero explicado de manera pedagógica y accesible para su comprensión y exposición académica.

---

## 1. Visión General del Proyecto

La aplicación es un **Dashboard Analítico e Inteligente de Baloncesto Universitario** enfocado en la Liga ABE (Asociación de Básquetbol Estudiantil) de México, División I Varonil. Su objetivo es transformar datos crudos de partidos, resultados y plantillas en:
1. **Pronósticos probabilísticos** antes del juego.
2. **Diagnósticos tácticos post-partido**.
3. **Validación científica de modelos de Machine Learning**.
4. **Visoría avanzada de atletas (Scouting)** basada en métricas de eficiencia.

Todo ello integrado con un **Agente IA** que genera explicaciones en lenguaje natural mediante botones interactivos y animación mecanografiada.

---

## 2. Stack de Tecnologías

| Componente | Tecnología | Versión / Tipo | Propósito |
| :--- | :--- | :--- | :--- |
| **Lenguaje Base** | Python | 3.9+ / 3.11 | Núcleo del procesamiento, modelos y servidor web. |
| **Frontend / Web Framework** | Streamlit | 1.30+ | Renderizado de interfaz reactiva sin necesidad de JavaScript/HTML complejo. |
| **Visualización Interactiva** | Plotly (Graph Objects) | 5.18+ | Gráficos dinámicos con zoom, tooltips flotantes y adaptación automática a tema claro/oscuro. |
| **Visualización Científica** | Matplotlib / Seaborn | 3.8+ / 0.13+ | Gráficos estáticos de rigor académico para evaluación de modelos estadísticos. |
| **Manipulación de Datos** | Pandas & NumPy | 2.0+ / 1.26+ | Procesamiento vectorial, cálculo de tablas de clasificación, índices ELO y métricas avanzadas. |
| **Machine Learning** | Scikit-Learn | 1.3+ | Regresión logística multivariable, escalado de variables (`StandardScaler`), curvas ROC y matrices de confusión. |
| **Simulación Estocástica** | Métodos Monte Carlo (NumPy) | Vectorizado | Generación de 500 escenarios posibles de marcador por encuentro. |
| **Web Scraping & APIs** | Requests / Urllib | HTTPS REST | Extracción y sincronización de datos de la API oficial de la Liga ABE y Genius Sports. |
| **Estilos y UX** | CSS3 Moderno | Media Queries | Adaptación automática a temas Claro y Oscuro del sistema operativo (`prefers-color-scheme`). |

---

## 3. Arquitectura del Proyecto (Estructura de Archivos)

```
proyect-abe/
├── app.py                             # Aplicación principal (Dashboard Streamlit)
├── .streamlit/
│   └── config.toml                    # Configuración de tema adaptativo
├── data/
│   ├── raw/                           # Respaldos JSON crudos de las APIs oficiales
│   │   ├── genius_players.json
│   │   └── official_players_all.json
│   └── processed/                     # Datos limpios y procesados en CSV
│       ├── teams.csv                  # 19 universidades oficiales
│       ├── matches.csv                # 342 partidos oficiales (126 jugados)
│       └── players.csv                # 313 atletas activos oficiales
├── src/
│   ├── data_loader.py                 # Gestor de datos, clasificación y auto-sync
│   ├── analysis.py                    # Agente IA: Motor de generación de lenguaje natural
│   ├── models/
│   │   └── match_predictor.py         # Modelo ELO + Regresión Logística + Monte Carlo
│   ├── scrapers/
│   │   ├── genius_sports_sync.py      # Extracción y depuración de jugadores (Competición 49738)
│   │   ├── scheduled_sync.py          # Script de sincronización periódica programada
│   │   └── official_api_scraper.py    # Extractor del calendario y partidos oficiales
│   └── visualizations/
│       ├── plotly_charts.py           # Gráficos interactivos Plotly
│       └── matplotlib_charts.py       # Gráficos científicos de evaluación de modelos
├── tests/
│   └── test_pipeline.py               # Suite de pruebas unitarias y de integración
├── ARQUITECTURA_Y_TECNOLOGIAS.md       # Esta guía técnica
└── PRESENTACION_PROYECTO_ICAI.md       # Guía de defensa oral y respuestas para el profesor
```

---

## 4. ¿Cómo Funciona la Aplicación Paso a Paso?

### Paso 1: Carga y Sincronización Inteligente de Datos (`data_loader.py`)
1. **Verificación de frescura**: Al arrancar, el sistema verifica la antigüedad de los archivos locales. Si tienen más de 12 horas, consulta de fondo las APIs oficiales para descargar marcadores nuevos sin congelar la interfaz.
2. **Normalización de fechas**: Convierte las fechas crudas a un formato legible en español (`"18 de Septiembre de 2026"`).
3. **Detección de la jornada más cercana**: Un algoritmo busca la fecha del calendario que coincide con el día actual; si no hay partidos hoy, selecciona automáticamente la fecha futura más próxima para que el usuario no vea una pantalla vacía o pasada.
4. **Cálculo de clasificación en tiempo real**: Suma partidos ganados, perdidos, puntos anotados/recibidos y calcula la diferencia de puntos y rachas de cada equipo.

---

### Paso 2: El Motor de Inteligencia Artificial y Machine Learning (`match_predictor.py`)

El sistema utiliza tres capas analíticas complementarias:

```
[Datos Históricos] 
       │
       ▼
1. Rating ELO Dinámico (Calcula fortaleza relativa con ventaja de localía)
       │
       ▼
2. Regresión Logística Calibrada (Transforma diferencias ELO, racha y puntos en %)
       │
       ▼
3. Simulación de Monte Carlo (500 iteraciones estocásticas de marcador)
```

1. **Sistema de Puntuación ELO**:
   - Cada universidad inicia con 1500 puntos.
   - Tras cada partido, el ganador absorbe puntos del perdedor en función de la sorpresa del resultado (factor $K=32$) y la ventaja de jugar como local (+65 puntos ELO).
2. **Modelo de Clasificación (Regresión Logística)**:
   - Toma como variables de entrada: la diferencia de ELO, el diferencial medio de puntos, la racha reciente y la localía.
   - La función logística (sigmoide) convierte estas variables en una **probabilidad real de victoria entre 0% y 100%**.
   - Alcanza un **77% de exactitud (Accuracy)** y un **ROC-AUC de 0.86** en partidos oficiales.
3. **Simulador de Monte Carlo**:
   - En lugar de dar un número fijo de marcador, ejecuta 500 simulaciones numéricas con distribución normal considerando el ritmo de posesiones y la dispersión típica de la liga para proyectar la distribución de puntos más probable.

---

### Paso 3: El Generador de Explicaciones Tácticas IA (`analysis.py`)
No es una simple "caja negra". El módulo `analysis.py` evalúa los números del modelo y las estadísticas de los equipos para redactar párrafos explicativos con lógica de baloncesto real:
- Identifica si la ventaja se debe a la defensa perimetral, la racha ganadora o el peso de la localía.
- Si el partido ya se jugó, analiza el marcador final, destaca el margen de victoria y genera un **informe forense post-partido**.
- En la sección de visoría de jugadores, compara a dos atletas en la misma posición (por ejemplo, dos Bases o dos Pívots) y dictamina quién ofrece mayor volumen anotador, mejor selección de tiro (`TS%`) o mayor cuidado de balón.

---

### Paso 4: Visualización Adaptativa y Experiencia de Usuario (UI/UX)

La aplicación implementa una interfaz dividida en **4 secciones temáticas superiores**:

#### 1. Pestaña «Encuentro del Día»
- **Filtros rápidos**: Selección de fecha (con mes en letra) y selector del duelo de esa jornada.
- **Marcador en Vivo / Programado**: Si el partido ya ocurrió, muestra el marcador final oficial; si es futuro, muestra el estado *"Programado"*.
- **Velocímetro de Probabilidad (Plotly)**: Indicador visual del % de victoria según la IA.
- **Radar Táctico Comparativo (Plotly)**: Compara Ofensiva, Defensiva, Rebote, Ritmo y ELO entre ambas universidades.
- **Gráfico de Forma Reciente**: Evolución del diferencial de puntos en los últimos 5 encuentros.
- **Cuadrante de Factores de Victoria**: Gráfica de dispersión que ubica el equilibrio ataque vs. defensa.
- **Botones Interactivos IA**: Cada gráfica cuenta con un botón (`st.button`) que, al oprimirse, despliega el análisis táctico con animación en streaming.

#### 2. Pestaña «Resultados del Modelo»
- **Selector de Perfil de Equipo**: Banner superior con los colores y estadísticas clave del equipo analizado.
- **Proyección de Posición Final**: Histograma con las probabilidades de terminar en puestos de Ocho Grandes o descenso.
- **Visualizaciones de Rigor Científico (Matplotlib)**:
  - **Matriz de Confusión**: Muestra aciertos y falsos positivos/negativos del modelo.
  - **Curva ROC-AUC**: Demuestra la capacidad de discriminación estadística frente al azar.
  - **Pesos de Coeficientes**: Qué factores importan más para ganar (defensa, racha, localía).
  - **Curva de Calibración**: Demuestra que si el modelo predice 80% de probabilidad, el equipo gana efectivamente el 80% de las veces.
  - **Distribución de Monte Carlo**: Densidad estocástica de los 500 escenarios proyectados.

#### 3. Pestaña «Tabla General»
- **Tabla Oficial de Posiciones**: Métricas completas (Partidos, Victorias, Derrotas, Puntos a Favor, Puntos en Contra, Diferencia, Racha).
- **Diagnóstico Integral por Equipo**: Selector universitario que genera un informe completo del estado deportivo del club mediante botón IA.

#### 4. Pestaña «Visoría de Jugadores (Scouting)»
- **Base de Datos Depurada**: 313 atletas universitarios reales de Genius Sports (competición oficial 49738). **Cuerpo técnico 100% filtrado** (cero entrenadores o preparadores físicos en la lista de jugadores).
- **Gráfica de Eficiencia vs Uso**: Scatter plot de *Offensive Rating* frente a *Usage Rate*.
- **Top 10 Anotadores**: Gráfica de barras horizontales con promedio de puntos por juego (`PPG`).
- **Ficha Física y Radar Individual**: Estatura, peso, nacionalidad, rol (Titular / Rotación) y radar pentagonal de habilidades.
- **Herramienta Frente a Frente (H2H)**: Comparación de dos jugadores de la misma posición y equipos rivales con radar dual, tabla comparativa métrica por métrica y dictamen técnico de la IA.

---

## 5. Diseño Visual Adaptativo (Modo Claro / Modo Oscuro)

La aplicación no impone un color fijo, sino que respeta la configuración del sistema operativo del usuario mediante CSS Media Queries:

```css
/* Modo Oscuro Automático */
@media (prefers-color-scheme: dark) {
    .filter-card, .match-scoreboard-card, .team-profile-banner {
        background-color: rgba(30, 41, 59, 0.72) !important;
        color: #F8FAFC !important;
    }
}

/* Modo Claro Automático */
@media (prefers-color-scheme: light) {
    .filter-card, .match-scoreboard-card, .team-profile-banner {
        background-color: #FFFFFF !important;
        color: #0F172A !important;
    }
}
```

Además:
- Las gráficas de Plotly utilizan `theme="streamlit"` con fondos transparentes (`rgba(0,0,0,0)`), de modo que el lienzo gráfico se integra de manera nativa sin recuadros grises desentonados.
- Los emojis fueron eliminados de la estructura estática (títulos, tablas, pestañas) y se reservaron exclusivamente para cuando el Agente IA interactúa con el usuario (`🤖`, `💡`, `🧠`).

---

## 6. Resumen de Cumplimiento de Requisitos Académicos

| Requisito del Profesor / Asignatura | ¿Cómo se cumple en la aplicación? |
| :--- | :--- |
| **1. Uso de Python con Plotly (Mínimo)** | Implementado en radares tácticos, velocímetros de probabilidad, cuadrantes de eficiencia y comparativas de jugadores con interactividad total (hover, zoom, tooltips). |
| **2. Visualizaciones con Matplotlib para modelado** | Implementado en la Pestaña 2 para mostrar rigor estadístico: Curvas ROC, Matrices de Confusión, Calibración de Probabilidades e Histogramas de Monte Carlo. |
| **3. Interacción en 2 o 3 pasos para ver resultados** | El usuario selecciona la fecha y el encuentro en la barra superior (2 clics) y obtiene al instante el análisis completo del partido. |
| **4. Actualización y veracidad de datos** | Conexión con datos oficiales de la Liga ABE y Genius Sports (342 partidos oficiales, 19 universidades, 313 atletas activos limpios). |
