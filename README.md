# Liga ABE Analytics & Prediction Platform

> **Universidad Pontificia Comillas - ICAI**  
> **Materia:** Desarrollo de aplicaciones para la visualización de datos  
> **Estudiante:** Jorge Alejandro Beltrán Rosales  
> **Docente:** David Martín Corral Calvo  
> **Repositorio:** [github.com/jorgebelr/proyect-abe](https://github.com/jorgebelr/proyect-abe.git)

---

## Descripción del Proyecto

Herramienta analítica y predictiva para el seguimiento del rendimiento de equipos y jugadores de la **Liga ABE (Asociación de Basquetbol Estudiantil de México, División I)**. Convierte la información deportiva de cada jornada en visualizaciones accionables, diagnósticos estructurados y modelos probabilísticos de cierre de temporada.

La plataforma resuelve la necesidad crítica de cuerpos técnicos, visores y aficionados para:
1. **Preparar encuentros:** Analizar fortalezas y debilidades del rival y proyectar probabilidades de victoria basadas en métricas avanzadas (Net Rating, Four Factors, Forma reciente y Localía).
2. **Monitorear objetivos competitivos:** Proyectar la probabilidad de clasificar al campeonato nacional (**"Los Ocho Grandes"**, puestos 1º a 8º) o el riesgo de descender a **División II** (últimos dos puestos, 18º y 19º) mediante simulaciones aleatorias Monte Carlo.
3. **Automatizar diagnósticos:** Generar resúmenes cualitativos objetivos y trazables basados en reglas cuantitativas frente a la media de la liga.

---

## Cumplimiento de Requisitos del Profesor

| Requisito del Profesor | Implementación en el Proyecto |
| :--- | :--- |
| **1. Uso de Python con Plotly (Mínimo)** | Gráficos interactivos dinámicos: Radar polar multidimensional (6 factores), termómetro/gauge de probabilidad de victoria, evolución temporal con medias móviles a 5 partidos y cuadrantes de eficiencia (Offensive vs Defensive Rating). |
| **2. Visualizaciones con Matplotlib para modelado** | Panel dedicado con figuras académicas de Matplotlib: <br>• Gráfico de coeficientes estandarizados y Odds Ratios ($e^\beta$) de la Regresión Logística.<br>• Curva de Calibración probabilística (*Reliability Diagram*) y Curva ROC (AUC).<br>• Distribución de frecuencias y densidad de Monte Carlo para la posición final esperada con zonas demarcadas. |
| **3. Interacción en 2-3 pasos (Encuentro del Día)** | Barra de control interactiva:<br>• **Paso 1:** Seleccionar fecha del calendario.<br>• **Paso 2:** Seleccionar el encuentro del día entre los equipos programados (o duelo personalizado).<br>• **Paso 3:** Seleccionar enfoque de visualización (Encuentro Táctico Plotly, Modelado Matplotlib, Tabla General o Visoría). |

---

## Arquitectura del Repositorio

```text
proyect-abe/
├── .gitignore
├── requirements.txt
├── README.md
├── Propuesta de proyecto.pdf     # Documento formal de la propuesta
├── app.py                         # Aplicación interactiva Streamlit
├── data/
│   ├── raw/                       # Respaldos JSON oficiales
│   └── processed/                 # Datasets limpios (teams.csv, matches.csv, players.csv)
├── src/
│   ├── __init__.py
│   ├── data_loader.py             # Carga de datos, cálculo de ratings y métricas avanzadas
│   ├── analysis.py                # Generador de análisis y diagnósticos automáticos estructurados
│   ├── scrapers/
│   │   ├── __init__.py
│   │   ├── abe_official_sync.py   # Extractor oficial en tiempo real desde abemexico.org
│   │   ├── genius_sports_sync.py  # Extractor oficial de plantillas desde Genius Sports
│   │   └── scheduled_sync.py      # Sincronización programada
│   ├── models/
│   │   ├── __init__.py
│   │   ├── win_predictor.py       # Modelo interpretable de clasificación (Regresión Logística)
│   │   └── monte_carlo.py         # Simulador aleatorio Monte Carlo de temporada
│   └── visualizations/
│       ├── __init__.py
│       ├── plotly_charts.py       # Visualizaciones interactivas con Plotly
│       └── matplotlib_charts.py   # Visualizaciones de resultados de modelados con Matplotlib
└── tests/
    └── test_pipeline.py           # Pruebas integrales del pipeline
```

---

## Instalación y Puesta en Marcha

### 1. Clonar el repositorio y acceder al directorio
```bash
git clone https://github.com/jorgebelr/proyect-abe.git
cd proyect-abe
```

### 2. Crear y activar entorno virtual
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Instalar dependencias
```bash
pip install -r requirements.txt
```

### 4. Sincronizar datos oficiales desde abemexico.org y Genius Sports (opcional)
```bash
python3 src/scrapers/scheduled_sync.py
```
La aplicación sincroniza automáticamente los datos si alguno de los CSV lleva 24 horas sin actualizarse. Mientras Streamlit siga ejecutándose, vuelve a sincronizarlos cada día a las 06:00 (hora local). Si el servicio se reinicia y los datos ya vencieron, inicia la actualización en segundo plano.

### 5. Ejecutar pruebas del pipeline
```bash
python3 tests/test_pipeline.py
```

### 6. Lanzar la aplicación interactiva
```bash
streamlit run app.py
```
Abre en tu navegador la dirección local indicada (habitualmente `http://localhost:8501`).

---

## Metodología y Modelos

### 1. Modelo de Predicción de Victoria (`win_predictor.py`)
Utiliza una **Regresión Logística interpretable** con regularización $L_2$ entrenada sobre los partidos de la temporada. A diferencia de modelos de caja negra, cada variable tiene un peso medible y un **Odds Ratio** interpretable:
- **Diferencial de Net Rating:** Medida base de superioridad neta por 100 posesiones.
- **Factor Cancha Local:** Ventaja histórica de jugar en casa (~3.5 puntos esperados).
- **Diferencial de eFG%:** Eficiencia efectiva de tiro de campo considerando triples.
- **Forma reciente:** Porcentaje de victorias en las últimas 5 jornadas.
- **Cuidado del balón:** Diferencial de pérdidas forzadas vs cometidas.

El modelo incluye cálculo de **Intervalo de Confianza al 90%** y estimación del margen esperado de puntos (*spread*).

### 2. Simulación Monte Carlo de Cierre de Temporada (`monte_carlo.py`)
Simula $N=400$ a $1,000$ iteraciones de todos los partidos pendientes del calendario utilizando las probabilidades calculadas por el modelo predictivo. Esto permite estimar:
- Media y mediana de posición final.
- Probabilidad de clasificar a **"Los Ocho Grandes"** (Top 8).
- Probabilidad de permanencia en División I.
- Probabilidad de **descenso a División II** (Puestos 17 y 18).

### 3. Bloque de Análisis Automático (`analysis.py`)
Componente determinista basado en reglas cuantitativas que contrasta las métricas del equipo seleccionado con los promedios de la Liga ABE, generando un informe estructurado sin riesgo de alucinaciones.

### 4. Módulo de Visoría de Jugadores y Plantillas Oficiales (`tab_visorias`)
Incorpora la base de datos oficial de los 434 estudiantes-atletas de la División I Varonil:
- **Mapa de Impacto (Scatter Plot Plotly):** Relaciona los minutos por juego (MPG) frente a puntos por juego (PPG) con tamaño proporcional al % de uso ofensivo (Usage Rate) y codificación por color según posición.
- **Top Anotadores (Bar Chart Plotly):** Ranking dinámico horizontal de los principales referentes ofensivos de cada universidad.
- **Perfil Polar Individual (Radar Plotly):** Diagnóstico multidimensional comparando al atleta seleccionado contra los promedios de su equipo en anotación, rebotes, asistencias, minutaje y uso de balón.
- **Roster Oficial Interactivo:** Tabla con búsqueda rápida por nombre y filtros por posición táctica (Base, Escolta, Alero, Ala-Pívot, Pívot).
