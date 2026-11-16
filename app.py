"""
app.py
Aplicación Interactiva para la Visualización y Análisis Predictivo de la Liga ABE (División I).
Desarrollada para la materia "Desarrollo de aplicaciones para la visualización de datos"
Universidad Pontificia Comillas - ICAI

Características principales:
1. Gráficos interactivos con Plotly (Radar táctico, gauge probabilístico, series temporales, cuadrantes).
2. Gráficos con Matplotlib para exponer resultados de modelados estadísticos (Odds Ratios, Curva de Calibración, ROC, Simulación Monte Carlo).
3. Interacción en 2-3 pasos para explorar cualquier encuentro del día entre equipos seleccionados.
4. Bloque de Análisis Automático fundamentado en reglas cuantitativas.
"""

import os
import sys
import streamlit as st
import pandas as pd
import numpy as np

# Asegurar path de importación
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.data_loader import ABEDataLoader
from src.models.win_predictor import ABEWinPredictor
from src.models.monte_carlo import ABEMonteCarloSimulator
from src.visualizations.plotly_charts import (
    create_radar_comparison,
    create_win_probability_gauge,
    create_rolling_performance_chart,
    create_league_efficiency_quadrant
)
from src.visualizations.matplotlib_charts import (
    plot_model_coefficients,
    plot_model_calibration_and_roc,
    plot_monte_carlo_distribution
)
from src.analysis import ABEAutomatedAnalysis

# Configuración de página
st.set_page_config(
    page_title="Liga ABE Analytics | Visualización & Predicción",
    page_icon="🏀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Estilos CSS personalizados para presentación académica
st.markdown("""
<style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 800;
        color: #0F172A;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        font-size: 1.05rem;
        color: #475569;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 16px;
        margin-bottom: 12px;
    }
    .auto-analysis-box {
        background-color: #EFF6FF;
        border-left: 5px solid #2563EB;
        padding: 18px;
        border-radius: 4px;
        margin-top: 15px;
        margin-bottom: 20px;
    }
    .badge-playoff {
        background-color: #DCFCE7;
        color: #166534;
        padding: 3px 8px;
        border-radius: 4px;
        font-weight: 600;
        font-size: 0.8em;
    }
    .badge-relegation {
        background-color: #FEE2E2;
        color: #991B1B;
        padding: 3px 8px;
        border-radius: 4px;
        font-weight: 600;
        font-size: 0.8em;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_system():
    """Inicializa y entrena el pipeline de datos y modelos."""
    loader = ABEDataLoader()
    predictor = ABEWinPredictor()
    standings = loader.get_standings()
    matches = loader.get_matches()
    predictor.train(matches, standings)
    
    mc_sim = ABEMonteCarloSimulator(predictor, loader)
    mc_summary, mc_positions = mc_sim.simulate_season(n_simulations=400)
    
    analyzer = ABEAutomatedAnalysis(loader)
    return loader, predictor, mc_summary, mc_positions, analyzer


# Cargar recursos
loader, predictor, mc_summary, mc_positions, analyzer = load_system()
teams_df = loader.get_teams()
standings_df = loader.get_standings()

# -------------------------------------------------------------
# BARRA LATERAL: INTERACCIONES DEL USUARIO (Interacciones 1, 2 y 3)
# -------------------------------------------------------------
st.sidebar.image("https://img.icons8.com/color/96/basketball.png", width=64)
st.sidebar.title("Liga ABE Analytics")
st.sidebar.caption("División I Varonil · Temporada Regular")

st.sidebar.markdown("---")
st.sidebar.subheader("🎯 Panel de Interacción")

# INTERACCIÓN 1: Selección de Fecha
available_dates = loader.get_available_dates()
# Encontrar una fecha con partidos interesantes (por ejemplo a mitad de temporada)
default_date_idx = min(15, len(available_dates) - 1)
selected_date = st.sidebar.selectbox(
    "1️⃣ Selecciona la Fecha del Encuentro:",
    options=available_dates,
    index=default_date_idx,
    help="Filtra los enfrentamientos disputados o programados en el calendario de la liga para este día."
)

# Partidos programados en esa fecha
matches_on_date = loader.get_matches_for_date(selected_date)

# INTERACCIÓN 2: Selección del Encuentro del Día
match_options = []
if not matches_on_date.empty:
    for _, row in matches_on_date.iterrows():
        label = f"{row['home_name']} (L) vs {row['away_name']} (V) [Jornada {row['jornada']}]"
        match_options.append((label, row["home_id"], row["away_id"], row["status"], row["match_id"]))

# Opción personalizada adicional para permitir comparar CUALQUIER pareja de equipos
custom_label = "➕ Seleccionar otro enfrentamiento personalizado..."
all_options_labels = [m[0] for m in match_options] + [custom_label]

selected_match_label = st.sidebar.selectbox(
    "2️⃣ Selecciona el Encuentro del Día:",
    options=all_options_labels,
    index=0 if match_options else len(all_options_labels) - 1,
    help="Elige un partido del calendario en la fecha seleccionada o define un choque personalizado."
)

if selected_match_label == custom_label:
    team_list = teams_df["name"].tolist()
    team_id_map = dict(zip(teams_df["name"], teams_df["id"]))
    col_h, col_a = st.sidebar.columns(2)
    with col_h:
        home_team_name = st.selectbox("Local:", options=team_list, index=0)
    with col_a:
        away_team_name = st.selectbox("Visitante:", options=team_list, index=1)
    home_id = team_id_map[home_team_name]
    away_id = team_id_map[away_team_name]
    match_status = "CUSTOM"
else:
    match_tuple = [m for m in match_options if m[0] == selected_match_label][0]
    home_id = match_tuple[1]
    away_id = match_tuple[2]
    match_status = match_tuple[3]

# INTERACCIÓN 3: Enfoque de Análisis / Tipo de Gráficos
analysis_mode = st.sidebar.radio(
    "3️⃣ Enfoque de Visualización:",
    options=[
        "🏀 Encuentro del Día (Plotly Interactivo)",
        "🔬 Resultados del Modelado (Matplotlib)",
        "📊 Tabla General & Diagnóstico de Equipos",
        "🎯 Visoría de Jugadores (Scouting)"
    ],
    index=0,
    help="Cambia entre la vista táctica interactiva, la validación del modelo estadístico, la tabla clasificatoria o el perfil de jugadores."
)

st.sidebar.markdown("---")
st.sidebar.info("""
**Universidad Pontificia Comillas - ICAI**  
*Desarrollo de Aplicaciones para Visualización de Datos*  
**Autor:** Jorge Alejandro Beltrán Rosales  
**Docente:** David Martin Corral Calvo
""")

# Obtener información de los dos equipos
home_info = loader.get_team_by_id(home_id)
away_info = loader.get_team_by_id(away_id)
home_stats = standings_df[standings_df["team_id"] == home_id].iloc[0]
away_stats = standings_df[standings_df["team_id"] == away_id].iloc[0]

# Predecir encuentro
prediction = predictor.predict_matchup(home_id, away_id, standings_df)
preview_diag = analyzer.generate_matchup_preview(home_id, away_id, prediction)

# -------------------------------------------------------------
# VISTA 1: ENCUENTRO DEL DÍA (PLOTLY INTERACTIVO)
# -------------------------------------------------------------
if analysis_mode == "🏀 Encuentro del Día (Plotly Interactivo)":
    st.markdown('<div class="main-title">Encuentro del Día: Preparación y Análisis Táctico</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="sub-title">Fecha seleccionada: <b>{selected_date}</b> · Enfrentamiento directo entre <b>{home_info["name"]}</b> (Local) y <b>{away_info["name"]}</b> (Visitante)</div>', unsafe_allow_html=True)
    
    # Tarjeta de cabecera con métricas rápidas
    col_team_a, col_vs, col_team_b = st.columns([5, 2, 5])
    
    with col_team_a:
        st.markdown(f"""
        <div style="background-color:{home_info['primary_color']}15; border-left:6px solid {home_info['primary_color']}; padding:14px; border-radius:6px;">
            <h3 style="margin:0; color:{home_info['primary_color']};">{home_info['name']} (Local)</h3>
            <p style="margin:4px 0 0 0; color:#475569;"><b>Campus:</b> {home_info['campus']} | <b>Posición:</b> {home_stats['Pos']}º ({home_stats['W']}-{home_stats['L']})</p>
            <p style="margin:2px 0 0 0; font-size:0.9em;"><b>Net Rating:</b> {home_stats['Net_Rating']:+.1f} | <b>Local:</b> {home_stats['Home']} | <b>Racha:</b> {home_stats['Streak']}</p>
        </div>
        """, unsafe_allow_html=True)
        
    with col_vs:
        st.markdown("""
        <div style="text-align:center; padding-top:15px;">
            <span style="font-size:1.8rem; font-weight:900; color:#94A3B8;">VS</span><br>
            <span style="font-size:0.8rem; color:#64748B;">División I ABE</span>
        </div>
        """, unsafe_allow_html=True)
        
    with col_team_b:
        st.markdown(f"""
        <div style="background-color:{away_info['primary_color']}15; border-right:6px solid {away_info['primary_color']}; padding:14px; border-radius:6px; text-align:right;">
            <h3 style="margin:0; color:{away_info['primary_color']};">{away_info['name']} (Visitante)</h3>
            <p style="margin:4px 0 0 0; color:#475569;"><b>Posición:</b> {away_stats['Pos']}º ({away_stats['W']}-{away_stats['L']}) | <b>Campus:</b> {away_info['campus']}</p>
            <p style="margin:2px 0 0 0; font-size:0.9em;"><b>Racha:</b> {away_stats['Streak']} | <b>Visita:</b> {away_stats['Away']} | <b>Net Rating:</b> {away_stats['Net_Rating']:+.1f}</p>
        </div>
        """, unsafe_allow_html=True)
        
    st.markdown("---")
    
    # Fila 1 de gráficos: Termómetro de Probabilidad (Plotly) y Radar Comparativo (Plotly)
    col_gauge, col_radar = st.columns([5, 6])
    
    with col_gauge:
        st.subheader("🔮 Probabilidad Predictiva de Victoria")
        gauge_fig = create_win_probability_gauge(
            prediction["home_prob_pct"],
            home_info["short_name"],
            away_info["short_name"],
            home_info["primary_color"],
            away_info["primary_color"]
        )
        st.plotly_chart(gauge_fig, use_container_width=True)
        
        ci = prediction["ci_90"]
        st.markdown(f"""
        <div style="background:#F1F5F9; padding:10px 14px; border-radius:6px; font-size:0.9em; text-align:center;">
            <b>Intervalo de confianza 90%:</b> [{ci[0]}% - {ci[1]}%] para victoria local<br>
            <span style="color:#64748B;">Margen proyectado de puntos (Spread): <b>{prediction['expected_point_margin']:+.1f} pts</b></span>
        </div>
        """, unsafe_allow_html=True)
        
    with col_radar:
        st.subheader("⚡ Radar Comparativo de Fortalezas (Plotly)")
        radar_fig = create_radar_comparison(
            home_stats,
            away_stats,
            home_info["short_name"],
            away_info["short_name"],
            home_info["primary_color"],
            away_info["primary_color"]
        )
        st.plotly_chart(radar_fig, use_container_width=True)

    # BLOQUE DE ANÁLISIS AUTOMÁTICO (Requisito explícito de la propuesta)
    st.markdown('<div class="auto-analysis-box">', unsafe_allow_html=True)
    st.markdown(f"### 🤖 Análisis Automático: Diagnóstico Táctico del Encuentro")
    st.markdown(f"**Síntesis:** {preview_diag['summary_text']}")
    st.markdown("**Factores Clave Cuantitativos:**")
    for kf in preview_diag["key_factors"]:
        st.markdown(f"- {kf}")
    st.markdown('</div>', unsafe_allow_html=True)

    # Fila 2: Evolución temporal (Plotly) y Cuadrante de Liga (Plotly)
    col_roll, col_quad = st.columns([6, 6])
    
    history_h = loader.get_team_history(home_id)
    history_a = loader.get_team_history(away_id)
    
    with col_roll:
        st.subheader("📈 Evolución de Rendimiento Reciente (Plotly)")
        roll_fig = create_rolling_performance_chart(
            history_h,
            history_a,
            home_info["short_name"],
            away_info["short_name"],
            home_info["primary_color"],
            away_info["primary_color"]
        )
        st.plotly_chart(roll_fig, use_container_width=True)
        
    with col_quad:
        st.subheader("🗺️ Ubicación en Cuadrante de la Liga (Plotly)")
        quad_fig = create_league_efficiency_quadrant(standings_df, home_id, away_id)
        st.plotly_chart(quad_fig, use_container_width=True)

# -------------------------------------------------------------
# VISTA 2: RESULTADOS DEL MODELADO (MATPLOTLIB)
# -------------------------------------------------------------
elif analysis_mode == "🔬 Resultados del Modelado (Matplotlib)":
    st.markdown('<div class="main-title">Resultados del Modelado Estadístico y Predictivo</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Visualizaciones generadas con <b>Matplotlib</b> para exponer la estructura, coeficientes y validación del modelo, así como simulaciones estocásticas Monte Carlo.</div>', unsafe_allow_html=True)
    
    # Métricas del modelo en badges
    m = predictor.metrics
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Exactitud Global (Accuracy)", f"{m.get('accuracy', 0)*100:.1f}%", help="Porcentaje de partidos correctamente clasificados.")
    c2.metric("Área Bajo Curva ROC (AUC)", f"{m.get('roc_auc', 0):.3f}", help="Capacidad de discriminación probabilística (1.0 es perfecto).")
    c3.metric("Brier Score", f"{m.get('brier_score', 0):.3f}", help="Calidad de calibración de probabilidades (menor es mejor).")
    c4.metric("Tamaño Muestral", f"{m.get('n_samples', 0)} partidos", help="Partidos disputados analizados en el dataset.")
    
    st.markdown("---")
    
    # 1. Gráfico Matplotlib: Explicabilidad y Coeficientes del Modelo
    st.subheader("1. Coeficientes e Importancia de Factores (Matplotlib)")
    st.caption("Visualización del impacto estandarizado de cada variable en la probabilidad de ganar (Log-Odds y Odds Ratio).")
    fig_coef = plot_model_coefficients(predictor)
    st.pyplot(fig_coef)
    
    # Tabla interpretativa
    with st.expander("Ver tabla completa de Odds Ratios y factores estadísticos"):
        st.dataframe(predictor.get_coefficients_summary(), use_container_width=True)
        
    st.markdown("---")
    
    # 2. Gráfico Matplotlib: Curva de Calibración y Curva ROC
    st.subheader("2. Diagnóstico de Calibración y Rendimiento ROC (Matplotlib)")
    st.caption("Valida que las probabilidades generadas reflejen la frecuencia empírica real (evita sobreconfianza).")
    fig_calib = plot_model_calibration_and_roc(predictor)
    st.pyplot(fig_calib)
    
    st.markdown("---")
    
    # 3. Gráfico Matplotlib: Distribución Monte Carlo para el equipo seleccionado
    st.subheader(f"3. Simulación Estocástica Monte Carlo: Proyección Final para {home_info['name']} (Matplotlib)")
    st.caption(f"Distribución de posición final estimada tras 400 simulaciones de las jornadas pendientes de Liga ABE.")
    fig_mc = plot_monte_carlo_distribution(mc_positions, home_info["name"], home_id, home_info["primary_color"])
    st.pyplot(fig_mc)
    
    # Detalle cuantitativo de la simulación
    home_mc = mc_summary[mc_summary["team_id"] == home_id].iloc[0]
    col_p1, col_p2, col_p3 = st.columns(3)
    col_p1.markdown(f"""
    <div class="metric-card" style="border-left:4px solid #22C55E;">
        <span style="font-size:0.85em; color:#64748B;">Probabilidad 'Ocho Grandes' (Playoffs)</span>
        <h2 style="margin:0; color:#166534;">{home_mc['playoff_prob']}%</h2>
        <span style="font-size:0.8em; color:#475569;">Puestos 1º al 8º</span>
    </div>
    """, unsafe_allow_html=True)
    
    col_p2.markdown(f"""
    <div class="metric-card" style="border-left:4px solid #F59E0B;">
        <span style="font-size:0.85em; color:#64748B;">Permanencia Segura (División I)</span>
        <h2 style="margin:0; color:#B45309;">{home_mc['safe_prob']}%</h2>
        <span style="font-size:0.8em; color:#475569;">Puestos 9º al 16º</span>
    </div>
    """, unsafe_allow_html=True)
    
    col_p3.markdown(f"""
    <div class="metric-card" style="border-left:4px solid #EF4444;">
        <span style="font-size:0.85em; color:#64748B;">Riesgo de Descenso (División II)</span>
        <h2 style="margin:0; color:#991B1B;">{home_mc['relegation_prob']}%</h2>
        <span style="font-size:0.8em; color:#475569;">Puestos 17º y 18º</span>
    </div>
    """, unsafe_allow_html=True)

# -------------------------------------------------------------
# VISTA 3: TABLA GENERAL & DIAGNÓSTICO DE EQUIPOS
# -------------------------------------------------------------
elif analysis_mode == "📊 Tabla General & Diagnóstico de Equipos":
    st.markdown('<div class="main-title">Tabla de Posiciones y Diagnóstico de Equipos</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Clasificación oficial de División I de la Liga ABE con métricas avanzadas y simulaciones de cierre de temporada.</div>', unsafe_allow_html=True)
    
    # Formatear tabla
    display_df = standings_df[[
        "Pos", "team_name", "GP", "W", "L", "PCT", "DIFF", "PPG", "OPP_PPG",
        "Home", "Away", "L5", "Streak", "Off_Rating", "Def_Rating", "Net_Rating"
    ]].copy()
    display_df.rename(columns={
        "team_name": "Equipo",
        "GP": "JJ", "W": "JG", "L": "JP", "DIFF": "Dif", "PPG": "PF/J", "OPP_PPG": "PC/J",
        "Home": "Local", "Away": "Visita", "Streak": "Racha",
        "Off_Rating": "Off Rtg", "Def_Rating": "Def Rtg", "Net_Rating": "Net Rtg"
    }, inplace=True)
    
    st.dataframe(display_df, use_container_width=True, hide_index=True)
    
    st.markdown("---")
    
    # Diagnóstico automático del equipo seleccionado
    st.subheader(f"📋 Bloque de Diagnóstico Automático: {home_info['name']}")
    team_diag = analyzer.generate_team_diagnosis(home_id, mc_summary)
    
    st.markdown(f"""
    <div class="auto-analysis-box">
        <h4>Resumen Estructurado del Equipo</h4>
        <p style="font-size:1.05rem; line-height:1.6;">{team_diag['summary_text']}</p>
    </div>
    """, unsafe_allow_html=True)
    
    col_str, col_weak = st.columns(2)
    with col_str:
        st.markdown("##### 🟢 Fortalezas Identificadas:")
        for s in team_diag["strengths"]:
            st.markdown(f"- {s}")
    with col_weak:
        st.markdown("##### 🔴 Áreas de Oportunidad / Debilidades:")
        for w in team_diag["weaknesses"]:
            st.markdown(f"- {w}")

# -------------------------------------------------------------
# VISTA 4: VISORÍA DE JUGADORES (SCOUTING)
# -------------------------------------------------------------
elif analysis_mode == "🎯 Visoría de Jugadores (Scouting)":
    st.markdown('<div class="main-title">Módulo de Visoría de Jugadores (Scouting)</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="sub-title">Filtrado y análisis del rendimiento individual de los jugadores de <b>{home_info["name"]}</b> y comparación en la liga.</div>', unsafe_allow_html=True)
    
    roster = loader.get_team_players(home_id)
    
    # Métricas de líderes
    top_scorer = roster.iloc[0]
    top_rebounder = roster.sort_values("rpg", ascending=False).iloc[0]
    top_assister = roster.sort_values("apg", ascending=False).iloc[0]
    
    c1, c2, c3 = st.columns(3)
    c1.metric("Líder Anotador", f"{top_scorer['name']} (#{top_scorer['jersey']})", f"{top_scorer['ppg']} PPG")
    c2.metric("Líder Reboteador", f"{top_rebounder['name']} (#{top_rebounder['jersey']})", f"{top_rebounder['rpg']} RPG")
    c3.metric("Líder Asistencias", f"{top_assister['name']} (#{top_assister['jersey']})", f"{top_assister['apg']} APG")
    
    st.markdown("---")
    
    st.subheader(f"Plantilla y Estadísticas: {home_info['name']}")
    roster_display = roster[["jersey", "name", "position", "ppg", "rpg", "apg", "mpg", "usage_pct", "is_starter"]].copy()
    roster_display.rename(columns={
        "jersey": "#", "name": "Jugador", "position": "Posición",
        "ppg": "Puntos (PPG)", "rpg": "Rebotes (RPG)", "apg": "Asistencias (APG)",
        "mpg": "Minutos (MPG)", "usage_pct": "% Uso (USG)", "is_starter": "Titular"
    }, inplace=True)
    st.dataframe(roster_display, use_container_width=True, hide_index=True)
