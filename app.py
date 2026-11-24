"""
app.py
Plataforma de Visualización y Análisis Predictivo - Liga ABE (División I).
Temporada 2026-2027 · Datos oficiales sincronizados con Genius Sports y abemexico.org
Universidad Pontificia Comillas - ICAI
Estudiante: Jorge Alejandro Beltrán Rosales | Docente: David Martín Corral Calvo
"""

import os
import sys
import time
from datetime import datetime
import streamlit as st
import pandas as pd
import numpy as np

# Configurar path raíz
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.data_loader import ABEDataLoader, format_date_es
from src.models.win_predictor import ABEWinPredictor
from src.models.monte_carlo import ABEMonteCarloSimulator
from src.visualizations.plotly_charts import (
    create_radar_comparison,
    create_win_probability_gauge,
    create_rolling_performance_chart,
    create_match_boxscore_chart,
    create_league_efficiency_quadrant,
    create_player_scouting_scatter,
    create_top_scorers_bar,
    create_player_radar_chart,
    create_player_comparison_radar
)
from src.visualizations.matplotlib_charts import (
    plot_model_coefficients,
    plot_model_calibration_and_roc,
    plot_monte_carlo_distribution
)
from src.analysis import ABEAutomatedAnalysis

# Configuración de página
st.set_page_config(
    page_title="Liga ABE Analytics | Temporada 2026-2027",
    page_icon="🏀",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Estilos CSS modernos adaptables a modo claro y nocturno
st.markdown("""
<style>
    .header-container {
        padding: 10px 0 16px 0;
        border-bottom: 1px solid rgba(148, 163, 184, 0.25);
        margin-bottom: 20px;
    }
    .header-title {
        font-size: 2.1rem;
        font-weight: 800;
        color: var(--text-color, #F8FAFC);
        margin: 0;
        letter-spacing: -0.5px;
    }
    .header-subtitle {
        font-size: 0.95rem;
        color: var(--text-color, #94A3B8);
        opacity: 0.85;
        margin-top: 4px;
    }
    .filter-card {
        background-color: rgba(148, 163, 184, 0.08);
        border: 1px solid rgba(148, 163, 184, 0.22);
        border-radius: 10px;
        padding: 16px 20px;
        margin-bottom: 22px;
    }
    .team-profile-banner {
        background: linear-gradient(135deg, rgba(30, 41, 59, 0.7), rgba(15, 23, 42, 0.85));
        border: 1px solid rgba(148, 163, 184, 0.28);
        border-radius: 12px;
        padding: 22px;
        margin-bottom: 25px;
        backdrop-filter: blur(8px);
    }
    .match-scoreboard-card {
        background-color: rgba(255, 255, 255, 0.04);
        border: 1px solid rgba(148, 163, 184, 0.25);
        border-radius: 12px;
        padding: 22px;
        margin-bottom: 22px;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.15);
    }
    .score-badge-finished {
        background-color: rgba(34, 197, 94, 0.18);
        color: #4ADE80;
        border: 1px solid rgba(34, 197, 94, 0.35);
        font-weight: 700;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.82rem;
        display: inline-block;
    }
    .score-badge-scheduled {
        background-color: rgba(59, 130, 246, 0.18);
        color: #60A5FA;
        border: 1px solid rgba(59, 130, 246, 0.35);
        font-weight: 700;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.82rem;
        display: inline-block;
    }
    .ai-box {
        background-color: rgba(34, 197, 94, 0.10);
        border-left: 5px solid #22C55E;
        border: 1px solid rgba(34, 197, 94, 0.3);
        border-left-width: 5px;
        padding: 18px 22px;
        border-radius: 8px;
        margin-top: 15px;
        margin-bottom: 20px;
        color: var(--text-color, #F8FAFC);
    }
    .ai-chart-note {
        background-color: rgba(59, 130, 246, 0.08);
        border-left: 4px solid #3B82F6;
        border-radius: 6px;
        padding: 12px 16px;
        margin-top: 10px;
        margin-bottom: 22px;
        border: 1px solid rgba(59, 130, 246, 0.2);
        border-left-width: 4px;
    }
    .ai-tag {
        display: inline-block;
        font-size: 0.78rem;
        font-weight: 700;
        color: #60A5FA;
        letter-spacing: 0.5px;
        text-transform: uppercase;
        margin-bottom: 4px;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 10px;
    }
    .stTabs [data-baseweb="tab"] {
        padding: 10px 18px;
        font-weight: 600;
        border-radius: 6px;
    }
</style>
""", unsafe_allow_html=True)


def render_ai_chart_note(explanation_text, key_id=None):
    """Renderiza una tarjeta de síntesis explicativa de la IA con efecto de streaming."""
    st.markdown("""
    <div class="ai-chart-note">
        <span class="ai-tag">💡 Diagnóstico IA de la Gráfica</span>
    """, unsafe_allow_html=True)
    
    def stream_words():
        words = explanation_text.split(" ")
        for w in words:
            yield w + " "
            time.sleep(0.010)
            
    st.write_stream(stream_words)
    st.markdown("</div>", unsafe_allow_html=True)


@st.cache_resource
def load_system():
    loader = ABEDataLoader()
    predictor = ABEWinPredictor()
    standings = loader.get_standings()
    matches = loader.get_matches()
    predictor.train(matches, standings)
    
    mc_sim = ABEMonteCarloSimulator(predictor, loader)
    mc_summary, mc_positions = mc_sim.simulate_season(n_simulations=400)
    
    analyzer = ABEAutomatedAnalysis(loader)
    return loader, predictor, mc_summary, mc_positions, analyzer


# Cargar estado
loader, predictor, mc_summary, mc_positions, analyzer = load_system()
teams_df = loader.get_teams()
standings_df = loader.get_standings()

# ENCABEZADO SUPERIOR
st.markdown("""
<div class="header-container">
    <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap;">
        <div>
            <div class="header-title">Liga ABE Analytics & Prediction</div>
            <div class="header-subtitle">Asociación de Basquetbol Estudiantil (México) · División I Varonil · Temporada 2026-2027</div>
        </div>
        <div style="text-align: right; font-size: 0.85rem; color: #94A3B8;">
            <b>Universidad Pontificia Comillas - ICAI</b><br>
            <i>Desarrollo de aplicaciones para la visualización de datos</i>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# FICHA TÉCNICA Y EXPLICACIÓN PARA PRESENTACIÓN ACADÉMICA
with st.expander("ℹ️ Ficha Técnica y Explicación del Proyecto (Presentación Académica)", expanded=False):
    st.markdown("""
    ### Presentación Ejecutiva y Académica del Proyecto
    **Estudiante:** Jorge Alejandro Beltrán Rosales  
    **Docente:** David Martín Corral Calvo  
    **Asignatura:** Desarrollo de aplicaciones para la visualización de datos — Grado en Ingeniería  
    **Universidad Pontificia Comillas - ICAI**  

    ---

    #### 1. Justificación y Propuesta de Valor
    La **Liga ABE (División I)** reúne a las 19 universidades de mayor nivel competitivo en México. Históricamente, los cuerpos técnicos y visores han tomado decisiones tácticas con hojas de anotación básicas. Este proyecto construye una solución integral de analítica avanzada que:
    1. **Sistematiza el scouting y preparación de partidos:** Contrasta estilos de juego a través de los *Four Factors de Dean Oliver* (tiro efectivo eFG%, pérdidas, rebote ofensivo y tiro libre) y el *Net Rating* estandarizado por 100 posesiones.
    2. **Aporta rigor probabilístico sin cajas negras:** Incorpora una Regresión Logística interpretable donde cada variable tiene un peso medible (*Odds Ratio* $e^\beta$), respaldado por curvas de calibración probabilística (*Reliability Diagram*) y análisis ROC.
    3. **Proyecta el cierre de temporada con Monte Carlo:** Simula 400 iteraciones estocásticas de todo el calendario restante para cuantificar probabilidades matemáticas de clasificar al torneo final (**'Los Ocho Grandes'**, puestos 1º a 8º) o el riesgo de **descenso a División II** (puestos 18º y 19º).

    ---

    #### 2. Cumplimiento de los Requisitos de Evaluación del Docente
    - **Requisito 1 (Python con Plotly):** Gráficos interactivos multidimensionales: radar polar táctico de 6 factores, termómetro de probabilidad de victoria con intervalo de confianza al 90%, evolución temporal con medias móviles a 5 partidos, cuadrante de eficiencia ofensiva vs defensiva y mapas de dispersión de visoría (MPG vs PPG vs USG%).
    - **Requisito 2 (Visualizaciones Matplotlib para Modelado):** Panel dedicado con figuras académicas en modo oscuro/claro:
      - Coeficientes estandarizados y Razón de Momios (*Odds Ratios* $e^\beta$).
      - Diagnóstico de calibración probabilística (Brier Score) y Curva ROC (AUC).
      - Histograma y curvas de densidad estocástica de Monte Carlo con franjas de zonas críticas (Ocho Grandes, Permanencia y Descenso).
    - **Requisito 3 (Interacción en 2 a 3 pasos):** Barra interactiva para seleccionar fecha del calendario (con número de día, mes en letra y año), seleccionar el encuentro oficial programado o configurar un duelo personalizado en tiempo real.

    ---

    #### 3. Fuentes de Datos Oficiales y Depuración de Cuerpo Técnico
    - **Extracción directa:** Conectado con la plataforma oficial de la Liga ABE y **Genius Sports** (Competición 49738: *ABE Varonil División I 2026-27*).
    - **Depuración rigurosa:** Se filtró y excluyó el 100% de los 121 integrantes de cuerpos técnicos (entrenadores, asistentes, fisioterapeutas, médicos y delegados) que previamente se mezclaban en los registros, consolidando una base de datos limpia de **313 estudiantes-atletas oficiales** con estadísticas avanzadas de temporada.
    - **Recolección automatizada:** Algoritmo de comprobación automática al inicio del sistema (`auto_sync_if_needed`) con arquitectura lista para cron diario.
    """)

# -------------------------------------------------------------
# TIRA SUPERIOR DE PESTAÑAS (NAVEGACIÓN PRINCIPAL)
# -------------------------------------------------------------
tab_encuentro, tab_modelado, tab_tabla, tab_visorias = st.tabs([
    "Encuentro del Día",
    "Resultados del Modelado",
    "Tabla General y Diagnóstico",
    "Visoría de Jugadores"
])

# =============================================================
# PESTAÑA 1: ENCUENTRO DEL DÍA
# =============================================================
with tab_encuentro:
    # CAJA DE FILTRADO DIRECTO EN LA VENTANA
    st.markdown('<div class="filter-card">', unsafe_allow_html=True)
    st.markdown("##### Selector de Encuentro y Fecha")
    
    col_f1, col_f2 = st.columns([5, 7])
    
    # 1. Selector de Fecha (número de día, mes en letra, año)
    dates_info = loader.get_available_dates_info()
    date_labels = [d["full_label"] for d in dates_info]
    
    # Índice por defecto: jornada más próxima automáticamente
    default_date_idx = loader.get_default_date_index()
            
    with col_f1:
        selected_date_label = st.selectbox(
            "Selecciona la Fecha del Calendario:",
            options=date_labels,
            index=default_date_idx,
            help="Elige la fecha con número de día, mes en letra y año para filtrar los partidos correspondientes."
        )
        selected_date_obj = dates_info[date_labels.index(selected_date_label)]
        selected_date_raw = selected_date_obj["raw"]
        selected_date_display = selected_date_obj["display"]

    # 2. Selector del Encuentro programado en esa fecha
    matches_on_date = loader.get_matches_for_date(selected_date_raw)
    
    match_options_labels = []
    match_data_map = {}
    
    if not matches_on_date.empty:
        for _, row in matches_on_date.iterrows():
            if row["status"] == "FINISHED":
                status_tag = f"FINALIZADO ({row['home_score']} - {row['away_score']})"
            else:
                status_tag = f"PROGRAMADO (Jornada {row['jornada']})"
            lbl = f"{status_tag} | {row['home_name']} (L) vs {row['away_name']} (V)"
            match_options_labels.append(lbl)
            match_data_map[lbl] = row
            
    custom_duel_lbl = "Personalizar otro enfrentamiento entre 2 equipos..."
    all_match_choices = match_options_labels + [custom_duel_lbl]
    
    with col_f2:
        selected_match_choice = st.selectbox(
            f"Encuentros del día ({selected_date_display}):",
            options=all_match_choices,
            index=0,
            help="Partidos disputados o en agenda para esta fecha en la Liga ABE."
        )

    # Si se selecciona duelo personalizado
    is_custom = (selected_match_choice == custom_duel_lbl)
    if is_custom:
        c_h, c_a = st.columns(2)
        team_names = teams_df["name"].tolist()
        id_by_name = dict(zip(teams_df["name"], teams_df["id"]))
        with c_h:
            h_sel = st.selectbox("Equipo Local:", team_names, index=0)
        with c_a:
            a_sel = st.selectbox("Equipo Visitante:", team_names, index=1)
        home_id = id_by_name[h_sel]
        away_id = id_by_name[a_sel]
        current_match = None
        match_status = "SCHEDULED"
    else:
        current_match = match_data_map[selected_match_choice]
        home_id = current_match["home_id"]
        away_id = current_match["away_id"]
        match_status = current_match["status"]
        
    st.markdown('</div>', unsafe_allow_html=True)

    # Datos de los equipos seleccionados
    home_team = loader.get_team_by_id(home_id)
    away_team = loader.get_team_by_id(away_id)
    home_stats = standings_df[standings_df["team_id"] == home_id].iloc[0]
    away_stats = standings_df[standings_df["team_id"] == away_id].iloc[0]

    # TARJETA PRINCIPAL DEL PARTIDO (ADAPTADA A MODO NOCTURNO)
    st.markdown(f"""
    <div class="match-scoreboard-card">
        <div style="text-align: center; margin-bottom: 12px;">
            <span style="font-size: 0.88rem; color: #94A3B8; font-weight: 600; text-transform: uppercase; letter-spacing: 0.5px;">FECHA DEL ENCUENTRO: {selected_date_display}</span><br>
            {"<span class='score-badge-finished'>PARTIDO FINALIZADO</span>" if match_status == 'FINISHED' else "<span class='score-badge-scheduled'>PARTIDO PROGRAMADO</span>"}
        </div>
        <div style="display: flex; justify-content: space-around; align-items: center; flex-wrap: wrap;">
            <div style="text-align: center; flex: 1; min-width: 200px;">
                <h2 style="color: {home_team['primary_color'] if home_team['primary_color'] != '#000000' else '#38BDF8'}; margin: 0; font-size: 1.7rem;">{home_team['name']}</h2>
                <span style="font-size: 0.88rem; color: #94A3B8;">Local · Posición {home_stats['Pos']}º ({home_stats['W']}-{home_stats['L']})</span>
            </div>
            <div style="text-align: center; padding: 0 25px;">
                {f"<div style='font-size: 2.8rem; font-weight: 900; color: var(--text-color, #F8FAFC);'>{int(current_match['home_score'])} - {int(current_match['away_score'])}</div><span style='color: #94A3B8; font-size: 0.85rem;'>Marcador Final</span>" if match_status == 'FINISHED' else "<div style='font-size: 2.2rem; font-weight: 800; color: #64748B;'>VS</div><span style='color: #94A3B8; font-size: 0.85rem;'>Por Disputarse</span>"}
            </div>
            <div style="text-align: center; flex: 1; min-width: 200px;">
                <h2 style="color: {away_team['primary_color'] if away_team['primary_color'] != '#000000' else '#F43F5E'}; margin: 0; font-size: 1.7rem;">{away_team['name']}</h2>
                <span style="font-size: 0.88rem; color: #94A3B8;">Visitante · Posición {away_stats['Pos']}º ({away_stats['W']}-{away_stats['L']})</span>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Duelo de figuras y duplas anotadoras oficiales
    h_players = loader.get_team_players(home_id)
    a_players = loader.get_team_players(away_id)
    
    with st.expander("Ver Referentes Ofensivos Oficiales de Ambos Conjuntos", expanded=False):
        c_lh, c_la = st.columns(2)
        with c_lh:
            st.markdown(f"**Referentes de {home_team['short_name']} (Plantilla Oficial):**")
            for _, pl in h_players.head(3).iterrows():
                d_str = f"#{int(float(pl['jersey']))}" if pd.notna(pl['jersey']) and str(pl['jersey']).lower() != 'nan' else "S/N"
                st.markdown(f"- **{pl['name']}** ({d_str} · {pl['position']}): `{pl['ppg']:.1f} PPG` | `{pl['rpg']:.1f} RPG` | `{pl['apg']:.1f} APG`")
        with c_la:
            st.markdown(f"**Referentes de {away_team['short_name']} (Plantilla Oficial):**")
            for _, pl in a_players.head(3).iterrows():
                d_str = f"#{int(float(pl['jersey']))}" if pd.notna(pl['jersey']) and str(pl['jersey']).lower() != 'nan' else "S/N"
                st.markdown(f"- **{pl['name']}** ({d_str} · {pl['position']}): `{pl['ppg']:.1f} PPG` | `{pl['rpg']:.1f} RPG` | `{pl['apg']:.1f} APG`")

    # ---------------------------------------------------------
    # ANIMACIÓN Y BOTÓN: "CONSEJO IA"
    # ---------------------------------------------------------
    st.markdown("#### Inteligencia Artificial del Encuentro")
    
    # Clave de estado para persistir el análisis al interactuar
    session_ai_key = f"ai_advice_{home_id}_{away_id}_{selected_date_raw}_{match_status}"
    
    col_btn, col_hint = st.columns([3, 7])
    with col_btn:
        btn_consejo = st.button("🤖 Consejo IA", type="primary", use_container_width=True)
    with col_hint:
        st.caption("Presiona para ejecutar el diagnóstico probabilístico y la conclusión táctica generada por el agente de IA.")

    if btn_consejo:
        st.session_state[session_ai_key] = True

    if st.session_state.get(session_ai_key, False):
        with st.spinner("🧠 Analizando variables tácticas, Four Factors, localía y tendencias recientes..."):
            time.sleep(0.5)  # Animación de procesamiento
            
        st.markdown('<div class="ai-box">', unsafe_allow_html=True)
        if match_status == "FINISHED":
            diag = analyzer.generate_match_conclusion(current_match)
            st.markdown(f"### Conclusión Táctica del Partido (Post-Game)")
            st.markdown(f"**Vencedor:** <b style='color:#4ADE80;'>{diag['winner_name']}</b> por diferencia de {diag['margin']} puntos.", unsafe_allow_html=True)
            
            # Efecto typewriter / streaming de la síntesis
            def stream_text():
                words = diag['summary_text'].split(" ")
                for w in words:
                    yield w + " "
                    time.sleep(0.012)
                    
            st.write_stream(stream_text)
            st.markdown("**Factores Estadísticos Decisivos:**")
            for factor in diag["key_factors"]:
                st.markdown(f"- {factor}")
        else:
            pred = predictor.predict_matchup(home_id, away_id, standings_df)
            diag = analyzer.generate_matchup_preview(home_id, away_id, pred)
            st.markdown(f"### Pronóstico Táctico Pre-Partido")
            
            def stream_text_pre():
                words = diag['summary_text'].split(" ")
                for w in words:
                    yield w + " "
                    time.sleep(0.012)
                    
            st.write_stream(stream_text_pre)
            st.markdown("**Claves para el Encuentro:**")
            for factor in diag["key_factors"]:
                st.markdown(f"- {factor}")
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("---")

    # ---------------------------------------------------------
    # SECCIÓN DE VISUALIZACIONES INTERACTIVAS (PLOTLY) CON RESUMEN IA
    # ---------------------------------------------------------
    if match_status == "FINISHED":
        st.subheader("Estadísticas Oficiales y Desglose del Partido (Plotly)")
        col_box, col_radar = st.columns([6, 6])
        with col_box:
            box_fig = create_match_boxscore_chart(
                current_match,
                home_team["short_name"],
                away_team["short_name"],
                home_team["primary_color"],
                away_team["primary_color"]
            )
            st.plotly_chart(box_fig, use_container_width=True)
            exp_box = f"En este enfrentamiento, {current_match['home_name']} ({current_match['home_score']} pts) y {current_match['away_name']} ({current_match['away_score']} pts) definieron el choque mediante la eficacia en tiro y el control de rebotes en segundas oportunidades."
            render_ai_chart_note(exp_box, key_id="box_note")
            
        with col_radar:
            radar_fig = create_radar_comparison(
                home_stats,
                away_stats,
                home_team["short_name"],
                away_team["short_name"],
                home_team["primary_color"],
                away_team["primary_color"]
            )
            st.plotly_chart(radar_fig, use_container_width=True)
            exp_radar = analyzer.explain_chart_radar(home_team["short_name"], away_team["short_name"], home_stats, away_stats)
            render_ai_chart_note(exp_radar, key_id="radar_note_fin")
    else:
        st.subheader("Pronóstico Probabilístico y Radar Táctico (Plotly)")
        pred = predictor.predict_matchup(home_id, away_id, standings_df)
        col_gauge, col_radar = st.columns([5, 6])
        with col_gauge:
            gauge_fig = create_win_probability_gauge(
                pred["home_prob_pct"],
                home_team["short_name"],
                away_team["short_name"],
                home_team["primary_color"],
                away_team["primary_color"]
            )
            st.plotly_chart(gauge_fig, use_container_width=True)
            ci = pred["ci_90"]
            st.info(f"**Intervalo de confianza 90%:** [{ci[0]}% - {ci[1]}%] para victoria local | **Spread proyectado:** {pred['expected_point_margin']:+.1f} pts")
            exp_gauge = f"El modelo de Regresión Logística proyecta una probabilidad de victoria del {pred['home_prob_pct']}% para {home_team['short_name']} (con margen estimado de {abs(pred['expected_point_margin']):.1f} puntos). El factor localía compensa el diferencial de posesiones."
            render_ai_chart_note(exp_gauge, key_id="gauge_note")
            
        with col_radar:
            radar_fig = create_radar_comparison(
                home_stats,
                away_stats,
                home_team["short_name"],
                away_team["short_name"],
                home_team["primary_color"],
                away_team["primary_color"]
            )
            st.plotly_chart(radar_fig, use_container_width=True)
            exp_radar = analyzer.explain_chart_radar(home_team["short_name"], away_team["short_name"], home_stats, away_stats)
            render_ai_chart_note(exp_radar, key_id="radar_note_sched")

    # Fila adicional: Evolución temporal de 5 juegos y Cuadrante de la liga
    col_roll, col_quad = st.columns([6, 6])
    history_h = loader.get_team_history(home_id)
    history_a = loader.get_team_history(away_id)
    
    with col_roll:
        st.subheader("Evolución de Rendimiento Reciente (Plotly)")
        roll_fig = create_rolling_performance_chart(
            history_h, history_a,
            home_team["short_name"], away_team["short_name"],
            home_team["primary_color"], away_team["primary_color"]
        )
        st.plotly_chart(roll_fig, use_container_width=True)
        exp_roll = analyzer.explain_chart_rolling(home_team["short_name"], away_team["short_name"], history_h, history_a)
        render_ai_chart_note(exp_roll, key_id="roll_note")
        
    with col_quad:
        st.subheader("Cuadrante de Eficiencia en la Liga (Plotly)")
        quad_fig = create_league_efficiency_quadrant(standings_df, home_id, away_id)
        st.plotly_chart(quad_fig, use_container_width=True)
        exp_quad = analyzer.explain_chart_quadrant(home_team["short_name"], away_team["short_name"], standings_df, home_id, away_id)
        render_ai_chart_note(exp_quad, key_id="quad_note")


# =============================================================
# PESTAÑA 2: RESULTADOS DEL MODELADO (MATPLOTLIB) CON PERFIL DE EQUIPO
# =============================================================
with tab_modelado:
    st.markdown("### Resultados del Modelado Estadístico y Predictivo")
    st.markdown("Visualizaciones de rigor científico generadas con **Matplotlib** para exponer la arquitectura, calibración y proyecciones estocásticas del modelo.")
    
    # ---------------------------------------------------------
    # SELECTOR GLOBAL DE EQUIPO Y PERFIL VISUAL DESTACADO
    # ---------------------------------------------------------
    st.markdown('<div class="filter-card">', unsafe_allow_html=True)
    team_model_select = st.selectbox(
        "Seleccionar equipo para análisis de modelado y proyección estocástica:",
        options=teams_df["name"].tolist(),
        index=0,
        help="Elige el equipo para desplegar su ficha de rendimiento y distribución de cierre de temporada."
    )
    st.markdown('</div>', unsafe_allow_html=True)
    
    t_id_mc = dict(zip(teams_df["name"], teams_df["id"]))[team_model_select]
    team_obj_mc = loader.get_team_by_id(t_id_mc)
    team_stats_mc = standings_df[standings_df["team_id"] == t_id_mc].iloc[0]
    team_mc_data = mc_summary[mc_summary["team_id"] == t_id_mc].iloc[0]
    
    # TARJETA PERFIL DE EQUIPO
    p_color = team_obj_mc.get("primary_color", "#3B82F6")
    if p_color == "#000000":
        p_color = "#38BDF8"
        
    st.markdown(f"""
    <div class="team-profile-banner" style="border-left: 6px solid {p_color};">
        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; margin-bottom:12px;">
            <div>
                <span style="font-size:0.8rem; letter-spacing:1px; text-transform:uppercase; color:#94A3B8;">Perfil de Equipo Seleccionado</span>
                <h2 style="color:{p_color}; margin:2px 0 6px 0; font-size:1.8rem;">{team_obj_mc['name']}</h2>
                <span style="font-size:0.92rem; color:#CBD5E1;">
                    División I Varonil · <b>Posición Actual: {team_stats_mc['Pos']}º</b> | Récord: <b>{team_stats_mc['W']}G - {team_stats_mc['L']}P</b> | PCT: <b>{team_stats_mc['PCT']*100:.1f}%</b>
                </span>
            </div>
            <div style="text-align:right;">
                <span style="background:rgba(59,130,246,0.18); color:#60A5FA; padding:6px 14px; border-radius:20px; font-weight:700; font-size:0.85rem;">
                    Net Rating: {team_stats_mc['Net_Rating']:+.1f}
                </span>
            </div>
        </div>
        <div style="display:grid; grid-template-columns: repeat(auto-fit, minmax(130px, 1fr)); gap:10px; margin-top:14px; text-align:center;">
            <div style="background:rgba(255,255,255,0.03); padding:8px; border-radius:6px; border:1px solid rgba(148,163,184,0.15);">
                <span style="font-size:0.75rem; color:#94A3B8;">OFENSIVA</span>
                <div style="font-weight:700; font-size:1.05rem;">{team_stats_mc['Off_Rating']:.1f}</div>
                <span style="font-size:0.7rem; color:#64748B;">pts / 100 pos</span>
            </div>
            <div style="background:rgba(255,255,255,0.03); padding:8px; border-radius:6px; border:1px solid rgba(148,163,184,0.15);">
                <span style="font-size:0.75rem; color:#94A3B8;">DEFENSIVA</span>
                <div style="font-weight:700; font-size:1.05rem;">{team_stats_mc['Def_Rating']:.1f}</div>
                <span style="font-size:0.7rem; color:#64748B;">permitidos / 100</span>
            </div>
            <div style="background:rgba(255,255,255,0.03); padding:8px; border-radius:6px; border:1px solid rgba(148,163,184,0.15);">
                <span style="font-size:0.75rem; color:#94A3B8;">POS. PROYECTADA</span>
                <div style="font-weight:700; font-size:1.05rem; color:#60A5FA;">{team_mc_data['mean_pos']:.1f}ª</div>
                <span style="font-size:0.7rem; color:#64748B;">Monte Carlo (IC 90%)</span>
            </div>
            <div style="background:rgba(255,255,255,0.03); padding:8px; border-radius:6px; border:1px solid rgba(148,163,184,0.15);">
                <span style="font-size:0.75rem; color:#94A3B8;">OCHO GRANDES</span>
                <div style="font-weight:700; font-size:1.05rem; color:#4ADE80;">{team_mc_data['playoff_prob']}%</div>
                <span style="font-size:0.7rem; color:#64748B;">Puestos 1º al 8º</span>
            </div>
            <div style="background:rgba(255,255,255,0.03); padding:8px; border-radius:6px; border:1px solid rgba(148,163,184,0.15);">
                <span style="font-size:0.75rem; color:#94A3B8;">RIESGO DESCENSO</span>
                <div style="font-weight:700; font-size:1.05rem; color:{'#EF4444' if team_mc_data['relegation_prob'] > 25 else '#94A3B8'};">{team_mc_data['relegation_prob']}%</div>
                <span style="font-size:0.7rem; color:#64748B;">Últimos 2 puestos</span>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    m = predictor.metrics
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Exactitud Global (Accuracy)", f"{m.get('accuracy', 0)*100:.1f}%")
    c2.metric("Área Bajo Curva ROC (AUC)", f"{m.get('roc_auc', 0):.3f}")
    c3.metric("Brier Score", f"{m.get('brier_score', 0):.3f}")
    c4.metric("Partidos de Muestra", f"{m.get('n_samples', 0)}")
    st.markdown("---")
    
    # 1. Matplotlib: Coeficientes y Odds Ratios
    st.subheader("1. Coeficientes e Importancia de Variables (Matplotlib)")
    st.caption("Muestra el impacto relativo y la razón de momios (Odds Ratio e^β) de cada variable en la probabilidad de ganar.")
    fig_coef = plot_model_coefficients(predictor)
    st.pyplot(fig_coef)
    
    # Resumen IA de Coeficientes
    coef_summary_df = predictor.get_coefficients_summary()
    exp_coef = analyzer.explain_chart_coefficients(coef_summary_df)
    render_ai_chart_note(exp_coef, key_id="coef_note")
    
    with st.expander("Ver tabla completa de Odds Ratios y significancia"):
        st.dataframe(coef_summary_df, use_container_width=True)
        
    st.markdown("---")
    
    # 2. Matplotlib: Calibración y Curva ROC
    st.subheader("2. Curva de Calibración Probabilística y Curva ROC (Matplotlib)")
    st.caption("Verifica que las probabilidades predichas coincidan con la frecuencia empírica real (calibración sin sobreconfianza).")
    fig_calib = plot_model_calibration_and_roc(predictor)
    st.pyplot(fig_calib)
    
    # Resumen IA de Calibración y ROC
    exp_calib = analyzer.explain_chart_calibration_roc(predictor.metrics)
    render_ai_chart_note(exp_calib, key_id="calib_note")
    
    st.markdown("---")
    
    # 3. Matplotlib: Monte Carlo
    st.subheader(f"3. Simulación Estocástica Monte Carlo de Cierre de Temporada (Matplotlib)")
    st.caption(f"Distribución de probabilidad para la posición final de {team_model_select} tras N=400 simulaciones completas.")
    
    fig_mc = plot_monte_carlo_distribution(mc_positions, team_model_select, t_id_mc, p_color)
    st.pyplot(fig_mc)
    
    # Resumen IA de Monte Carlo
    exp_mc = analyzer.explain_chart_monte_carlo(team_model_select, team_mc_data)
    render_ai_chart_note(exp_mc, key_id="mc_note")
    
    p1, p2, p3 = st.columns(3)
    p1.markdown(f"""
    <div style="background:rgba(34,197,94,0.12); border:1px solid rgba(34,197,94,0.3); padding:12px; border-radius:8px; text-align:center;">
        <span style="color:#4ADE80; font-size:0.85em; font-weight:600;">CLASIFICACIÓN 'OCHO GRANDES'</span>
        <h2 style="color:#4ADE80; margin:4px 0;">{team_mc_data['playoff_prob']}%</h2>
        <span style="font-size:0.8em; color:#94A3B8;">Puestos 1º al 8º</span>
    </div>
    """, unsafe_allow_html=True)
    
    p2.markdown(f"""
    <div style="background:rgba(245,158,11,0.12); border:1px solid rgba(245,158,11,0.3); padding:12px; border-radius:8px; text-align:center;">
        <span style="color:#FBBF24; font-size:0.85em; font-weight:600;">PERMANENCIA DIVISIÓN I</span>
        <h2 style="color:#FBBF24; margin:4px 0;">{team_mc_data['safe_prob']}%</h2>
        <span style="font-size:0.8em; color:#94A3B8;">Puestos 9º al 17º</span>
    </div>
    """, unsafe_allow_html=True)
    
    p3.markdown(f"""
    <div style="background:rgba(239,68,68,0.12); border:1px solid rgba(239,68,68,0.3); padding:12px; border-radius:8px; text-align:center;">
        <span style="color:#F87171; font-size:0.85em; font-weight:600;">RIESGO DE DESCENSO A DIV. II</span>
        <h2 style="color:#F87171; margin:4px 0;">{team_mc_data['relegation_prob']}%</h2>
        <span style="font-size:0.8em; color:#94A3B8;">Últimos 2 puestos</span>
    </div>
    """, unsafe_allow_html=True)


# =============================================================
# PESTAÑA 3: TABLA GENERAL Y DIAGNÓSTICO
# =============================================================
with tab_tabla:
    st.markdown("### Tabla de Posiciones y Clasificación General")
    st.caption("Actualizada con partidos disputados y datos oficiales de la Liga ABE.")
    
    disp_df = standings_df[[
        "Pos", "team_name", "GP", "W", "L", "PCT", "DIFF", "PPG", "OPP_PPG",
        "Home", "Away", "L5", "Streak", "Off_Rating", "Def_Rating", "Net_Rating"
    ]].copy()
    disp_df.rename(columns={
        "team_name": "Equipo",
        "GP": "JJ", "W": "JG", "L": "JP", "DIFF": "Dif", "PPG": "PF/J", "OPP_PPG": "PC/J",
        "Home": "Local", "Away": "Visita", "Streak": "Racha",
        "Off_Rating": "Off Rtg", "Def_Rating": "Def Rtg", "Net_Rating": "Net Rtg"
    }, inplace=True)
    
    st.dataframe(disp_df, use_container_width=True, hide_index=True)
    st.markdown("---")
    
    st.subheader("Bloque de Diagnóstico Automático por Equipo")
    team_diag_name = st.selectbox("Seleccionar equipo para diagnóstico:", options=teams_df["name"].tolist())
    t_id_diag = dict(zip(teams_df["name"], teams_df["id"]))[team_diag_name]
    team_diag = analyzer.generate_team_diagnosis(t_id_diag, mc_summary)
    
    st.markdown(f"""
    <div class="ai-box">
        <h4 style="margin-top:0;">Diagnóstico Integral: {team_diag_name}</h4>
        <p style="font-size:1.02rem; line-height:1.6;">{team_diag['summary_text']}</p>
    </div>
    """, unsafe_allow_html=True)
    
    col_s, col_w = st.columns(2)
    with col_s:
        st.markdown("##### Fortalezas Cuantitativas:")
        for s in team_diag["strengths"]:
            st.markdown(f"- {s}")
    with col_w:
        st.markdown("##### Áreas Vulnerables / Debilidades:")
        for w in team_diag["weaknesses"]:
            st.markdown(f"- {w}")


# =============================================================
# PESTAÑA 4: VISORÍA DE JUGADORES (SCOUTING) Y COMPARATIVA FRENTE A FRENTE
# =============================================================
with tab_visorias:
    st.markdown("### Módulo de Visoría de Jugadores y Plantillas Oficiales")
    st.caption("Base de datos de 313 estudiantes-atletas verificados de la División I Varonil (Genius Sports y portal ABE).")
    
    # Filtros interactivos
    st.markdown('<div class="filter-card">', unsafe_allow_html=True)
    col_scout_t, col_scout_p, col_scout_s = st.columns([5, 4, 3])
    
    with col_scout_t:
        team_scout_name = st.selectbox("Universidad / Equipo:", options=teams_df["name"].tolist(), index=0)
    with col_scout_p:
        pos_filter = st.multiselect(
            "Filtrar por Posición:",
            options=["Base", "Escolta", "Alero", "Ala-Pívot", "Pívot"],
            default=[]
        )
    with col_scout_s:
        name_search = st.text_input("Buscar jugador por nombre:", placeholder="Ej. Montiel, Palafox...")
    st.markdown('</div>', unsafe_allow_html=True)
    
    t_id_scout = dict(zip(teams_df["name"], teams_df["id"]))[team_scout_name]
    team_obj_scout = loader.get_team_by_id(t_id_scout)
    full_roster = loader.get_team_players(t_id_scout)
    
    # Filtrado dinámico
    roster = full_roster.copy()
    if pos_filter:
        roster = roster[roster["position"].isin(pos_filter)]
    if name_search.strip():
        roster = roster[roster["name"].str.contains(name_search.strip(), case=False, na=False)]
        
    if not roster.empty:
        # Métricas clave de la plantilla
        top_scorer = roster.sort_values("ppg", ascending=False).iloc[0]
        top_reb = roster.sort_values("rpg", ascending=False).iloc[0]
        top_ast = roster.sort_values("apg", ascending=False).iloc[0]
        
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Plantilla Oficial", f"{len(full_roster)} Atletas", f"{len(roster)} Filtrados")
        
        d_top = f"#{int(float(top_scorer['jersey']))}" if pd.notna(top_scorer['jersey']) and str(top_scorer['jersey']).lower() != 'nan' else "S/N"
        m2.metric("Líder Anotador", f"{top_scorer['name']}", f"{top_scorer['ppg']:.1f} PPG ({d_top})")
        
        d_reb = f"#{int(float(top_reb['jersey']))}" if pd.notna(top_reb['jersey']) and str(top_reb['jersey']).lower() != 'nan' else "S/N"
        m3.metric("Líder en Rebotes", f"{top_reb['name']}", f"{top_reb['rpg']:.1f} RPG ({d_reb})")
        
        d_ast = f"#{int(float(top_ast['jersey']))}" if pd.notna(top_ast['jersey']) and str(top_ast['jersey']).lower() != 'nan' else "S/N"
        m4.metric("Líder en Asistencias", f"{top_ast['name']}", f"{top_ast['apg']:.1f} APG ({d_ast})")
        
        avg_h = full_roster["height_m"].mean()
        avg_w = full_roster["weight_kg"].mean()
        m5.metric("Estatura / Peso Prom.", f"{avg_h:.2f} m", f"{avg_w:.0f} kg")
        
        st.markdown("---")
        
        # 1. Gráficos Plotly para Visoría
        st.subheader(f"Análisis Gráfico de la Plantilla: {team_scout_name} (Plotly)")
        col_scatter, col_bar = st.columns([6, 6])
        with col_scatter:
            scatter_fig = create_player_scouting_scatter(
                roster,
                team_obj_scout["short_name"],
                team_obj_scout["primary_color"]
            )
            st.plotly_chart(scatter_fig, use_container_width=True)
            exp_scat = analyzer.explain_chart_scouting_scatter(team_obj_scout["short_name"], roster)
            render_ai_chart_note(exp_scat, key_id="scat_note")
            
        with col_bar:
            bar_fig = create_top_scorers_bar(
                roster,
                team_obj_scout["short_name"],
                team_obj_scout["primary_color"]
            )
            st.plotly_chart(bar_fig, use_container_width=True)
            exp_top = f"Ranking de máximos referentes de {team_obj_scout['short_name']} en puntos por juego (PPG). Los dos máximos anotadores asumen el mayor volumen de posesiones finales del esquema ofensivo."
            render_ai_chart_note(exp_top, key_id="top_note")
            
        st.markdown("---")
        
        # 2. Tabla oficial de jugadores
        st.subheader("Plantilla Oficial Registrada (Roster Completo)")
        
        roster_disp = roster[[
            "jersey", "name", "position", "height_m", "weight_kg",
            "nationality", "ppg", "rpg", "apg", "mpg", "usage_pct", "is_starter"
        ]].copy()
        
        def format_dorsal_table(val):
            if pd.isna(val) or val == "" or str(val).lower() == "nan":
                return "S/N"
            try:
                return f"#{int(float(val))}"
            except Exception:
                return f"#{val}"
                
        roster_disp["jersey"] = roster_disp["jersey"].apply(format_dorsal_table)
        roster_disp["height_m"] = roster_disp["height_m"].apply(lambda h: f"{h:.2f} m" if pd.notna(h) else "-")
        roster_disp["weight_kg"] = roster_disp["weight_kg"].apply(lambda w: f"{int(w)} kg" if pd.notna(w) else "-")
        roster_disp["is_starter"] = roster_disp["is_starter"].apply(lambda s: "Titular" if s else "Rotación")
        roster_disp["usage_pct"] = roster_disp["usage_pct"].apply(lambda u: f"{u:.1f}%")
        
        roster_disp.rename(columns={
            "jersey": "Dorsal",
            "name": "Jugador Oficial",
            "position": "Posición",
            "height_m": "Estatura",
            "weight_kg": "Peso",
            "nationality": "Nacionalidad",
            "ppg": "PPG (Pts)",
            "rpg": "RPG (Reb)",
            "apg": "APG (Asist)",
            "mpg": "MPG (Min)",
            "usage_pct": "% Uso",
            "is_starter": "Rol"
        }, inplace=True)
        
        st.dataframe(roster_disp, use_container_width=True, hide_index=True)
        st.markdown("---")
        
        # 3. Ficha individual de visoría (Scouting Individual con Radar)
        st.subheader("Ficha Individual de Visoría y Perfil de Rendimiento")
        
        player_choices = full_roster["name"].tolist()
        default_idx = 0
        if not roster.empty:
            sel_first = roster.iloc[0]["name"]
            if sel_first in player_choices:
                default_idx = player_choices.index(sel_first)
                
        selected_player_name = st.selectbox(
            "Seleccionar jugador para reporte detallado:",
            options=player_choices,
            index=default_idx
        )
        
        player_data = full_roster[full_roster["name"] == selected_player_name].iloc[0]
        
        c_radar, c_card = st.columns([6, 6])
        with c_radar:
            radar_fig = create_player_radar_chart(
                player_data,
                full_roster,
                team_obj_scout["primary_color"]
            )
            st.plotly_chart(radar_fig, use_container_width=True)
            exp_p_radar = f"Perfil polar del atleta {player_data['name']} comparado con la media de su equipo. Evalúa la distribución de minutos, capacidad resolutiva de tiro y presencia en tablero."
            render_ai_chart_note(exp_p_radar, key_id="p_radar_note")
            
        with c_card:
            p_dorsal = format_dorsal_table(player_data.get("jersey"))
            team_ppg_val = standings_df[standings_df["team_id"] == t_id_scout]["PPG"].iloc[0]
            share_pct = round((player_data["ppg"] / team_ppg_val * 100), 1) if team_ppg_val > 0 else 0
            
            # Evaluación táctica automática
            eval_points = []
            if player_data["is_starter"]:
                eval_points.append("Pieza angular del quinteto inicial en el esquema táctico.")
            else:
                eval_points.append("Hombre de rotación y refresco para mantener la intensidad sobre la duela.")
                
            if player_data["ppg"] >= 15.0:
                eval_points.append(f"Anotador de volumen primario con una contribución directa del {share_pct}% de la ofensiva universitaria.")
            elif player_data["ppg"] >= 10.0:
                eval_points.append(f"Segunda o tercera vía anotadora eficiente ({share_pct}% de los puntos del equipo).")
                
            if player_data["rpg"] >= 6.0:
                eval_points.append(f"Reboteador dominante ({player_data['rpg']} RPG) con presencia en control de segundas oportunidades.")
                
            if player_data["apg"] >= 3.0:
                eval_points.append(f"Facilitador perimetral con alta capacidad de distribución ({player_data['apg']} APG).")
                
            if player_data["usage_pct"] >= 25.0:
                eval_points.append(f"Alto protagonismo ofensivo ({player_data['usage_pct']}% de uso de posesiones).")
                
            st.markdown(f"""
            <div style="background:rgba(255,255,255,0.04); border:1px solid rgba(148,163,184,0.25); border-radius:10px; padding:20px;">
                <h3 style="margin-top:0; color:{team_obj_scout['primary_color'] if team_obj_scout['primary_color'] != '#000000' else '#38BDF8'};">{player_data['name']}</h3>
                <div style="display:flex; gap:10px; margin-bottom:12px;">
                    <span style="background:rgba(148,163,184,0.2); padding:3px 10px; border-radius:15px; font-weight:700; font-size:0.85em;">{p_dorsal}</span>
                    <span style="background:rgba(59,130,246,0.2); color:#60A5FA; padding:3px 10px; border-radius:15px; font-weight:600; font-size:0.85em;">{player_data['position']}</span>
                    <span style="background:rgba(34,197,94,0.2); color:#4ADE80; padding:3px 10px; border-radius:15px; font-weight:600; font-size:0.85em;">{'Titular' if player_data['is_starter'] else 'Rotación'}</span>
                </div>
                <div style="font-size:0.92em; color:#94A3B8; line-height:1.6; margin-bottom:15px;">
                    <b>Estatura:</b> {player_data['height_m']:.2f} m &nbsp;|&nbsp; 
                    <b>Peso:</b> {int(player_data['weight_kg'])} kg &nbsp;|&nbsp; 
                    <b>Nacionalidad:</b> {player_data['nationality']}<br>
                    <b>Fecha de Nacimiento:</b> {player_data['birth_date'] if pd.notna(player_data['birth_date']) else 'No registrada'}
                </div>
                <div style="border-top:1px solid rgba(148,163,184,0.2); padding-top:12px;">
                    <b style="color:var(--text-color, #F8FAFC); font-size:0.95em;">Evaluación Táctica de la IA:</b>
                    <ul style="margin-top:6px; padding-left:20px; font-size:0.9em; color:#CBD5E1;">
                        {''.join(f'<li>{pt}</li>' for pt in eval_points)}
                    </ul>
                </div>
            </div>
            """, unsafe_allow_html=True)
            
        st.markdown("---")
        
        # -----------------------------------------------------
        # 4. COMPARATIVA FRENTE A FRENTE ENTRE JUGADORES RIVALES (MISMA POSICIÓN)
        # -----------------------------------------------------
        st.subheader("Duelo Frente a Frente: Comparativa de Jugadores de Misma Posición")
        st.caption("Contrasta directamente a dos atletas que comparten posición táctica entre equipos rivales.")
        
        col_c_t1, col_c_t2, col_c_pos = st.columns([4, 4, 4])
        with col_c_t1:
            team_cmp_1_name = st.selectbox("Equipo A:", options=teams_df["name"].tolist(), index=0, key="cmp_team_1")
        with col_c_t2:
            rival_default_idx = 1 if len(teams_df) > 1 else 0
            team_cmp_2_name = st.selectbox("Equipo B (Rival):", options=teams_df["name"].tolist(), index=rival_default_idx, key="cmp_team_2")
        with col_c_pos:
            cmp_position = st.selectbox("Posición Táctica a Comparar:", options=["Base", "Escolta", "Alero", "Ala-Pívot", "Pívot"], index=0)
            
        id_cmp_1 = dict(zip(teams_df["name"], teams_df["id"]))[team_cmp_1_name]
        id_cmp_2 = dict(zip(teams_df["name"], teams_df["id"]))[team_cmp_2_name]
        
        team_cmp_1_obj = loader.get_team_by_id(id_cmp_1)
        team_cmp_2_obj = loader.get_team_by_id(id_cmp_2)
        
        r1 = loader.get_team_players(id_cmp_1)
        r2 = loader.get_team_players(id_cmp_2)
        
        r1_pos = r1[r1["position"] == cmp_position]
        r2_pos = r2[r2["position"] == cmp_position]
        
        if not r1_pos.empty and not r2_pos.empty:
            col_p1_sel, col_p2_sel = st.columns(2)
            with col_p1_sel:
                p1_name = st.selectbox(f"Jugador de {team_cmp_1_obj['short_name']}:", options=r1_pos["name"].tolist(), index=0, key="p1_sel")
                p1_data = r1_pos[r1_pos["name"] == p1_name].iloc[0]
            with col_p2_sel:
                p2_name = st.selectbox(f"Jugador de {team_cmp_2_obj['short_name']}:", options=r2_pos["name"].tolist(), index=0, key="p2_sel")
                p2_data = r2_pos[r2_pos["name"] == p2_name].iloc[0]
                
            col_cmp_rad, col_cmp_data = st.columns([6, 6])
            
            with col_cmp_rad:
                c1_color = team_cmp_1_obj.get("primary_color", "#3B82F6")
                c2_color = team_cmp_2_obj.get("primary_color", "#EF4444")
                if c1_color == "#000000":
                    c1_color = "#38BDF8"
                if c2_color == "#000000":
                    c2_color = "#F43F5E"
                    
                cmp_radar_fig = create_player_comparison_radar(
                    p1_data, p2_data,
                    team_cmp_1_obj["short_name"],
                    team_cmp_2_obj["short_name"],
                    c1_color, c2_color
                )
                st.plotly_chart(cmp_radar_fig, use_container_width=True)
                
            with col_cmp_data:
                # Tabla comparativa métrica a métrica
                cmp_df = pd.DataFrame({
                    "Métrica": ["Dorsal", "Rol", "Estatura", "Peso", "Puntos (PPG)", "Rebotes (RPG)", "Asistencias (APG)", "Minutos (MPG)", "% Uso (USG)", "Rating Ofensivo"],
                    f"{p1_data['name']} ({team_cmp_1_obj['short_name']})": [
                        format_dorsal_table(p1_data.get('jersey')),
                        "Titular" if p1_data['is_starter'] else "Rotación",
                        f"{p1_data['height_m']:.2f} m",
                        f"{int(p1_data['weight_kg'])} kg",
                        f"{p1_data['ppg']:.1f}",
                        f"{p1_data['rpg']:.1f}",
                        f"{p1_data['apg']:.1f}",
                        f"{p1_data['mpg']:.1f}",
                        f"{p1_data['usage_pct']:.1f}%",
                        f"{p1_data.get('off_rating', 100):.1f}"
                    ],
                    f"{p2_data['name']} ({team_cmp_2_obj['short_name']})": [
                        format_dorsal_table(p2_data.get('jersey')),
                        "Titular" if p2_data['is_starter'] else "Rotación",
                        f"{p2_data['height_m']:.2f} m",
                        f"{int(p2_data['weight_kg'])} kg",
                        f"{p2_data['ppg']:.1f}",
                        f"{p2_data['rpg']:.1f}",
                        f"{p2_data['apg']:.1f}",
                        f"{p2_data['mpg']:.1f}",
                        f"{p2_data['usage_pct']:.1f}%",
                        f"{p2_data.get('off_rating', 100):.1f}"
                    ]
                })
                st.dataframe(cmp_df, use_container_width=True, hide_index=True)
                
            # Diagnóstico comparativo de la IA
            exp_cmp = analyzer.explain_player_comparison(p1_data, p2_data, team_cmp_1_obj["short_name"], team_cmp_2_obj["short_name"])
            render_ai_chart_note(exp_cmp, key_id="cmp_ai_note")
        else:
            st.info(f"Uno de los equipos seleccionados no tiene atletas registrados en la posición de {cmp_position}.")
            
    else:
        st.info("No se encontraron jugadores que coincidan con los filtros seleccionados.")
