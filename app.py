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
    get_contrast_team_color,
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

# Estilos CSS optimizados para un MODO NOCTURNO profesional, oscuro y altamente legible
st.markdown("""
<style>
    /* 1. Fondo de la aplicación y tipografía global */
    .stApp {
        background-color: #0B0F19 !important;
        color: #F8FAFC !important;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif !important;
    }
    
    .main, [data-testid="stAppViewContainer"] {
        background-color: #0B0F19 !important;
    }

    /* 2. Textos base legibles y de alto contraste */
    p, span, label, li {
        color: #F1F5F9 !important;
    }
    h1, h2, h3, h4, h5, h6 {
        color: #FFFFFF !important;
        letter-spacing: -0.3px;
    }
    .stCaption, small {
        color: #94A3B8 !important;
    }

    /* 3. Encabezado superior */
    .header-container {
        padding: 10px 0 18px 0;
        border-bottom: 1px solid #1E293B;
        margin-bottom: 22px;
    }
    .header-title {
        font-size: 2.2rem;
        font-weight: 800;
        color: #FFFFFF !important;
        letter-spacing: -0.5px;
        margin: 0;
    }
    .header-subtitle {
        font-size: 0.95rem;
        color: #94A3B8 !important;
        margin-top: 5px;
    }

    /* 4. Tarjetas y contenedores oscuros sólidos */
    .filter-card {
        background-color: #131C2E !important;
        border: 1px solid #1E293B !important;
        border-radius: 12px;
        padding: 18px 22px;
        margin-bottom: 22px;
        box-shadow: 0 4px 18px rgba(0, 0, 0, 0.35);
    }
    
    .match-scoreboard-card {
        background: linear-gradient(145deg, #131C2E, #0E1626) !important;
        border: 1px solid #243447 !important;
        border-radius: 14px;
        padding: 24px;
        margin-bottom: 22px;
        box-shadow: 0 6px 22px rgba(0, 0, 0, 0.45);
        color: #F8FAFC !important;
    }
    
    .team-profile-banner {
        background: linear-gradient(135deg, #131C2E, #0E1626) !important;
        border: 1px solid #243447 !important;
        border-radius: 12px;
        padding: 24px;
        margin-bottom: 25px;
        box-shadow: 0 4px 18px rgba(0, 0, 0, 0.4);
        color: #F8FAFC !important;
    }
    
    .player-detail-card {
        background: #131C2E !important;
        border: 1px solid #243447 !important;
        border-radius: 12px;
        padding: 22px;
        box-shadow: 0 4px 16px rgba(0, 0, 0, 0.35);
        color: #F8FAFC !important;
    }
    
    .stat-mini-box {
        background: #0B0F19 !important;
        border: 1px solid #1E293B !important;
        border-radius: 8px;
        padding: 10px;
        color: #F8FAFC !important;
    }
    
    .score-text {
        color: #FFFFFF !important;
        font-weight: 900;
        letter-spacing: 1px;
    }

    /* 5. Insignias de estado (Finalizado / Programado) */
    .score-badge-finished {
        background-color: rgba(34, 197, 94, 0.22) !important;
        color: #4ADE80 !important;
        border: 1px solid rgba(34, 197, 94, 0.5) !important;
        font-weight: 700;
        padding: 5px 14px;
        border-radius: 20px;
        font-size: 0.82rem;
        display: inline-block;
        letter-spacing: 0.5px;
    }
    
    .score-badge-scheduled {
        background-color: rgba(59, 130, 246, 0.22) !important;
        color: #60A5FA !important;
        border: 1px solid rgba(59, 130, 246, 0.5) !important;
        font-weight: 700;
        padding: 5px 14px;
        border-radius: 20px;
        font-size: 0.82rem;
        display: inline-block;
        letter-spacing: 0.5px;
    }

    /* 6. Cajas y notas de la IA */
    .ai-box {
        background: linear-gradient(135deg, #0E243A, #0B192C) !important;
        border: 1px solid #1D4ED8 !important;
        border-left: 5px solid #38BDF8 !important;
        border-radius: 10px;
        padding: 18px 22px;
        color: #F8FAFC !important;
        box-shadow: 0 4px 18px rgba(14, 165, 233, 0.18) !important;
        margin-top: 14px;
    }
    
    .ai-chart-note {
        background: #0E243A !important;
        border: 1px solid #1E3A8A !important;
        border-left: 4px solid #38BDF8 !important;
        border-radius: 8px;
        padding: 14px 18px;
        margin-top: 12px;
        margin-bottom: 22px;
        color: #F1F5F9 !important;
        box-shadow: 0 4px 14px rgba(14, 165, 233, 0.12) !important;
    }
    
    .ai-tag {
        display: inline-block;
        font-size: 0.8rem;
        font-weight: 700;
        letter-spacing: 0.5px;
        text-transform: uppercase;
        color: #38BDF8 !important;
        margin-bottom: 6px;
    }

    /* 7. Navegación por pestañas */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: #0B0F19 !important;
        border-bottom: 1px solid #1E293B !important;
        padding-bottom: 4px;
    }
    .stTabs [data-baseweb="tab"] {
        padding: 10px 20px;
        font-weight: 600;
        font-size: 0.95rem;
        border-radius: 8px 8px 0 0;
        color: #94A3B8 !important;
        background-color: transparent !important;
        border: none !important;
    }
    .stTabs [data-baseweb="tab"]:hover {
        color: #F8FAFC !important;
        background-color: rgba(30, 41, 59, 0.5) !important;
    }
    .stTabs [data-baseweb="tab"][aria-selected="true"] {
        color: #38BDF8 !important;
        background-color: #131C2E !important;
        border-bottom: 3px solid #38BDF8 !important;
    }

    /* 8. Selectores, inputs y dropdowns */
    div[data-baseweb="select"] > div {
        background-color: #131C2E !important;
        border: 1px solid #334155 !important;
        color: #F8FAFC !important;
        border-radius: 8px !important;
    }
    div[data-baseweb="select"] span {
        color: #F8FAFC !important;
    }
    div[data-baseweb="popover"], ul[role="listbox"] {
        background-color: #131C2E !important;
        border: 1px solid #334155 !important;
    }
    li[role="option"] {
        background-color: #131C2E !important;
        color: #F8FAFC !important;
    }
    li[role="option"]:hover, li[aria-selected="true"] {
        background-color: #1E293B !important;
        color: #38BDF8 !important;
    }
    input[type="text"] {
        background-color: #131C2E !important;
        color: #F8FAFC !important;
        border: 1px solid #334155 !important;
        border-radius: 8px !important;
    }

    /* 9. Botones interactivos */
    div.stButton > button {
        border-radius: 8px !important;
        font-weight: 600 !important;
        transition: all 0.2s ease !important;
    }
    div.stButton > button[kind="secondary"] {
        background-color: #1E293B !important;
        color: #F8FAFC !important;
        border: 1px solid #334155 !important;
    }
    div.stButton > button[kind="secondary"]:hover {
        background-color: #2563EB !important;
        color: #FFFFFF !important;
        border-color: #38BDF8 !important;
        box-shadow: 0 4px 12px rgba(37, 99, 235, 0.35) !important;
    }
    div.stButton > button[kind="primary"] {
        background-color: #2563EB !important;
        color: #FFFFFF !important;
        border: 1px solid #3B82F6 !important;
    }
    div.stButton > button[kind="primary"]:hover {
        background-color: #1D4ED8 !important;
        border-color: #60A5FA !important;
        box-shadow: 0 4px 14px rgba(37, 99, 235, 0.45) !important;
    }

    /* 10. Métricas */
    div[data-testid="stMetricValue"] {
        color: #F8FAFC !important;
        font-weight: 800 !important;
    }
    div[data-testid="stMetricLabel"] {
        color: #94A3B8 !important;
        font-weight: 600 !important;
    }

    /* 11. Expanders */
    div[data-testid="stExpander"] {
        background-color: #131C2E !important;
        border: 1px solid #1E293B !important;
        border-radius: 10px !important;
    }
    div[data-testid="stExpander"] details summary {
        color: #F8FAFC !important;
        font-weight: 600 !important;
    }
    
    /* 12. Tablas y Dataframes */
    [data-testid="stDataFrame"] {
        border-radius: 8px;
        overflow: hidden;
    }
</style>
""", unsafe_allow_html=True)


def render_ai_interactive_button(button_label, explanation_text, key_id, button_type="secondary"):
    """
    Renderiza un botón oprimible para que el usuario decida si ver o no el resumen de la IA.
    Al presionarlo, se activa y muestra el contenido con la animación de streaming.
    """
    state_key = f"state_ai_btn_{key_id}"
    
    col_btn, col_space = st.columns([4, 6])
    with col_btn:
        if st.button(button_label, key=key_id, type=button_type, use_container_width=True):
            st.session_state[state_key] = True
            
    if st.session_state.get(state_key, False):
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

    # TARJETA PRINCIPAL DEL PARTIDO (ADAPTADA A MODO CLARO Y OSCURO)
    st.markdown(f"""
    <div class="match-scoreboard-card">
        <div style="text-align: center; margin-bottom: 12px;">
            <span style="font-size: 0.88rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.5px; opacity: 0.8;">FECHA DEL ENCUENTRO: {selected_date_display}</span><br>
            {"<span class='score-badge-finished'>PARTIDO FINALIZADO</span>" if match_status == 'FINISHED' else "<span class='score-badge-scheduled'>PARTIDO PROGRAMADO</span>"}
        </div>
        <div style="display: flex; justify-content: space-around; align-items: center; flex-wrap: wrap;">
            <div style="text-align: center; flex: 1; min-width: 200px;">
                <h2 style="color: {get_contrast_team_color(home_team['primary_color'], '#38BDF8')}; margin: 0; font-size: 1.7rem;">{home_team['name']}</h2>
                <span style="font-size: 0.88rem; opacity: 0.85; color: #CBD5E1;">Local · Posición {home_stats['Pos']}º ({home_stats['W']}-{home_stats['L']})</span>
            </div>
            <div style="text-align: center; padding: 0 25px;">
                {f"<div class='score-text' style='font-size: 2.8rem; font-weight: 900;'>{int(current_match['home_score'])} - {int(current_match['away_score'])}</div><span style='font-size: 0.85rem; color: #94A3B8;'>Marcador Final</span>" if match_status == 'FINISHED' else "<div style='font-size: 2.2rem; font-weight: 800; color: #94A3B8;'>VS</div><span style='font-size: 0.85rem; color: #94A3B8;'>Por Disputarse</span>"}
            </div>
            <div style="text-align: center; flex: 1; min-width: 200px;">
                <h2 style="color: {get_contrast_team_color(away_team['primary_color'], '#F87171')}; margin: 0; font-size: 1.7rem;">{away_team['name']}</h2>
                <span style="font-size: 0.88rem; opacity: 0.85; color: #CBD5E1;">Visitante · Posición {away_stats['Pos']}º ({away_stats['W']}-{away_stats['L']})</span>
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
            st.markdown(f"**Vencedor:** <b>{diag['winner_name']}</b> por diferencia de {diag['margin']} puntos.", unsafe_allow_html=True)
            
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
    # SECCIÓN DE VISUALIZACIONES INTERACTIVAS (PLOTLY) CON BOTÓN IA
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
            st.plotly_chart(box_fig, use_container_width=True, theme="streamlit")
            exp_box = f"En este enfrentamiento oficial, {current_match['home_name']} ({current_match['home_score']} pts) y {current_match['away_name']} ({current_match['away_score']} pts) definieron el choque mediante la eficacia en tiro y el control de rebotes en segundas oportunidades."
            render_ai_interactive_button("💡 Ver Análisis IA del Partido", exp_box, key_id="btn_ai_box")
            
        with col_radar:
            radar_fig = create_radar_comparison(
                home_stats,
                away_stats,
                home_team["short_name"],
                away_team["short_name"],
                home_team["primary_color"],
                away_team["primary_color"]
            )
            st.plotly_chart(radar_fig, use_container_width=True, theme="streamlit")
            exp_radar = analyzer.explain_chart_radar(home_team["short_name"], away_team["short_name"], home_stats, away_stats)
            render_ai_interactive_button("💡 Ver Análisis IA del Radar Táctico", exp_radar, key_id="btn_ai_radar_fin")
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
            st.plotly_chart(gauge_fig, use_container_width=True, theme="streamlit")
            ci = pred["ci_90"]
            st.info(f"**Intervalo de confianza 90%:** [{ci[0]}% - {ci[1]}%] para victoria local | **Spread proyectado:** {pred['expected_point_margin']:+.1f} pts")
            exp_gauge = f"El modelo de Regresión Logística proyecta una probabilidad de victoria del {pred['home_prob_pct']}% para {home_team['short_name']} (con margen estimado de {abs(pred['expected_point_margin']):.1f} puntos). El factor localía compensa el diferencial de posesiones."
            render_ai_interactive_button("💡 Ver Análisis IA del Pronóstico", exp_gauge, key_id="btn_ai_gauge")
            
        with col_radar:
            radar_fig = create_radar_comparison(
                home_stats,
                away_stats,
                home_team["short_name"],
                away_team["short_name"],
                home_team["primary_color"],
                away_team["primary_color"]
            )
            st.plotly_chart(radar_fig, use_container_width=True, theme="streamlit")
            exp_radar = analyzer.explain_chart_radar(home_team["short_name"], away_team["short_name"], home_stats, away_stats)
            render_ai_interactive_button("💡 Ver Análisis IA del Radar Táctico", exp_radar, key_id="btn_ai_radar_sched")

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
        st.plotly_chart(roll_fig, use_container_width=True, theme="streamlit")
        exp_roll = analyzer.explain_chart_rolling(home_team["short_name"], away_team["short_name"], history_h, history_a)
        render_ai_interactive_button("💡 Ver Análisis IA de Inercia Reciente", exp_roll, key_id="btn_ai_roll")
        
    with col_quad:
        st.subheader("Cuadrante de Eficiencia en la Liga (Plotly)")
        quad_fig = create_league_efficiency_quadrant(standings_df, home_id, away_id)
        st.plotly_chart(quad_fig, use_container_width=True, theme="streamlit")
        exp_quad = analyzer.explain_chart_quadrant(home_team["short_name"], away_team["short_name"], standings_df, home_id, away_id)
        render_ai_interactive_button("💡 Ver Análisis IA del Cuadrante", exp_quad, key_id="btn_ai_quad")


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
    p_color = get_contrast_team_color(team_obj_mc.get("primary_color", "#38BDF8"), fallback="#38BDF8")
        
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
                <span style="background:rgba(59,130,246,0.22); color:#60A5FA; padding:6px 14px; border-radius:20px; font-weight:700; font-size:0.85rem; border:1px solid rgba(59,130,246,0.4);">
                    Net Rating: {team_stats_mc['Net_Rating']:+.1f}
                </span>
            </div>
        </div>
        <div style="display:grid; grid-template-columns: repeat(auto-fit, minmax(130px, 1fr)); gap:10px; margin-top:14px; text-align:center;">
            <div class="stat-mini-box">
                <span style="font-size:0.75rem; color:#94A3B8;">OFENSIVA</span>
                <div style="font-weight:700; font-size:1.1rem; color:#F8FAFC;">{team_stats_mc['Off_Rating']:.1f}</div>
                <span style="font-size:0.7rem; color:#94A3B8;">pts / 100 pos</span>
            </div>
            <div class="stat-mini-box">
                <span style="font-size:0.75rem; color:#94A3B8;">DEFENSIVA</span>
                <div style="font-weight:700; font-size:1.1rem; color:#F8FAFC;">{team_stats_mc['Def_Rating']:.1f}</div>
                <span style="font-size:0.7rem; color:#94A3B8;">permitidos / 100</span>
            </div>
            <div class="stat-mini-box">
                <span style="font-size:0.75rem; color:#94A3B8;">POS. PROYECTADA</span>
                <div style="font-weight:700; font-size:1.1rem; color:#38BDF8;">{team_mc_data['mean_pos']:.1f}ª</div>
                <span style="font-size:0.7rem; color:#94A3B8;">Monte Carlo (IC 90%)</span>
            </div>
            <div class="stat-mini-box">
                <span style="font-size:0.75rem; color:#94A3B8;">OCHO GRANDES</span>
                <div style="font-weight:700; font-size:1.1rem; color:#4ADE80;">{team_mc_data['playoff_prob']}%</div>
                <span style="font-size:0.7rem; color:#94A3B8;">Puestos 1º al 8º</span>
            </div>
            <div class="stat-mini-box">
                <span style="font-size:0.75rem; color:#94A3B8;">RIESGO DESCENSO</span>
                <div style="font-weight:700; font-size:1.1rem; color:{'#F87171' if team_mc_data['relegation_prob'] > 25 else '#CBD5E1'};">{team_mc_data['relegation_prob']}%</div>
                <span style="font-size:0.7rem; color:#94A3B8;">Últimos 2 puestos</span>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    # Botón IA para la proyección del equipo seleccionado
    exp_team_profile = analyzer.explain_chart_monte_carlo(team_model_select, team_mc_data)
    render_ai_interactive_button(f"🤖 Ver Diagnóstico IA de Proyección para {team_obj_mc['short_name']}", exp_team_profile, key_id="btn_ai_profile_proj", button_type="primary")
    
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
    
    # Botón interactivo IA para Coeficientes
    coef_summary_df = predictor.get_coefficients_summary()
    exp_coef = analyzer.explain_chart_coefficients(coef_summary_df)
    render_ai_interactive_button("💡 Ver Explicación IA de Coeficientes", exp_coef, key_id="btn_ai_coef")
    
    with st.expander("Ver tabla completa de Odds Ratios y significancia"):
        st.dataframe(coef_summary_df, use_container_width=True)
        
    st.markdown("---")
    
    # 2. Matplotlib: Calibración y Curva ROC
    st.subheader("2. Curva de Calibración Probabilística y Curva ROC (Matplotlib)")
    st.caption("Verifica que las probabilidades predichas coincidan con la frecuencia empírica real (calibración sin sobreconfianza).")
    fig_calib = plot_model_calibration_and_roc(predictor)
    st.pyplot(fig_calib)
    
    # Botón interactivo IA para Calibración y ROC
    exp_calib = analyzer.explain_chart_calibration_roc(predictor.metrics)
    render_ai_interactive_button("💡 Ver Explicación IA de Calibración y ROC", exp_calib, key_id="btn_ai_calib")
    
    st.markdown("---")
    
    # 3. Matplotlib: Monte Carlo
    st.subheader(f"3. Simulación Estocástica Monte Carlo de Cierre de Temporada (Matplotlib)")
    st.caption(f"Distribución de probabilidad para la posición final de {team_model_select} tras N=400 simulaciones completas.")
    
    fig_mc = plot_monte_carlo_distribution(mc_positions, team_model_select, t_id_mc, p_color)
    st.pyplot(fig_mc)
    
    # Botón interactivo IA para Monte Carlo
    exp_mc = analyzer.explain_chart_monte_carlo(team_model_select, team_mc_data)
    render_ai_interactive_button(f"💡 Ver Explicación IA de Simulación Monte Carlo", exp_mc, key_id="btn_ai_mc")
    
    p1, p2, p3 = st.columns(3)
    p1.markdown(f"""
    <div style="background:rgba(34,197,94,0.18); border:1px solid rgba(34,197,94,0.45); padding:14px; border-radius:10px; text-align:center;">
        <span style="color:#4ADE80; font-size:0.85em; font-weight:700; letter-spacing:0.5px;">CLASIFICACIÓN 'OCHO GRANDES'</span>
        <h2 style="color:#4ADE80; margin:4px 0; font-weight:800;">{team_mc_data['playoff_prob']}%</h2>
        <span style="font-size:0.8em; color:#CBD5E1;">Puestos 1º al 8º</span>
    </div>
    """, unsafe_allow_html=True)
    
    p2.markdown(f"""
    <div style="background:rgba(245,158,11,0.18); border:1px solid rgba(245,158,11,0.45); padding:14px; border-radius:10px; text-align:center;">
        <span style="color:#FBBF24; font-size:0.85em; font-weight:700; letter-spacing:0.5px;">PERMANENCIA DIVISIÓN I</span>
        <h2 style="color:#FBBF24; margin:4px 0; font-weight:800;">{team_mc_data['safe_prob']}%</h2>
        <span style="font-size:0.8em; color:#CBD5E1;">Puestos 9º al 17º</span>
    </div>
    """, unsafe_allow_html=True)
    
    p3.markdown(f"""
    <div style="background:rgba(239,68,68,0.18); border:1px solid rgba(239,68,68,0.45); padding:14px; border-radius:10px; text-align:center;">
        <span style="color:#F87171; font-size:0.85em; font-weight:700; letter-spacing:0.5px;">RIESGO DE DESCENSO A DIV. II</span>
        <h2 style="color:#F87171; margin:4px 0; font-weight:800;">{team_mc_data['relegation_prob']}%</h2>
        <span style="font-size:0.8em; color:#CBD5E1;">Últimos 2 puestos</span>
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
    
    # Botón interactivo para ver la opinión de la IA
    diag_state_key = f"state_diag_{t_id_diag}"
    col_d_btn, col_d_hint = st.columns([4, 6])
    with col_d_btn:
        if st.button(f"🤖 Generar Diagnóstico IA para {team_diag_name}", key=f"btn_diag_{t_id_diag}", type="primary", use_container_width=True):
            st.session_state[diag_state_key] = True
            
    if st.session_state.get(diag_state_key, False):
        st.markdown(f"""
        <div class="ai-box">
            <h4 style="margin-top:0;">Diagnóstico Integral: {team_diag_name}</h4>
        """, unsafe_allow_html=True)
        
        def stream_diag_words():
            for w in team_diag["summary_text"].split(" "):
                yield w + " "
                time.sleep(0.010)
                
        st.write_stream(stream_diag_words)
        st.markdown("</div>", unsafe_allow_html=True)
        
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
            st.plotly_chart(scatter_fig, use_container_width=True, theme="streamlit")
            exp_scat = analyzer.explain_chart_scouting_scatter(team_obj_scout["short_name"], roster)
            render_ai_interactive_button("💡 Ver Análisis IA de Minutos vs Puntos", exp_scat, key_id="btn_ai_scat")
            
        with col_bar:
            bar_fig = create_top_scorers_bar(
                roster,
                team_obj_scout["short_name"],
                team_obj_scout["primary_color"]
            )
            st.plotly_chart(bar_fig, use_container_width=True, theme="streamlit")
            exp_top = f"Ranking de máximos referentes de {team_obj_scout['short_name']} en puntos por juego (PPG). Los dos máximos anotadores asumen el mayor volumen de posesiones finales del esquema ofensivo."
            render_ai_interactive_button("💡 Ver Análisis IA de Referentes Anotadores", exp_top, key_id="btn_ai_top")
            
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
            st.plotly_chart(radar_fig, use_container_width=True, theme="streamlit")
            exp_p_radar = f"Perfil polar del atleta {player_data['name']} comparado con la media de su equipo. Evalúa la distribución de minutos, capacidad resolutiva de tiro y presencia en tablero."
            render_ai_interactive_button(f"💡 Ver Análisis IA de la Huella Estadística", exp_p_radar, key_id=f"btn_ai_prad_{player_data['player_id']}")
            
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
                
            p_accent_color = get_contrast_team_color(team_obj_scout.get("primary_color", "#38BDF8"), fallback="#38BDF8")
                
            st.markdown(f"""
            <div class="player-detail-card" style="border-radius:12px; padding:22px;">
                <h3 style="margin-top:0; color:{p_accent_color}; font-size:1.4rem;">{player_data['name']}</h3>
                <div style="display:flex; gap:10px; margin-bottom:14px;">
                    <span style="background:rgba(148,163,184,0.22); color:#F8FAFC; padding:4px 12px; border-radius:15px; font-weight:700; font-size:0.85em; border:1px solid rgba(148,163,184,0.3);">{p_dorsal}</span>
                    <span style="background:rgba(59,130,246,0.22); color:#60A5FA; padding:4px 12px; border-radius:15px; font-weight:600; font-size:0.85em; border:1px solid rgba(59,130,246,0.4);">{player_data['position']}</span>
                    <span style="background:rgba(34,197,94,0.22); color:#4ADE80; padding:4px 12px; border-radius:15px; font-weight:600; font-size:0.85em; border:1px solid rgba(34,197,94,0.4);">{'Titular' if player_data['is_starter'] else 'Rotación'}</span>
                </div>
                <div style="font-size:0.92em; color:#CBD5E1; line-height:1.7; margin-bottom:15px;">
                    <b>Estatura:</b> {player_data['height_m']:.2f} m &nbsp;|&nbsp; 
                    <b>Peso:</b> {int(player_data['weight_kg'])} kg &nbsp;|&nbsp; 
                    <b>Nacionalidad:</b> {player_data['nationality']}<br>
                    <b>Fecha de Nacimiento:</b> {player_data['birth_date'] if pd.notna(player_data['birth_date']) else 'No registrada'}
                </div>
            </div>
            """, unsafe_allow_html=True)
            
            # Botón interactivo para ver la evaluación táctica de la IA
            p_eval_key = f"p_eval_state_{player_data['player_id']}"
            if st.button(f"🤖 Ver Evaluación Táctica IA de {player_data['name']}", key=f"btn_p_eval_{player_data['player_id']}", type="secondary", use_container_width=True):
                st.session_state[p_eval_key] = True
                
            if st.session_state.get(p_eval_key, False):
                st.markdown("""
                <div class="ai-box" style="margin-top:10px;">
                    <b>Evaluación Táctica del Agente IA:</b>
                """, unsafe_allow_html=True)
                
                eval_full_text = " ".join(eval_points)
                def stream_eval_words():
                    for w in eval_full_text.split(" "):
                        yield w + " "
                        time.sleep(0.010)
                        
                st.write_stream(stream_eval_words)
                st.markdown("</div>", unsafe_allow_html=True)
            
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
                c1_color = get_contrast_team_color(team_cmp_1_obj.get("primary_color", "#38BDF8"), fallback="#38BDF8")
                c2_color = get_contrast_team_color(team_cmp_2_obj.get("primary_color", "#F87171"), fallback="#F87171")
                    
                cmp_radar_fig = create_player_comparison_radar(
                    p1_data, p2_data,
                    team_cmp_1_obj["short_name"],
                    team_cmp_2_obj["short_name"],
                    c1_color, c2_color
                )
                st.plotly_chart(cmp_radar_fig, use_container_width=True, theme="streamlit")
                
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
                
            # Botón interactivo para ver el dictamen comparativo de la IA
            exp_cmp = analyzer.explain_player_comparison(p1_data, p2_data, team_cmp_1_obj["short_name"], team_cmp_2_obj["short_name"])
            render_ai_interactive_button("💡 Ver Dictamen Comparativo IA de Jugadores", exp_cmp, key_id="btn_ai_cmp_eval")
        else:
            st.info(f"Uno de los equipos seleccionados no tiene atletas registrados en la posición de {cmp_position}.")
            
    else:
        st.info("No se encontraron jugadores que coincidan con los filtros seleccionados.")
