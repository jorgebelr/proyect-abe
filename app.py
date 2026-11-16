"""
app.py
Plataforma de Visualización y Análisis Predictivo - Liga ABE (División I).
Temporada 2026-2027 · Actualizada al día de hoy: 16 de Noviembre de 2026.
Universidad Pontificia Comillas - ICAI
Autor: Jorge Alejandro Beltrán Rosales | Docente: David Martín Corral Calvo
"""

import os
import sys
import time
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
    page_title="Liga ABE Analytics | Temporada 2026-2027",
    page_icon="🏀",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Estilos CSS modernos
st.markdown("""
<style>
    .header-container {
        padding: 10px 0 20px 0;
        border-bottom: 2px solid #E2E8F0;
        margin-bottom: 20px;
    }
    .header-title {
        font-size: 2.1rem;
        font-weight: 800;
        color: #0F172A;
        margin: 0;
    }
    .header-subtitle {
        font-size: 0.95rem;
        color: #64748B;
        margin-top: 4px;
    }
    .filter-card {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 16px 20px;
        margin-bottom: 22px;
    }
    .score-badge-finished {
        background-color: #DCFCE7;
        color: #166534;
        font-weight: 700;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.85rem;
        display: inline-block;
    }
    .score-badge-scheduled {
        background-color: #E0F2FE;
        color: #0369A1;
        font-weight: 700;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.85rem;
        display: inline-block;
    }
    .ai-box {
        background-color: #F0FDF4;
        border-left: 5px solid #22C55E;
        padding: 18px 22px;
        border-radius: 8px;
        margin-top: 15px;
        margin-bottom: 20px;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 12px;
    }
    .stTabs [data-baseweb="tab"] {
        padding: 10px 20px;
        font-weight: 600;
        border-radius: 6px;
    }
</style>
""", unsafe_allow_html=True)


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
    <div style="display: flex; justify-content: space-between; align-items: center;">
        <div>
            <div class="header-title">🏀 Liga ABE Analytics & Prediction</div>
            <div class="header-subtitle">Asociación de Basquetbol Estudiantil (México) · División I Varonil · Temporada 2026-2027</div>
        </div>
        <div style="text-align: right; font-size: 0.85rem; color: #475569;">
            <b>Fecha del Sistema:</b> 16 de Noviembre de 2026<br>
            <i>Universidad Pontificia Comillas - ICAI</i>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# -------------------------------------------------------------
# TIRA SUPERIOR DE PESTAÑAS (NAVEGACIÓN PRINCIPAL)
# -------------------------------------------------------------
tab_encuentro, tab_modelado, tab_tabla, tab_visorias = st.tabs([
    "🏀 Encuentro del Día",
    "🔬 Resultados del Modelado",
    "📊 Tabla General & Diagnóstico",
    "🎯 Visoría de Jugadores"
])

# =============================================================
# PESTAÑA 1: ENCUENTRO DEL DÍA
# =============================================================
with tab_encuentro:
    # CAJA DE FILTRADO DIRECTO EN LA VENTANA
    st.markdown('<div class="filter-card">', unsafe_allow_html=True)
    st.markdown("##### 🔍 Selector de Encuentro y Fecha")
    
    col_f1, col_f2 = st.columns([5, 7])
    
    # 1. Selector de Fecha (número de día, mes en letra, año)
    dates_info = loader.get_available_dates_info()
    date_labels = [d["full_label"] for d in dates_info]
    
    # Índice por defecto: HOY (16 de Noviembre de 2026)
    today_index = 0
    for idx, d in enumerate(dates_info):
        if d["is_today"]:
            today_index = idx
            break
            
    with col_f1:
        selected_date_label = st.selectbox(
            "📅 Selecciona la Fecha del Calendario:",
            options=date_labels,
            index=today_index,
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
                status_tag = f"✅ FINALIZADO ({row['home_score']} - {row['away_score']})"
            else:
                status_tag = f"⏳ PROGRAMADO (Jornada {row['jornada']})"
            lbl = f"{status_tag} | {row['home_name']} (L) vs {row['away_name']} (V)"
            match_options_labels.append(lbl)
            match_data_map[lbl] = row
            
    custom_duel_lbl = "⚙️ Personalizar otro enfrentamiento entre 2 equipos..."
    all_match_choices = match_options_labels + [custom_duel_lbl]
    
    with col_f2:
        selected_match_choice = st.selectbox(
            f"🏀 Encuentros del día ({selected_date_display}):",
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

    # TARJETA PRINCIPAL DEL PARTIDO
    st.markdown(f"""
    <div style="background: white; border: 1px solid #E2E8F0; border-radius: 12px; padding: 22px; margin-bottom: 25px; box-shadow: 0 2px 6px rgba(0,0,0,0.04);">
        <div style="text-align: center; margin-bottom: 12px;">
            <span style="font-size: 0.9rem; color: #64748B; font-weight: 600;">FECHA DEL ENCUENTRO: {selected_date_display}</span><br>
            {"<span class='score-badge-finished'>PARTIDO FINALIZADO</span>" if match_status == 'FINISHED' else "<span class='score-badge-scheduled'>PARTIDO PROGRAMADO</span>"}
        </div>
        <div style="display: flex; justify-content: space-around; align-items: center; flex-wrap: wrap;">
            <div style="text-align: center; flex: 1; min-width: 200px;">
                <h2 style="color: {home_team['primary_color']}; margin: 0; font-size: 1.8rem;">{home_team['name']}</h2>
                <span style="font-size: 0.9rem; color: #475569;">Local · Posición {home_stats['Pos']}º ({home_stats['W']}-{home_stats['L']})</span>
            </div>
            <div style="text-align: center; padding: 0 25px;">
                {f"<div style='font-size: 2.8rem; font-weight: 900; color: #0F172A;'>{int(current_match['home_score'])} - {int(current_match['away_score'])}</div><span style='color: #64748B; font-size: 0.85rem;'>Marcador Final</span>" if match_status == 'FINISHED' else "<div style='font-size: 2.2rem; font-weight: 800; color: #94A3B8;'>VS</div><span style='color: #64748B; font-size: 0.85rem;'>Por Disputarse</span>"}
            </div>
            <div style="text-align: center; flex: 1; min-width: 200px;">
                <h2 style="color: {away_team['primary_color']}; margin: 0; font-size: 1.8rem;">{away_team['name']}</h2>
                <span style="font-size: 0.9rem; color: #475569;">Visitante · Posición {away_stats['Pos']}º ({away_stats['W']}-{away_stats['L']})</span>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ---------------------------------------------------------
    # ANIMACIÓN Y BOTÓN: "CONSEJO IA"
    # ---------------------------------------------------------
    st.markdown("#### 🤖 Inteligencia Artificial del Encuentro")
    
    # Clave de estado para persistir el análisis al interactuar
    session_ai_key = f"ai_advice_{home_id}_{away_id}_{selected_date_raw}_{match_status}"
    
    col_btn, col_hint = st.columns([3, 7])
    with col_btn:
        btn_consejo = st.button("💡 Consejo IA", type="primary", use_container_width=True)
    with col_hint:
        st.caption("Presiona para ejecutar el diagnóstico probabilístico y la conclusión táctica generada por la IA.")

    if btn_consejo:
        st.session_state[session_ai_key] = True

    if st.session_state.get(session_ai_key, False):
        with st.spinner("🧠 Analizando variables tácticas, Four Factors, localía y tendencias recientes..."):
            time.sleep(0.6)  # Animación de procesamiento
            
        st.markdown('<div class="ai-box">', unsafe_allow_html=True)
        if match_status == "FINISHED":
            diag = analyzer.generate_match_conclusion(current_match)
            st.markdown(f"### 📋 Conclusión Táctica del Partido (Post-Game)")
            st.markdown(f"**Vencedor:** <b style='color:#166534;'>{diag['winner_name']}</b> por diferencia de {diag['margin']} puntos.", unsafe_allow_html=True)
            
            # Efecto typewriter / streaming de la síntesis
            def stream_text():
                words = diag['summary_text'].split(" ")
                for w in words:
                    yield w + " "
                    time.sleep(0.015)
                    
            st.write_stream(stream_text)
            st.markdown("**Factores Estadísticos Decisivos:**")
            for factor in diag["key_factors"]:
                st.markdown(f"- 🏀 {factor}")
        else:
            pred = predictor.predict_matchup(home_id, away_id, standings_df)
            diag = analyzer.generate_matchup_preview(home_id, away_id, pred)
            st.markdown(f"### 🔮 Consejo Táctico y Pronóstico Pre-Partido")
            
            def stream_text_pre():
                words = diag['summary_text'].split(" ")
                for w in words:
                    yield w + " "
                    time.sleep(0.015)
                    
            st.write_stream(stream_text_pre)
            st.markdown("**Claves para el Encuentro:**")
            for factor in diag["key_factors"]:
                st.markdown(f"- ⚡ {factor}")
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("---")

    # ---------------------------------------------------------
    # SECCIÓN DE VISUALIZACIONES INTERACTIVAS (PLOTLY)
    # ---------------------------------------------------------
    if match_status == "FINISHED":
        st.subheader("📊 Estadísticas Oficiales y Desglose del Partido (Plotly)")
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
    else:
        st.subheader("⚡ Pronóstico Probabilístico y Radar Táctico (Plotly)")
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

    # Fila adicional: Evolución temporal de 5 juegos y Cuadrante de la liga
    col_roll, col_quad = st.columns([6, 6])
    history_h = loader.get_team_history(home_id)
    history_a = loader.get_team_history(away_id)
    
    with col_roll:
        st.subheader("📈 Evolución de Rendimiento Reciente (Plotly)")
        roll_fig = create_rolling_performance_chart(
            history_h, history_a,
            home_team["short_name"], away_team["short_name"],
            home_team["primary_color"], away_team["primary_color"]
        )
        st.plotly_chart(roll_fig, use_container_width=True)
        
    with col_quad:
        st.subheader("🗺️ Cuadrante de Eficiencia en la Liga (Plotly)")
        quad_fig = create_league_efficiency_quadrant(standings_df, home_id, away_id)
        st.plotly_chart(quad_fig, use_container_width=True)

# =============================================================
# PESTAÑA 2: RESULTADOS DEL MODELADO (MATPLOTLIB)
# =============================================================
with tab_modelado:
    st.markdown("### 🔬 Resultados del Modelado Estadístico y Predictivo")
    st.markdown("Visualizaciones de rigor científico generadas con **Matplotlib** para exponer la arquitectura, calibración y proyecciones estocásticas del modelo.")
    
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
    
    with st.expander("Ver tabla completa de Odds Ratios y significancia"):
        st.dataframe(predictor.get_coefficients_summary(), use_container_width=True)
        
    st.markdown("---")
    
    # 2. Matplotlib: Calibración y Curva ROC
    st.subheader("2. Curva de Calibración Probabilística y Curva ROC (Matplotlib)")
    st.caption("Verifica que las probabilidades predichas coincidan con la frecuencia empírica real (calibración sin sobreconfianza).")
    fig_calib = plot_model_calibration_and_roc(predictor)
    st.pyplot(fig_calib)
    
    st.markdown("---")
    
    # 3. Matplotlib: Monte Carlo
    st.subheader(f"3. Simulación Estocástica Monte Carlo de Cierre de Temporada (Matplotlib)")
    team_mc_select = st.selectbox(
        "Seleccionar equipo para proyectar distribución final:",
        options=teams_df["name"].tolist(),
        index=0
    )
    t_id_mc = dict(zip(teams_df["name"], teams_df["id"]))[team_mc_select]
    team_obj_mc = loader.get_team_by_id(t_id_mc)
    
    fig_mc = plot_monte_carlo_distribution(mc_positions, team_mc_select, t_id_mc, team_obj_mc["primary_color"])
    st.pyplot(fig_mc)
    
    # Métricas de Monte Carlo para ese equipo
    team_mc_data = mc_summary[mc_summary["team_id"] == t_id_mc].iloc[0]
    p1, p2, p3 = st.columns(3)
    p1.markdown(f"""
    <div style="background:#F0FDF4; border:1px solid #BBF7D0; padding:12px; border-radius:8px; text-align:center;">
        <span style="color:#166534; font-size:0.85em; font-weight:600;">CLASIFICACIÓN 'OCHO GRANDES'</span>
        <h2 style="color:#166534; margin:4px 0;">{team_mc_data['playoff_prob']}%</h2>
        <span style="font-size:0.8em; color:#475569;">Puestos 1º al 8º</span>
    </div>
    """, unsafe_allow_html=True)
    
    p2.markdown(f"""
    <div style="background:#FEFCE8; border:1px solid #FEF08A; padding:12px; border-radius:8px; text-align:center;">
        <span style="color:#854D0E; font-size:0.85em; font-weight:600;">PERMANENCIA DIVISIÓN I</span>
        <h2 style="color:#854D0E; margin:4px 0;">{team_mc_data['safe_prob']}%</h2>
        <span style="font-size:0.8em; color:#475569;">Puestos 9º al 16º</span>
    </div>
    """, unsafe_allow_html=True)
    
    p3.markdown(f"""
    <div style="background:#FEF2F2; border:1px solid #FECACA; padding:12px; border-radius:8px; text-align:center;">
        <span style="color:#991B1B; font-size:0.85em; font-weight:600;">RIESGO DE DESCENSO A DIV. II</span>
        <h2 style="color:#991B1B; margin:4px 0;">{team_mc_data['relegation_prob']}%</h2>
        <span style="font-size:0.8em; color:#475569;">Puestos 17º y 18º</span>
    </div>
    """, unsafe_allow_html=True)

# =============================================================
# PESTAÑA 3: TABLA GENERAL & DIAGNÓSTICO
# =============================================================
with tab_tabla:
    st.markdown("### 📊 Tabla de Posiciones y Clasificación General")
    st.caption("Actualizada con partidos disputados hasta el 16 de Noviembre de 2026.")
    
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
    
    st.subheader("📋 Bloque de Diagnóstico Automático por Equipo")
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
        st.markdown("##### 🟢 Fortalezas Cuantitativas:")
        for s in team_diag["strengths"]:
            st.markdown(f"- {s}")
    with col_w:
        st.markdown("##### 🔴 Áreas Vulnerables / Debilidades:")
        for w in team_diag["weaknesses"]:
            st.markdown(f"- {w}")

# =============================================================
# PESTAÑA 4: VISORÍA DE JUGADORES (SCOUTING)
# =============================================================
with tab_visorias:
    st.markdown("### 🎯 Módulo de Visoría de Jugadores (Scouting)")
    col_scout_t, col_scout_p = st.columns([6, 6])
    
    with col_scout_t:
        team_scout_name = st.selectbox("Filtrar por Equipo:", options=teams_df["name"].tolist(), index=0)
    with col_scout_p:
        pos_filter = st.multiselect("Filtrar por Posición:", options=["Base", "Escolta", "Alero", "Ala-Pívot", "Pívot"], default=[])
        
    t_id_scout = dict(zip(teams_df["name"], teams_df["id"]))[team_scout_name]
    roster = loader.get_team_players(t_id_scout)
    
    if pos_filter:
        roster = roster[roster["position"].isin(pos_filter)]
        
    st.markdown("---")
    
    if not roster.empty:
        top_scorer = roster.iloc[0]
        top_reb = roster.sort_values("rpg", ascending=False).iloc[0]
        top_ast = roster.sort_values("apg", ascending=False).iloc[0]
        
        c1, c2, c3 = st.columns(3)
        c1.metric("Líder Anotador", f"{top_scorer['name']} (#{top_scorer['jersey']})", f"{top_scorer['ppg']} PPG")
        c2.metric("Líder Rebotes", f"{top_reb['name']} (#{top_reb['jersey']})", f"{top_reb['rpg']} RPG")
        c3.metric("Líder Asistencias", f"{top_ast['name']} (#{top_ast['jersey']})", f"{top_ast['apg']} APG")
        
        roster_disp = roster[["jersey", "name", "position", "ppg", "rpg", "apg", "mpg", "usage_pct", "is_starter"]].copy()
        roster_disp.rename(columns={
            "jersey": "#", "name": "Jugador", "position": "Posición",
            "ppg": "Puntos (PPG)", "rpg": "Rebotes (RPG)", "apg": "Asistencias (APG)",
            "mpg": "Minutos (MPG)", "usage_pct": "% Uso (USG)", "is_starter": "Titular"
        }, inplace=True)
        st.dataframe(roster_disp, use_container_width=True, hide_index=True)
    else:
        st.info("No hay jugadores que coincidan con los filtros seleccionados.")
