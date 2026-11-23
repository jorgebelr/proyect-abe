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
    create_league_efficiency_quadrant,
    create_player_scouting_scatter,
    create_top_scorers_bar,
    create_player_radar_chart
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

    # Duelo de figuras y duplas anotadoras oficiales
    h_players = loader.get_team_players(home_id)
    a_players = loader.get_team_players(away_id)
    
    with st.expander("👥 Duelo de Figuras y Duplas Anotadoras Oficiales", expanded=False):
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
        <span style="font-size:0.8em; color:#475569;">Últimos 2 puestos</span>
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
    st.markdown("### 🎯 Módulo de Visoría de Jugadores y Plantillas Oficiales")
    st.caption("Base de datos de 434 estudiantes-atletas verificados de la División I Varonil (Temporada 2026-2027).")
    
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
        name_search = st.text_input("Buscar jugador por nombre:", placeholder="Ej. Delgado, Talavera...")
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
        st.subheader(f"📊 Análisis Gráfico de la Plantilla: {team_scout_name} (Plotly)")
        col_scatter, col_bar = st.columns([6, 6])
        with col_scatter:
            scatter_fig = create_player_scouting_scatter(
                roster,
                team_obj_scout["short_name"],
                team_obj_scout["primary_color"]
            )
            st.plotly_chart(scatter_fig, use_container_width=True)
            st.caption("💡 *El tamaño de cada burbuja representa el % de Uso ofensivo (Usage Rate). Las líneas punteadas marcan el promedio de minutos y anotación del equipo.*")
            
        with col_bar:
            bar_fig = create_top_scorers_bar(
                roster,
                team_obj_scout["short_name"],
                team_obj_scout["primary_color"]
            )
            st.plotly_chart(bar_fig, use_container_width=True)
            st.caption("💡 *Ranking de máximos anotadores por puntos por partido (PPG).*")
            
        st.markdown("---")
        
        # 2. Tabla oficial de jugadores
        st.subheader("📋 Plantilla Oficial Registrada (Roster Completo)")
        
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
        roster_disp["is_starter"] = roster_disp["is_starter"].apply(lambda s: "🟢 Titular" if s else "⚪ Rotación")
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
        st.subheader("🔍 Ficha Individual de Visoría y Perfil de Rendimiento")
        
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
            <div style="background:#F8FAFC; border:1px solid #E2E8F0; border-radius:10px; padding:20px;">
                <h3 style="margin-top:0; color:{team_obj_scout['primary_color']};">{player_data['name']}</h3>
                <div style="display:flex; gap:10px; margin-bottom:12px;">
                    <span style="background:#E2E8F0; padding:3px 10px; border-radius:15px; font-weight:700; font-size:0.85em;">{p_dorsal}</span>
                    <span style="background:#DBEAFE; color:#1E40AF; padding:3px 10px; border-radius:15px; font-weight:600; font-size:0.85em;">{player_data['position']}</span>
                    <span style="background:#DCFCE7; color:#166534; padding:3px 10px; border-radius:15px; font-weight:600; font-size:0.85em;">{'🟢 Titular' if player_data['is_starter'] else '⚪ Rotación'}</span>
                </div>
                <div style="font-size:0.92em; color:#475569; line-height:1.6; margin-bottom:15px;">
                    <b>Estatura:</b> {player_data['height_m']:.2f} m &nbsp;|&nbsp; 
                    <b>Peso:</b> {int(player_data['weight_kg'])} kg &nbsp;|&nbsp; 
                    <b>Nacionalidad:</b> {player_data['nationality']}<br>
                    <b>Fecha de Nacimiento:</b> {player_data['birth_date'] if pd.notna(player_data['birth_date']) else 'No registrada'}
                </div>
                <div style="border-top:1px solid #E2E8F0; padding-top:12px;">
                    <b style="color:#0F172A; font-size:0.95em;">Evaluación Táctica de la IA:</b>
                    <ul style="margin-top:6px; padding-left:20px; font-size:0.9em; color:#334155;">
                        {''.join(f'<li>{pt}</li>' for pt in eval_points)}
                    </ul>
                </div>
            </div>
            """, unsafe_allow_html=True)
            
    else:
        st.info("No se encontraron jugadores que coincidan con los filtros seleccionados.")
