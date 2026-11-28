"""
plotly_charts.py
Visualizaciones interactivas construidas con Plotly para análisis de partidos,
comparación táctica directa (Head-to-Head), radar de fortalezas, termómetro de probabilidad,
estadísticas de partidos finalizados y cuadrantes de eficiencia de la Liga ABE.
"""

import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np


def get_contrast_team_color(hex_color, fallback="#38BDF8"):
    """
    Garantiza que el color del equipo tenga contraste óptimo sobre fondos oscuros (#0B0F19 / #131C2E).
    Si el color es negro, gris oscuro, o azul marino excesivamente oscuro, se mapea a un tono luminoso.
    """
    if not hex_color or hex_color == "#000000" or str(hex_color).lower() in ["#000", "#111", "#1a1a1a"]:
        return fallback
    clean = str(hex_color).lstrip("#")
    if len(clean) == 6:
        try:
            r, g, b = tuple(int(clean[i:i+2], 16) for i in (0, 2, 4))
            luminance = (0.299 * r + 0.587 * g + 0.114 * b)
            if luminance < 95:
                # Si el canal dominante es azul (como los Tecs o UANE)
                if b >= r and b >= g:
                    return "#38BDF8"  # Azul cielo luminoso
                elif r >= g and r >= b:
                    return "#F87171"  # Coral / rojo luminoso
                elif g >= r and g >= b:
                    return "#34D399"  # Verde esmeralda luminoso
                else:
                    return "#CBD5E1"  # Gris plata claro
        except Exception:
            return fallback
    return hex_color


def create_radar_comparison(team_a_stats, team_b_stats, team_a_name, team_b_name, color_a="#38BDF8", color_b="#F87171"):
    """
    Crea un gráfico de radar interactivo comparando las 6 dimensiones clave.
    """
    color_a = get_contrast_team_color(color_a, fallback="#38BDF8")
    color_b = get_contrast_team_color(color_b, fallback="#F87171")
    
    categories = [
        "Eficiencia Ofensiva",
        "Seguridad Defensiva",
        "% Victorias",
        "Efic. Tiro (eFG%)",
        "Cuidado Balón (1/TOV)",
        "Net Rating Relativo"
    ]
    
    a_off = np.clip((team_a_stats["Off_Rating"] - 90) / 30.0 * 100, 10, 100)
    b_off = np.clip((team_b_stats["Off_Rating"] - 90) / 30.0 * 100, 10, 100)
    
    a_def = np.clip((115 - team_a_stats["Def_Rating"]) / 30.0 * 100, 10, 100)
    b_def = np.clip((115 - team_b_stats["Def_Rating"]) / 30.0 * 100, 10, 100)
    
    a_pct = team_a_stats["PCT"] * 100
    b_pct = team_b_stats["PCT"] * 100
    
    a_efg = np.clip((team_a_stats["eFG_Pct"] - 0.40) / 0.20 * 100, 10, 100)
    b_efg = np.clip((team_b_stats["eFG_Pct"] - 0.40) / 0.20 * 100, 10, 100)
    
    a_tov = np.clip((22 - team_a_stats["TOV_PG"]) / 14.0 * 100, 10, 100)
    b_tov = np.clip((22 - team_b_stats["TOV_PG"]) / 14.0 * 100, 10, 100)
    
    a_net = np.clip((team_a_stats["Net_Rating"] + 15) / 30.0 * 100, 10, 100)
    b_net = np.clip((team_b_stats["Net_Rating"] + 15) / 30.0 * 100, 10, 100)
    
    values_a = [a_off, a_def, a_pct, a_efg, a_tov, a_net]
    values_b = [b_off, b_def, b_pct, b_efg, b_tov, b_net]
    
    values_a += [values_a[0]]
    values_b += [values_b[0]]
    cat_closed = categories + [categories[0]]
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatterpolar(
        r=values_a,
        theta=cat_closed,
        fill="toself",
        fillcolor=f"rgba{_hex_to_rgb(color_a, 0.25)}",
        line=dict(color=color_a, width=2.5),
        name=team_a_name,
        hovertemplate="<b>%{theta}</b>: %{r:.1f} pts<extra></extra>"
    ))
    
    fig.add_trace(go.Scatterpolar(
        r=values_b,
        theta=cat_closed,
        fill="toself",
        fillcolor=f"rgba{_hex_to_rgb(color_b, 0.25)}",
        line=dict(color=color_b, width=2.5),
        name=team_b_name,
        hovertemplate="<b>%{theta}</b>: %{r:.1f} pts<extra></extra>"
    ))
    
    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 100],
                showticklabels=False,
                linecolor="rgba(148,163,184,0.3)",
                gridcolor="rgba(148,163,184,0.2)"
            ),
            angularaxis=dict(
                tickfont=dict(size=11, family="sans-serif", color="#E2E8F0"),
                rotation=90,
                direction="clockwise"
            ),
            bgcolor="rgba(0,0,0,0)"
        ),
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=-0.15, xanchor="center", x=0.5, font=dict(color="#E2E8F0")),
        margin=dict(l=30, r=30, t=30, b=30),
        height=380,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)"
    )
    return fig


def create_win_probability_gauge(prob_home_pct, home_name, away_name, color_home="#38BDF8", color_away="#F87171"):
    """Termómetro interactivo de probabilidad de victoria."""
    color_home = get_contrast_team_color(color_home, fallback="#38BDF8")
    color_away = get_contrast_team_color(color_away, fallback="#F87171")
    
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=prob_home_pct,
        number={"suffix": "%", "font": {"size": 36, "color": "#F8FAFC"}},
        title={
            "text": f"<b>Probabilidad de Victoria Local</b><br><span style='font-size:0.85em;color:#94A3B8;'>{home_name} vs {away_name}</span>",
            "font": {"size": 15, "color": "#F8FAFC"}
        },
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#94A3B8", "tickfont": {"color": "#CBD5E1"}},
            "bar": {"color": color_home, "thickness": 0.3},
            "bgcolor": "rgba(30, 41, 59, 0.6)",
            "borderwidth": 1,
            "bordercolor": "rgba(148, 163, 184, 0.3)",
            "steps": [
                {"range": [0, 40], "color": "rgba(239, 68, 68, 0.25)"},
                {"range": [40, 60], "color": "rgba(234, 179, 8, 0.25)"},
                {"range": [60, 100], "color": "rgba(34, 197, 94, 0.25)"}
            ],
            "threshold": {
                "line": {"color": "#F8FAFC", "width": 3},
                "thickness": 0.75,
                "value": prob_home_pct
            }
        }
    ))
    
    fig.update_layout(
        height=260,
        margin=dict(l=25, r=25, t=50, b=20),
        paper_bgcolor="rgba(0,0,0,0)"
    )
    return fig


def create_match_boxscore_chart(match_row, home_name, away_name, color_home="#38BDF8", color_away="#F87171"):
    """
    Gráfico de barras agrupadas comparativo para partidos FINALIZADOS:
    Puntos anotados, eFG% (x100), Rebotes totales, Pérdidas de balón y TL% (x100).
    """
    color_home = get_contrast_team_color(color_home, fallback="#38BDF8")
    color_away = get_contrast_team_color(color_away, fallback="#F87171")
    
    metrics = ["Puntos", "Efic. Tiro (eFG%)", "Rebotes", "Pérdidas Balón", "Tiros Libres %"]
    
    home_vals = [
        match_row["home_score"],
        round(match_row["home_efg_pct"] * 100, 1),
        match_row["home_rebounds"],
        match_row["home_turnovers"],
        round(match_row["home_ft_pct"] * 100, 1)
    ]
    
    away_vals = [
        match_row["away_score"],
        round(match_row["away_efg_pct"] * 100, 1),
        match_row["away_rebounds"],
        match_row["away_turnovers"],
        round(match_row["away_ft_pct"] * 100, 1)
    ]
    
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        x=metrics,
        y=home_vals,
        name=f"{home_name} (Local)",
        marker_color=color_home,
        text=home_vals,
        textposition="auto",
        textfont=dict(color="#FFFFFF")
    ))
    
    fig.add_trace(go.Bar(
        x=metrics,
        y=away_vals,
        name=f"{away_name} (Visitante)",
        marker_color=color_away,
        text=away_vals,
        textposition="auto",
        textfont=dict(color="#FFFFFF")
    ))
    
    fig.update_layout(
        title="<b>Comparativa Estadística Oficial del Partido (Boxscore)</b>",
        title_font_size=14,
        barmode="group",
        height=320,
        margin=dict(l=30, r=20, t=50, b=30),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#E2E8F0"),
        xaxis=dict(gridcolor="rgba(148, 163, 184, 0.15)", tickfont=dict(color="#E2E8F0")),
        yaxis=dict(gridcolor="rgba(148, 163, 184, 0.15)", tickfont=dict(color="#E2E8F0")),
        legend=dict(orientation="h", yanchor="bottom", y=-0.25, xanchor="center", x=0.5, font=dict(color="#E2E8F0"))
    )
    return fig


def create_rolling_performance_chart(history_a, history_b, name_a, name_b, color_a="#38BDF8", color_b="#F87171"):
    """Evolución temporal del diferencial con media móvil a 5 juegos."""
    color_a = get_contrast_team_color(color_a, fallback="#38BDF8")
    color_b = get_contrast_team_color(color_b, fallback="#F87171")
    fig = go.Figure()
    
    if not history_a.empty and "rolling_margin_5" in history_a.columns:
        fig.add_trace(go.Scatter(
            x=list(range(1, len(history_a) + 1)),
            y=history_a["rolling_margin_5"],
            mode="lines+markers",
            name=f"{name_a} (Media móvil 5)",
            line=dict(color=color_a, width=3),
            marker=dict(size=6),
            hovertemplate="Jornada %{x}<br>Diferencial Promedio: %{y:+.1f} pts<extra></extra>"
        ))
        
    if not history_b.empty and "rolling_margin_5" in history_b.columns:
        fig.add_trace(go.Scatter(
            x=list(range(1, len(history_b) + 1)),
            y=history_b["rolling_margin_5"],
            mode="lines+markers",
            name=f"{name_b} (Media móvil 5)",
            line=dict(color=color_b, width=3, dash="dot"),
            marker=dict(size=6),
            hovertemplate="Jornada %{x}<br>Diferencial Promedio: %{y:+.1f} pts<extra></extra>"
        ))
        
    fig.add_hline(y=0, line_dash="dash", line_color="#94A3B8", annotation_text="Margen Par (0 pts)")
    
    fig.update_layout(
        title="<b>Evolución del Diferencial de Puntos (Media Móvil 5 Juegos)</b>",
        title_font_size=14,
        xaxis_title="Jornadas Disputadas",
        yaxis_title="Diferencial Promedio (Pts)",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=-0.3, xanchor="center", x=0.5),
        margin=dict(l=40, r=20, t=40, b=40),
        height=320,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#E2E8F0"),
        xaxis=dict(gridcolor="rgba(148, 163, 184, 0.15)"),
        yaxis=dict(gridcolor="rgba(148, 163, 184, 0.15)")
    )
    return fig


def create_league_efficiency_quadrant(standings_df, highlight_a_id=None, highlight_b_id=None):
    """Cuadrante de Eficiencia Ofensiva vs Defensiva."""
    df = standings_df.copy()
    avg_off = df["Off_Rating"].mean()
    avg_def = df["Def_Rating"].mean()
    
    df["Marker_Size"] = 12
    df["Category"] = "Otros Equipos"
    
    if highlight_a_id:
        df.loc[df["team_id"] == highlight_a_id, "Marker_Size"] = 22
        df.loc[df["team_id"] == highlight_a_id, "Category"] = "Equipo Local"
    if highlight_b_id:
        df.loc[df["team_id"] == highlight_b_id, "Marker_Size"] = 22
        df.loc[df["team_id"] == highlight_b_id, "Category"] = "Equipo Visitante"
        
    fig = px.scatter(
        df,
        x="Off_Rating",
        y="Def_Rating",
        text="short_name",
        color="Category",
        color_discrete_map={
            "Equipo Local": "#3B82F6",
            "Equipo Visitante": "#EF4444",
            "Otros Equipos": "#64748B"
        },
        size="Marker_Size",
        hover_data=["team_name", "W", "L", "Net_Rating"],
        title="<b>Cuadrante de Eficiencia: Ritmo Ofensivo vs Defensivo</b>"
    )
    
    fig.update_yaxes(autorange="reversed")
    fig.add_vline(x=avg_off, line_dash="dash", line_color="#64748B")
    fig.add_hline(y=avg_def, line_dash="dash", line_color="#64748B")
    
    fig.update_traces(
        textposition="top center",
        textfont_size=10,
        textfont_color="#E2E8F0"
    )
    
    fig.update_layout(
        xaxis_title="Eficiencia Ofensiva (Pts / 100 pos)",
        yaxis_title="Eficiencia Defensiva (Pts permitidos / 100 pos - Arriba es mejor)",
        height=380,
        margin=dict(l=40, r=20, t=50, b=40),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#E2E8F0"),
        xaxis=dict(gridcolor="rgba(148, 163, 184, 0.15)"),
        yaxis=dict(gridcolor="rgba(148, 163, 184, 0.15)"),
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=-0.25, xanchor="center", x=0.5, font=dict(color="#E2E8F0"))
    )
    return fig


def _hex_to_rgba(hex_code, alpha=1.0):
    hex_code = str(hex_code).lstrip("#")
    if len(hex_code) == 6:
        r, g, b = tuple(int(hex_code[i:i+2], 16) for i in (0, 2, 4))
    else:
        r, g, b = (50, 50, 50)
    return f"rgba({r}, {g}, {b}, {alpha})"


def _hex_to_rgb(hex_code, alpha=1.0):
    hex_code = str(hex_code).lstrip("#")
    if len(hex_code) == 6:
        r, g, b = tuple(int(hex_code[i:i+2], 16) for i in (0, 2, 4))
    else:
        r, g, b = (50, 50, 50)
    return f"({r}, {g}, {b}, {alpha})"
def _format_jersey_num(val):
    if pd.isna(val) or val == "" or str(val).lower() == "nan":
        return "S/N"
    try:
        return f"#{int(float(val))}"
    except Exception:
        return f"#{val}"


def create_player_scouting_scatter(roster_df, team_name, primary_color="#38BDF8"):
    """
    Gráfico de dispersión para visoría (Scouting):
    Eje X: Minutos por Partido (MPG)
    Eje Y: Puntos por Partido (PPG)
    Tamaño de burbuja: % de Uso (Usage Rate)
    Color: Posición del jugador
    """
    primary_color = get_contrast_team_color(primary_color, fallback="#38BDF8")
    df = roster_df.copy()
    if df.empty:
        return go.Figure()
        
    df["dorsal"] = df["jersey"].apply(_format_jersey_num)
    df["titular_label"] = df["is_starter"].apply(lambda s: "Titular" if s else "Rotación")
    
    fig = px.scatter(
        df,
        x="mpg",
        y="ppg",
        size="usage_pct",
        color="position",
        hover_name="name",
        hover_data={
            "dorsal": True,
            "position": True,
            "titular_label": True,
            "ppg": ":.1f",
            "rpg": ":.1f",
            "apg": ":.1f",
            "mpg": ":.1f",
            "usage_pct": ":.1f%",
            "height_m": ":.2f",
            "weight_kg": ":.0f"
        },
        labels={
            "mpg": "Minutos por Partido (MPG)",
            "ppg": "Puntos por Partido (PPG)",
            "position": "Posición",
            "usage_pct": "% de Uso",
            "dorsal": "Dorsal",
            "titular_label": "Rol",
            "height_m": "Estatura (m)",
            "weight_kg": "Peso (kg)"
        },
        title=f"<b>Mapa de Minutos vs Puntos: {team_name}</b>"
    )
    
    # Líneas de referencia (media de minutos y puntos)
    avg_mpg = df["mpg"].mean()
    avg_ppg = df["ppg"].mean()
    fig.add_vline(x=avg_mpg, line_dash="dash", line_color="#94A3B8", annotation_text="Media Minutos")
    fig.add_hline(y=avg_ppg, line_dash="dash", line_color="#94A3B8", annotation_text="Media Puntos")
    
    fig.update_layout(
        height=380,
        margin=dict(l=40, r=20, t=50, b=40),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#E2E8F0"),
        xaxis=dict(gridcolor="rgba(148, 163, 184, 0.15)"),
        yaxis=dict(gridcolor="rgba(148, 163, 184, 0.15)"),
        legend=dict(orientation="h", yanchor="bottom", y=-0.3, xanchor="center", x=0.5, font=dict(color="#E2E8F0"))
    )
    return fig


def create_top_scorers_bar(roster_df, team_name, primary_color="#38BDF8"):
    """
    Gráfico de barras horizontales de los líderes anotadores del equipo.
    """
    primary_color = get_contrast_team_color(primary_color, fallback="#38BDF8")
    df = roster_df.sort_values("ppg", ascending=True).tail(8).copy()
    if df.empty:
        return go.Figure()
        
    df["dorsal"] = df["jersey"].apply(_format_jersey_num)
    df["label"] = df["name"] + " (" + df["dorsal"] + " · " + df["position"] + ")"
    
    fig = go.Figure(go.Bar(
        x=df["ppg"],
        y=df["label"],
        orientation="h",
        marker_color=primary_color,
        text=df["ppg"].apply(lambda v: f"{v:.1f} PPG"),
        textposition="inside",
        insidetextanchor="middle",
        textfont=dict(color="#FFFFFF", size=11, family="sans-serif")
    ))
    
    fig.update_layout(
        title=f"<b>Líderes Anotadores: {team_name}</b>",
        title_font_size=13,
        xaxis_title="Puntos por Partido (PPG)",
        yaxis_title="",
        height=380,
        margin=dict(l=20, r=20, t=50, b=30),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#E2E8F0"),
        xaxis=dict(gridcolor="rgba(148, 163, 184, 0.15)"),
        yaxis=dict(gridcolor="rgba(148, 163, 184, 0.15)")
    )
    return fig


def create_player_radar_chart(player_row, team_df, team_color="#38BDF8"):
    """
    Gráfico polar (Radar) para el perfil individual de un jugador comparado con
    el promedio de su equipo en 5 métricas clave.
    """
    team_color = get_contrast_team_color(team_color, fallback="#38BDF8")
    categories = ["Puntos (PPG)", "Rebotes (RPG)", "Asistencias (APG)", "Minutos (MPG)", "% Uso (USG)"]
    
    # Benchmarks para normalizar a escala 0-100
    benchmarks = {
        "Puntos (PPG)": 25.0,
        "Rebotes (RPG)": 10.0,
        "Asistencias (APG)": 7.0,
        "Minutos (MPG)": 35.0,
        "% Uso (USG)": 35.0
    }
    
    p_vals = [
        min(100, (player_row["ppg"] / benchmarks["Puntos (PPG)"]) * 100),
        min(100, (player_row["rpg"] / benchmarks["Rebotes (RPG)"]) * 100),
        min(100, (player_row["apg"] / benchmarks["Asistencias (APG)"]) * 100),
        min(100, (player_row["mpg"] / benchmarks["Minutos (MPG)"]) * 100),
        min(100, (player_row["usage_pct"] / benchmarks["% Uso (USG)"]) * 100),
    ]
    # Cerrar polígono
    p_vals.append(p_vals[0])
    
    # Promedios de equipo
    t_avg_ppg = team_df["ppg"].mean()
    t_avg_rpg = team_df["rpg"].mean()
    t_avg_apg = team_df["apg"].mean()
    t_avg_mpg = team_df["mpg"].mean()
    t_avg_usg = team_df["usage_pct"].mean()
    
    t_vals = [
        min(100, (t_avg_ppg / benchmarks["Puntos (PPG)"]) * 100),
        min(100, (t_avg_rpg / benchmarks["Rebotes (RPG)"]) * 100),
        min(100, (t_avg_apg / benchmarks["Asistencias (APG)"]) * 100),
        min(100, (t_avg_mpg / benchmarks["Minutos (MPG)"]) * 100),
        min(100, (t_avg_usg / benchmarks["% Uso (USG)"]) * 100),
    ]
    t_vals.append(t_vals[0])
    
    cat_closed = categories + [categories[0]]
    
    fig = go.Figure()
    
    # Equipo
    fig.add_trace(go.Scatterpolar(
        r=t_vals,
        theta=cat_closed,
        fill="toself",
        name="Media Equipo",
        line_color="#94A3B8",
        fillcolor="rgba(148, 163, 184, 0.2)",
        line=dict(dash="dot")
    ))
    
    # Jugador
    fig.add_trace(go.Scatterpolar(
        r=p_vals,
        theta=cat_closed,
        fill="toself",
        name=player_row["name"],
        line_color=team_color,
        fillcolor=_hex_to_rgba(team_color, 0.4)
    ))
    
    dorsal_str = _format_jersey_num(player_row.get("jersey"))
    fig.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 100], showticklabels=False, linecolor="rgba(148, 163, 184, 0.2)"),
            angularaxis=dict(tickfont=dict(size=11, color="#E2E8F0")),
            bgcolor="rgba(0,0,0,0)"
        ),
        title=f"<b>Huella Estadística: {player_row['name']} ({dorsal_str})</b>",
        title_font_size=13,
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=-0.2, xanchor="center", x=0.5, font=dict(color="#E2E8F0")),
        height=380,
        margin=dict(l=40, r=40, t=50, b=40),
        paper_bgcolor="rgba(0,0,0,0)"
    )
    return fig


def create_player_comparison_radar(player_a, player_b, team_a_name, team_b_name, color_a="#38BDF8", color_b="#F87171"):
    """
    Gráfico polar comparativo directo entre dos jugadores (misma posición en equipos rivales).
    Compara 6 métricas clave: PPG, RPG, APG, MPG, USG% y True Shooting (TS%).
    """
    color_a = get_contrast_team_color(color_a, fallback="#38BDF8")
    color_b = get_contrast_team_color(color_b, fallback="#F87171")
    categories = ["Puntos (PPG)", "Rebotes (RPG)", "Asistencias (APG)", "Minutos (MPG)", "% Uso (USG)", "True Shooting (TS%)"]
    
    benchmarks = {
        "Puntos (PPG)": 25.0,
        "Rebotes (RPG)": 10.0,
        "Asistencias (APG)": 7.0,
        "Minutos (MPG)": 36.0,
        "% Uso (USG)": 35.0,
        "True Shooting (TS%)": 70.0
    }
    
    vals_a = [
        min(100, (float(player_a.get("ppg", 0)) / benchmarks["Puntos (PPG)"]) * 100),
        min(100, (float(player_a.get("rpg", 0)) / benchmarks["Rebotes (RPG)"]) * 100),
        min(100, (float(player_a.get("apg", 0)) / benchmarks["Asistencias (APG)"]) * 100),
        min(100, (float(player_a.get("mpg", 0)) / benchmarks["Minutos (MPG)"]) * 100),
        min(100, (float(player_a.get("usage_pct", 0)) / benchmarks["% Uso (USG)"]) * 100),
        min(100, (float(player_a.get("true_shooting_pct", 50.0)) / benchmarks["True Shooting (TS%)"]) * 100),
    ]
    vals_a.append(vals_a[0])
    
    vals_b = [
        min(100, (float(player_b.get("ppg", 0)) / benchmarks["Puntos (PPG)"]) * 100),
        min(100, (float(player_b.get("rpg", 0)) / benchmarks["Rebotes (RPG)"]) * 100),
        min(100, (float(player_b.get("apg", 0)) / benchmarks["Asistencias (APG)"]) * 100),
        min(100, (float(player_b.get("mpg", 0)) / benchmarks["Minutos (MPG)"]) * 100),
        min(100, (float(player_b.get("usage_pct", 0)) / benchmarks["% Uso (USG)"]) * 100),
        min(100, (float(player_b.get("true_shooting_pct", 50.0)) / benchmarks["True Shooting (TS%)"]) * 100),
    ]
    vals_b.append(vals_b[0])
    
    cat_closed = categories + [categories[0]]
    
    fig = go.Figure()
    
    dorsal_a = _format_jersey_num(player_a.get("jersey"))
    dorsal_b = _format_jersey_num(player_b.get("jersey"))
    
    name_a = f"{player_a['name']} ({dorsal_a} · {team_a_name})"
    name_b = f"{player_b['name']} ({dorsal_b} · {team_b_name})"
    
    fig.add_trace(go.Scatterpolar(
        r=vals_a,
        theta=cat_closed,
        fill="toself",
        name=name_a,
        line_color=color_a,
        fillcolor=_hex_to_rgba(color_a, 0.25)
    ))
    
    fig.add_trace(go.Scatterpolar(
        r=vals_b,
        theta=cat_closed,
        fill="toself",
        name=name_b,
        line_color=color_b,
        fillcolor=_hex_to_rgba(color_b, 0.25)
    ))
    
    fig.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 100], showticklabels=False, linecolor="rgba(148, 163, 184, 0.2)"),
            angularaxis=dict(tickfont=dict(size=11, color="#E2E8F0")),
            bgcolor="rgba(0,0,0,0)"
        ),
        title=f"<b>Comparativa Directa: {player_a['position']}s Rivales</b>",
        title_font_size=13,
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=-0.25, xanchor="center", x=0.5, font=dict(color="#E2E8F0")),
        height=380,
        margin=dict(l=40, r=40, t=50, b=40),
        paper_bgcolor="rgba(0,0,0,0)"
    )
    return fig
