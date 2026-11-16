"""
plotly_charts.py
Visualizaciones interactivas construidas con Plotly para análisis de partidos,
comparación táctica directa (Head-to-Head), radar de fortalezas, termómetro de probabilidad
y cuadrantes de eficiencia de la Liga ABE.
"""

import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np


def create_radar_comparison(team_a_stats, team_b_stats, team_a_name, team_b_name, color_a="#002B49", color_b="#D32F2F"):
    """
    Crea un gráfico de radar interactivo comparando las 5 dimensiones clave
    entre los dos equipos enfrentados.
    """
    categories = [
        "Eficiencia Ofensiva",
        "Seguridad Defensiva",
        "% Victorias",
        "Efic. Tiro (eFG%)",
        "Cuidado Balón (1/TOV)",
        "Net Rating Relativo"
    ]
    
    # Normalización min-max referencial (0 a 100)
    # Off Rating: 90 a 120 -> 0 a 100
    a_off = np.clip((team_a_stats["Off_Rating"] - 90) / 30.0 * 100, 10, 100)
    b_off = np.clip((team_b_stats["Off_Rating"] - 90) / 30.0 * 100, 10, 100)
    
    # Def Rating: menor es mejor (85 es excelente = 100, 115 es deficiente = 0)
    a_def = np.clip((115 - team_a_stats["Def_Rating"]) / 30.0 * 100, 10, 100)
    b_def = np.clip((115 - team_b_stats["Def_Rating"]) / 30.0 * 100, 10, 100)
    
    # Win PCT: 0 a 1 -> 0 a 100
    a_pct = team_a_stats["PCT"] * 100
    b_pct = team_b_stats["PCT"] * 100
    
    # eFG%: 0.40 a 0.60 -> 0 a 100
    a_efg = np.clip((team_a_stats["eFG_Pct"] - 0.40) / 0.20 * 100, 10, 100)
    b_efg = np.clip((team_b_stats["eFG_Pct"] - 0.40) / 0.20 * 100, 10, 100)
    
    # Cuidado de balón (menos pérdidas es mejor, 22 es 0, 8 es 100)
    a_tov = np.clip((22 - team_a_stats["TOV_PG"]) / 14.0 * 100, 10, 100)
    b_tov = np.clip((22 - team_b_stats["TOV_PG"]) / 14.0 * 100, 10, 100)
    
    # Net Rating: -15 a +15 -> 0 a 100
    a_net = np.clip((team_a_stats["Net_Rating"] + 15) / 30.0 * 100, 10, 100)
    b_net = np.clip((team_b_stats["Net_Rating"] + 15) / 30.0 * 100, 10, 100)
    
    values_a = [a_off, a_def, a_pct, a_efg, a_tov, a_net]
    values_b = [b_off, b_def, b_pct, b_efg, b_tov, b_net]
    
    # Cerrar el polígono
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
                linecolor="rgba(150,150,150,0.3)",
                gridcolor="rgba(150,150,150,0.2)"
            ),
            angularaxis=dict(
                tickfont=dict(size=11, family="sans-serif"),
                rotation=90,
                direction="clockwise"
            )
        ),
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=-0.15, xanchor="center", x=0.5),
        margin=dict(l=30, r=30, t=30, b=30),
        height=380,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)"
    )
    return fig


def create_win_probability_gauge(prob_home_pct, home_name, away_name, color_home="#002B49", color_away="#D32F2F"):
    """
    Termómetro de probabilidad de victoria estilizado.
    """
    prob_away_pct = round(100.0 - prob_home_pct, 1)
    
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=prob_home_pct,
        number={"suffix": "%", "font": {"size": 34, "color": "#1E293B"}},
        title={
            "text": f"<b>Probabilidad de Victoria Local</b><br><span style='font-size:0.85em;color:#64748B;'>{home_name} vs {away_name}</span>",
            "font": {"size": 15}
        },
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#94A3B8"},
            "bar": {"color": color_home, "thickness": 0.3},
            "bgcolor": "#F1F5F9",
            "borderwidth": 1,
            "bordercolor": "#CBD5E1",
            "steps": [
                {"range": [0, 40], "color": "rgba(239, 68, 68, 0.15)"},
                {"range": [40, 60], "color": "rgba(234, 179, 8, 0.15)"},
                {"range": [60, 100], "color": "rgba(34, 197, 94, 0.15)"}
            ],
            "threshold": {
                "line": {"color": "#0F172A", "width": 3},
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


def create_rolling_performance_chart(history_a, history_b, name_a, name_b, color_a="#002B49", color_b="#D32F2F"):
    """
    Gráfico interactivo de evolución temporal: Diferencial móvil de 5 partidos.
    """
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
        
    # Línea neutral en 0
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
        plot_bgcolor="rgba(248, 250, 252, 0.8)"
    )
    return fig


def create_league_efficiency_quadrant(standings_df, highlight_a_id=None, highlight_b_id=None):
    """
    Cuadrante de Eficiencia de la Liga ABE:
    Eje X: Offensive Rating (puntos anotados por 100 posesiones)
    Eje Y: Defensive Rating (puntos recibidos por 100 posesiones - invertido para que arriba sea mejor)
    """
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
            "Equipo Local": "#002B49",
            "Equipo Visitante": "#D32F2F",
            "Otros Equipos": "#94A3B8"
        },
        size="Marker_Size",
        hover_data=["team_name", "W", "L", "Net_Rating"],
        title="<b>Cuadrante de Eficiencia: Ritmo Ofensivo vs Defensivo</b>"
    )
    
    # Invertir eje Y porque menos puntos recibidos es mejor defensa
    fig.update_yaxes(autorange="reversed")
    
    # Líneas medias de la liga
    fig.add_vline(x=avg_off, line_dash="dash", line_color="#CBD5E1")
    fig.add_hline(y=avg_def, line_dash="dash", line_color="#CBD5E1")
    
    fig.update_traces(
        textposition="top center",
        textfont_size=10
    )
    
    fig.update_layout(
        xaxis_title="Eficiencia Ofensiva (Pts / 100 pos)",
        yaxis_title="Eficiencia Defensiva (Pts permitidos / 100 pos - Arriba es mejor)",
        height=380,
        margin=dict(l=40, r=20, t=50, b=40),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(248, 250, 252, 0.8)",
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=-0.25, xanchor="center", x=0.5)
    )
    return fig


def _hex_to_rgb(hex_code, alpha=1.0):
    hex_code = hex_code.lstrip("#")
    if len(hex_code) == 6:
        r, g, b = tuple(int(hex_code[i:i+2], 16) for i in (0, 2, 4))
    else:
        r, g, b = (50, 50, 50)
    return f"({r}, {g}, {b}, {alpha})"
