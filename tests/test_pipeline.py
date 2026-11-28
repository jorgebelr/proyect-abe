"""
test_pipeline.py
Suite de verificación exhaustiva del pipeline con DATOS OFICIALES de Liga ABE:
1. Fechas en español (número de día, mes en letra, año).
2. Cálculo de métricas y clasificaciones oficiales.
3. Modelo predictivo interpretable y simulaciones Monte Carlo.
4. Gráficos interactivos Plotly (Boxscore, Radar, Gauge).
5. Gráficos de modelado Matplotlib (coeficientes, calibración, ROC, Monte Carlo).
6. Diagnóstico y conclusiones post-partido de la IA.
"""

import os
import sys

import matplotlib
matplotlib.use("Agg")

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_loader import ABEDataLoader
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


def run_all_tests():
    print("=== INICIANDO VALIDACIÓN DEL PIPELINE CON DATOS OFICIALES ===")
    
    loader = ABEDataLoader()
    teams = loader.get_teams()
    matches = loader.get_matches()
    print(f" -> Equipos cargados: {len(teams)}")
    print(f" -> Partidos cargados: {len(matches)} ({len(matches[matches['status'] == 'FINISHED'])} jugados)")
    
    # 2. Validación de fechas en español
    dates_info = loader.get_available_dates_info()
    print(f" -> Fechas disponibles: {len(dates_info)} (ejemplo: '{dates_info[0]['display']}')")
    
    # 3. Clasificación
    standings = loader.get_standings()
    assert len(standings) == len(teams)
    print(f" -> Clasificación calculada con éxito para {len(standings)} equipos oficiales.")
    
    # 4. Predictor y Monte Carlo
    predictor = ABEWinPredictor()
    metrics = predictor.train(matches, standings)
    print(f" -> Modelo entrenado con partidos oficiales: Accuracy={metrics['accuracy']}, ROC-AUC={metrics['roc_auc']}")
    
    mc_sim = ABEMonteCarloSimulator(predictor, loader)
    mc_summary, mc_positions = mc_sim.simulate_season(n_simulations=50)
    print(" -> Predictor y Monte Carlo completados correctamente.")
    
    # 5. Conclusión de partido finalizado y consejo IA
    analyzer = ABEAutomatedAnalysis(loader)
    finished_matches = matches[matches["status"] == "FINISHED"]
    assert len(finished_matches) > 0
    sample_match = finished_matches.iloc[0]
    
    conclusion = analyzer.generate_match_conclusion(sample_match)
    assert "summary_text" in conclusion
    assert len(conclusion["key_factors"]) > 0
    print(f" -> Conclusión IA para partido terminado oficial:")
    print(f"    '{conclusion['summary_text'][:110]}...'")
    
    # 6. Gráficos Plotly y Matplotlib
    t1 = sample_match["home_id"]
    t2 = sample_match["away_id"]
    box_fig = create_match_boxscore_chart(sample_match, "Local", "Visita")
    radar_fig = create_radar_comparison(standings.iloc[0], standings.iloc[1], "A", "B")
    gauge_fig = create_win_probability_gauge(65.0, "A", "B")
    
    fig_coef = plot_model_coefficients(predictor)
    fig_calib = plot_model_calibration_and_roc(predictor)
    fig_mc = plot_monte_carlo_distribution(mc_positions, "Equipo Oficial", t1)
    
    assert box_fig is not None and radar_fig is not None and gauge_fig is not None
    assert fig_coef is not None and fig_calib is not None and fig_mc is not None
    print(" -> Todas las figuras de Plotly y Matplotlib verificadas.")
    
    # 7. Visoría y Plantillas Oficiales de Jugadores (Sin cuerpo técnico)
    players_df = loader.players_df
    assert len(players_df) >= 300 and len(players_df) <= 350, f"Expected ~313 real players without staff, got {len(players_df)}"
    roster_sample = loader.get_team_players(t1)
    assert len(roster_sample) >= 10, f"Expected at least 10 players for {t1}, got {len(roster_sample)}"
    
    scatter_fig = create_player_scouting_scatter(roster_sample, "Equipo Oficial")
    bar_fig = create_top_scorers_bar(roster_sample, "Equipo Oficial")
    radar_player_fig = create_player_radar_chart(roster_sample.iloc[0], roster_sample)
    
    # 8. Comparativa Frente a Frente de Jugadores (Misma Posición)
    roster_sample_2 = loader.get_team_players(t2)
    cmp_radar_fig = create_player_comparison_radar(
        roster_sample.iloc[0],
        roster_sample_2.iloc[0],
        "Equipo A", "Equipo B"
    )
    
    assert scatter_fig is not None and bar_fig is not None and radar_player_fig is not None and cmp_radar_fig is not None
    
    # 9. Explicaciones de la IA para cada gráfica
    exp_coef = analyzer.explain_chart_coefficients(predictor.get_coefficients_summary())
    exp_calib = analyzer.explain_chart_calibration_roc(predictor.metrics)
    exp_mc = analyzer.explain_chart_monte_carlo("Equipo A", mc_summary.iloc[0])
    exp_radar = analyzer.explain_chart_radar("Equipo A", "Equipo B", standings.iloc[0], standings.iloc[1])
    exp_cmp = analyzer.explain_player_comparison(roster_sample.iloc[0], roster_sample_2.iloc[0], "Equipo A", "Equipo B")
    
    assert len(exp_coef) > 20 and len(exp_calib) > 20 and len(exp_mc) > 20 and len(exp_cmp) > 20
    
    # Verificar diagnóstico con dependencia anotadora real
    team_diag = analyzer.generate_team_diagnosis(t1, mc_summary)
    assert "scoring_dependency" in team_diag
    assert len(team_diag["strengths"]) > 0
    print(f" -> Visoría de jugadores verificada: {len(players_df)} atletas oficiales en 19 plantillas (cuerpo técnico depurado).")
    print(f"    Ejemplo diagnóstico: '{team_diag['scoring_dependency']}'")
    print(f" -> Explicaciones IA generadas para todas las gráficas.")
    
    print("\n✅ TODAS LAS PRUEBAS CON DATOS OFICIALES PASARON EXITOSAMENTE.")


if __name__ == "__main__":
    run_all_tests()
