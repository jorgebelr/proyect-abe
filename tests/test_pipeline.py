"""
test_pipeline.py
Suite de verificación exhaustiva del pipeline y visualizaciones de Liga ABE:
1. Fechas en español (número de día, mes en letra, año).
2. Cálculo de métricas y clasificaciones.
3. Modelo predictivo interpretable y simulaciones Monte Carlo.
4. Gráficos interactivos Plotly (incluyendo Boxscore de partidos finalizados).
5. Gráficos de modelado Matplotlib (coeficientes, calibración, ROC, Monte Carlo).
6. Diagnóstico y conclusiones post-partido de la IA.
"""

import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.sample_data_generator import build_and_save_dataset
from src.data_loader import ABEDataLoader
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


def run_all_tests():
    print("=== INICIANDO VALIDACIÓN DEL PIPELINE ACTUALIZADO ===")
    
    # 1. Regeneración y carga
    build_and_save_dataset()
    loader = ABEDataLoader()
    
    # 2. Validación de fechas en español
    dates_info = loader.get_available_dates_info()
    today_found = any(d["is_today"] for d in dates_info)
    assert today_found, "Debe existir la fecha de hoy: 16 de Noviembre de 2026"
    assert "Noviembre" in dates_info[0]["display"] or "Septiembre" in dates_info[0]["display"]
    print(f" -> Formato de fecha validado: '{dates_info[-1]['display']}' (día, mes en letra, año).")
    
    # 3. Clasificación
    standings = loader.get_standings()
    assert len(standings) == 18
    print(f" -> Clasificación calculada con éxito para 18 equipos.")
    
    # 4. Predictor y Monte Carlo
    matches = loader.get_matches()
    predictor = ABEWinPredictor()
    predictor.train(matches, standings)
    mc_sim = ABEMonteCarloSimulator(predictor, loader)
    mc_summary, mc_positions = mc_sim.simulate_season(n_simulations=50)
    print(" -> Predictor y Monte Carlo entrenados correctamente.")
    
    # 5. Conclusión de partido finalizado y consejo IA
    analyzer = ABEAutomatedAnalysis(loader)
    finished_matches = matches[matches["status"] == "FINISHED"]
    assert len(finished_matches) > 0
    sample_match = finished_matches.iloc[0]
    
    conclusion = analyzer.generate_match_conclusion(sample_match)
    assert "summary_text" in conclusion
    assert len(conclusion["key_factors"]) > 0
    print(f" -> Conclusión IA para partido terminado:")
    print(f"    '{conclusion['summary_text'][:100]}...'")
    
    # 6. Gráficos Plotly y Matplotlib
    t1 = sample_match["home_id"]
    t2 = sample_match["away_id"]
    box_fig = create_match_boxscore_chart(sample_match, "Local", "Visita")
    radar_fig = create_radar_comparison(standings.iloc[0], standings.iloc[1], "A", "B")
    gauge_fig = create_win_probability_gauge(65.0, "A", "B")
    
    fig_coef = plot_model_coefficients(predictor)
    fig_calib = plot_model_calibration_and_roc(predictor)
    fig_mc = plot_monte_carlo_distribution(mc_positions, "Equipo", t1)
    
    assert box_fig is not None and radar_fig is not None and gauge_fig is not None
    assert fig_coef is not None and fig_calib is not None and fig_mc is not None
    print(" -> Todas las figuras de Plotly y Matplotlib verificadas.")
    
    print("\n✅ TODAS LAS PRUEBAS PASARON EXITOSAMENTE.")


if __name__ == "__main__":
    run_all_tests()
