"""
test_pipeline.py
Script de prueba para verificar que el pipeline completo funciona sin errores:
1. Generación y carga de datos.
2. Cálculo de clasificaciones y métricas avanzadas.
3. Entrenamiento y predicción del modelo estadístico interpretable.
4. Generación de simulaciones Monte Carlo.
5. Construcción de gráficos Plotly y Matplotlib.
6. Generación de bloques de análisis automatizado.
"""

import os
import sys

# Agregar ruta raíz al path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.sample_data_generator import build_and_save_dataset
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


def run_all_tests():
    print("=== INICIANDO PRUEBAS DEL PIPELINE LIGA ABE ===")
    
    # 1. Generación de dataset
    print("[1/6] Generando y guardando dataset de la temporada...")
    build_and_save_dataset()
    
    # 2. Carga y métricas
    print("[2/6] Verificando ABEDataLoader y cálculo de clasificaciones...")
    loader = ABEDataLoader()
    standings = loader.get_standings()
    assert len(standings) == 18, f"Esperados 18 equipos, encontrados {len(standings)}"
    assert "Off_Rating" in standings.columns
    assert "Def_Rating" in standings.columns
    assert "Net_Rating" in standings.columns
    print(f" -> Tabla calculada correctamente: {len(standings)} equipos.")
    
    # 3. Predictor
    print("[3/6] Entrenando modelo de predicción interpretable...")
    matches = loader.get_matches()
    predictor = ABEWinPredictor()
    metrics = predictor.train(matches, standings)
    print(f" -> Modelo entrenado: Accuracy={metrics['accuracy']}, ROC-AUC={metrics['roc_auc']}")
    
    team_a_id = standings.iloc[0]["team_id"]
    team_b_id = standings.iloc[1]["team_id"]
    pred = predictor.predict_matchup(team_a_id, team_b_id, standings)
    print(f" -> Predicción {team_a_id} vs {team_b_id}: {pred['home_prob_pct']}% victoria local.")
    
    # 4. Simulador Monte Carlo
    print("[4/6] Ejecutando simulación Monte Carlo (50 simulaciones para test rápido)...")
    sim = ABEMonteCarloSimulator(predictor, loader)
    mc_summary, mc_positions = sim.simulate_season(n_simulations=50)
    assert len(mc_summary) == 18
    print(f" -> Monte Carlo completado con éxito para los 18 equipos.")
    
    # 5. Visualizaciones Plotly y Matplotlib
    print("[5/6] Generando figuras Plotly y Matplotlib...")
    # Plotly
    gauge = create_win_probability_gauge(pred["home_prob_pct"], "Equipo A", "Equipo B")
    radar = create_radar_comparison(standings.iloc[0], standings.iloc[1], "Equipo A", "Equipo B")
    roll = create_rolling_performance_chart(loader.get_team_history(team_a_id), loader.get_team_history(team_b_id), "A", "B")
    quad = create_league_efficiency_quadrant(standings, team_a_id, team_b_id)
    assert gauge is not None and radar is not None and roll is not None and quad is not None
    
    # Matplotlib
    fig_coef = plot_model_coefficients(predictor)
    fig_calib = plot_model_calibration_and_roc(predictor)
    fig_mc = plot_monte_carlo_distribution(mc_positions, "Equipo A", team_a_id)
    assert fig_coef is not None and fig_calib is not None and fig_mc is not None
    print(" -> Todas las figuras de Plotly y Matplotlib se generaron sin errores.")
    
    # 6. Análisis Automatizado
    print("[6/6] Verificando generador de análisis automático...")
    analyzer = ABEAutomatedAnalysis(loader)
    diag = analyzer.generate_team_diagnosis(team_a_id, mc_summary)
    match_diag = analyzer.generate_matchup_preview(team_a_id, team_b_id, pred)
    assert len(diag["strengths"]) > 0
    assert len(match_diag["key_factors"]) > 0
    print(f" -> Diagnóstico automático generado:")
    print(f"    '{diag['summary_text'][:90]}...'")
    
    print("\n✅ TODAS LAS PRUEBAS PASARON EXITOSAMENTE.")


if __name__ == "__main__":
    run_all_tests()
