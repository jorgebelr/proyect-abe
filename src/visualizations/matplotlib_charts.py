"""
matplotlib_charts.py
Visualizaciones estáticas de alta calidad generadas con Matplotlib y Seaborn
para exponer los resultados, diagnósticos y validación de los modelos predictivos:
1. Coeficientes e importancia de variables del modelo interpretable (Odds Ratios).
2. Curva de calibración probabilística (Reliability Diagram) y Curva ROC.
3. Distribución estocástica de posiciones finales de la simulación Monte Carlo
   (con demarcación de 'Ocho Grandes' y Zona de Descenso).
"""

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_curve, auc

# Configuración de estilo sobrio y profesional para publicación académica (optimizado para modo oscuro y claro)
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "figure.facecolor": "#1E293B",
    "axes.facecolor": "#0F172A",
    "text.color": "#F8FAFC",
    "axes.labelcolor": "#E2E8F0",
    "xtick.color": "#94A3B8",
    "ytick.color": "#94A3B8",
    "axes.edgecolor": "#334155",
    "grid.color": "#334155",
    "grid.linestyle": "--",
    "grid.alpha": 0.5
})


def plot_model_coefficients(predictor):
    """
    Exhibe los coeficientes estandarizados de la Regresión Logística (Log-Odds)
    y su equivalente en Odds Ratio (e^β).
    Permite interpretar directamente qué variables explican la victoria.
    """
    summary_df = predictor.get_coefficients_summary()
    if summary_df.empty:
        fig, ax = plt.subplots(figsize=(7, 4), facecolor="#1E293B")
        ax.set_facecolor("#0F172A")
        ax.text(0.5, 0.5, "Modelo no entrenado", ha="center", va="center", color="#F8FAFC")
        return fig
        
    summary_df = summary_df.sort_values(by="Coeficiente (Log-Odds)", ascending=True)
    
    fig, ax = plt.subplots(figsize=(8.5, 4.2), dpi=120, facecolor="#1E293B")
    ax.set_facecolor("#0F172A")
    
    y_pos = np.arange(len(summary_df))
    coefs = summary_df["Coeficiente (Log-Odds)"].values
    odds = summary_df["Odds Ratio (e^β)"].values
    labels = summary_df["Variable"].values
    
    colors = ["#3B82F6" if c >= 0 else "#EF4444" for c in coefs]
    
    bars = ax.barh(y_pos, coefs, color=colors, alpha=0.9, height=0.55, edgecolor="none")
    
    # Línea vertical neutra en 0
    ax.axvline(0, color="#94A3B8", linestyle="-", linewidth=1.2, alpha=0.8)
    
    # Etiquetas con los valores de Odds Ratio
    for idx, (bar, odd, coef) in enumerate(zip(bars, odds, coefs)):
        x_offset = 0.03 if coef >= 0 else -0.03
        ha = "left" if coef >= 0 else "right"
        ax.text(
            bar.get_width() + x_offset,
            bar.get_y() + bar.get_height() / 2,
            f"OR: {odd:.2f} (β={coef:+.2f})",
            va="center",
            ha=ha,
            fontsize=8.5,
            fontweight="bold",
            color="#F8FAFC"
        )
        
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontweight="medium", color="#E2E8F0")
    ax.set_xlabel("Impacto en Log-Odds de Victoria Local (Estandarizado)", fontweight="bold", color="#E2E8F0")
    ax.set_title("Explicabilidad del Modelo: Coeficientes e Impacto de Factores (Odds Ratio)", pad=12, fontweight="bold", color="#F8FAFC")
    
    # Leyenda indicativa
    max_c = max(abs(coefs.min()), abs(coefs.max()))
    ax.set_xlim(-max_c * 1.35, max_c * 1.35)
    
    plt.tight_layout()
    return fig


def plot_model_calibration_and_roc(predictor):
    """
    Genera dos paneles diagnósticos para evaluar la calidad predictiva:
    1. Curva de Calibración (Reliability Diagram) para contrastar probabilidad predicha vs empírica.
    2. Curva ROC con valor AUC para verificar la capacidad discriminante.
    """
    if not predictor.is_trained:
        fig, ax = plt.subplots(figsize=(8, 4), facecolor="#1E293B")
        ax.set_facecolor("#0F172A")
        ax.text(0.5, 0.5, "Modelo no entrenado", ha="center", va="center", color="#F8FAFC")
        return fig
        
    y_true = predictor.last_y
    y_prob = predictor.last_y_prob
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2), dpi=120, facecolor="#1E293B")
    ax1.set_facecolor("#0F172A")
    ax2.set_facecolor("#0F172A")
    
    # Panel 1: Curva de Calibración
    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=6, strategy="quantile")
    
    ax1.plot([0, 1], [0, 1], linestyle="--", color="#64748B", label="Perfectamente calibrado")
    ax1.plot(prob_pred, prob_true, marker="o", color="#3B82F6", linewidth=2.2, markersize=6, label="Regresión Logística ABE")
    
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1)
    ax1.set_xlabel("Probabilidad Predicha de Victoria", fontweight="bold", color="#E2E8F0")
    ax1.set_ylabel("Frecuencia Observada (Real)", fontweight="bold", color="#E2E8F0")
    ax1.set_title(f"Curva de Calibración (Brier Score: {predictor.metrics.get('brier_score', 0):.3f})", pad=10, fontweight="bold", color="#F8FAFC")
    leg1 = ax1.legend(loc="upper left", frameon=True, fontsize=8.5, facecolor="#1E293B", edgecolor="#334155")
    for text in leg1.get_texts():
        text.set_color("#F8FAFC")
    
    # Panel 2: Curva ROC
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)
    
    ax2.plot([0, 1], [0, 1], linestyle="--", color="#64748B", label="Azar (AUC = 0.50)")
    ax2.plot(fpr, tpr, color="#10B981", linewidth=2.2, label=f"Modelo ABE (AUC = {roc_auc:.3f})")
    ax2.fill_between(fpr, tpr, alpha=0.18, color="#10B981")
    
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1)
    ax2.set_xlabel("Tasa de Falsos Positivos (1 - Especificidad)", fontweight="bold", color="#E2E8F0")
    ax2.set_ylabel("Tasa de Verdaderos Positivos (Sensibilidad)", fontweight="bold", color="#E2E8F0")
    ax2.set_title(f"Curva ROC (Exactitud: {predictor.metrics.get('accuracy', 0)*100:.1f}%)", pad=10, fontweight="bold", color="#F8FAFC")
    leg2 = ax2.legend(loc="lower right", frameon=True, fontsize=8.5, facecolor="#1E293B", edgecolor="#334155")
    for text in leg2.get_texts():
        text.set_color("#F8FAFC")
    
    plt.tight_layout()
    return fig


def plot_monte_carlo_distribution(sim_positions, team_name, team_id, primary_color="#2563EB"):
    """
    Histograma de frecuencias y distribución probabilística de la posición final estimada
    del equipo seleccionado tras N simulaciones de temporada.
    Demarca con franjas de color los umbrales críticos de la Liga ABE:
    - Puestos 1 a 8: 'Ocho Grandes' (Playoffs / Campeonato Nacional).
    - Puestos 9 a 16: Permanencia asegurada en División I.
    - Puestos 17 y 18: Zona de Descenso a División II.
    """
    positions = sim_positions.get(team_id, None)
    if positions is None or len(positions) == 0:
        fig, ax = plt.subplots(figsize=(8, 4), facecolor="#1E293B")
        ax.set_facecolor("#0F172A")
        ax.text(0.5, 0.5, "Sin datos de simulación", ha="center", va="center", color="#F8FAFC")
        return fig
        
    fig, ax = plt.subplots(figsize=(9, 4.4), dpi=120, facecolor="#1E293B")
    ax.set_facecolor("#0F172A")
    
    num_teams = len(sim_positions) if sim_positions else 19
    relegation_cutoff = num_teams - 1

    # Zonas de la Liga ABE
    # Ocho Grandes: [0.5, 8.5]
    ax.axvspan(0.5, 8.5, color="#10B981", alpha=0.18, label="Clasificación 'Ocho Grandes' (1º - 8º)")
    # Permanencia
    ax.axvspan(8.5, relegation_cutoff - 0.5, color="#F59E0B", alpha=0.15, label=f"Permanencia División I (9º - {relegation_cutoff-1}º)")
    # Descenso
    ax.axvspan(relegation_cutoff - 0.5, num_teams + 0.5, color="#EF4444", alpha=0.22, label=f"Zona de Descenso a Div. II ({relegation_cutoff}º - {num_teams}º)")
    
    # Conteo por posición (1 a num_teams)
    bins = np.arange(0.5, num_teams + 1.5, 1)
    counts, edges, patches = ax.hist(
        positions,
        bins=bins,
        color=primary_color if primary_color.startswith("#") else "#3B82F6",
        alpha=0.85,
        rwidth=0.8,
        edgecolor="#334155",
        density=True
    )
    
    # Estadísticas clave
    mean_val = np.mean(positions)
    median_val = np.median(positions)
    p05 = np.percentile(positions, 5)
    p95 = np.percentile(positions, 95)
    
    # Línea de media esperada
    ax.axvline(mean_val, color="#F8FAFC", linestyle="-", linewidth=2.0, label=f"Media Esperada: {mean_val:.1f}º")
    ax.axvline(p05, color="#94A3B8", linestyle=":", linewidth=1.5)
    ax.axvline(p95, color="#94A3B8", linestyle=":", linewidth=1.5, label=f"Intervalo 90% [{p05:.0f}º, {p95:.0f}º]")
    
    ax.set_xlim(0.5, num_teams + 0.5)
    ax.set_xticks(range(1, num_teams + 1))
    ax.set_xlabel("Posición Final en Tabla Regular", fontweight="bold", color="#E2E8F0")
    ax.set_ylabel("Densidad de Probabilidad", fontweight="bold", color="#E2E8F0")
    ax.set_title(f"Distribución Monte Carlo de Posición Final: {team_name} (N={len(positions)} simulaciones)", pad=12, fontweight="bold", color="#F8FAFC")
    
    leg = ax.legend(loc="upper right", frameon=True, fontsize=8.5, facecolor="#1E293B", edgecolor="#334155")
    for text in leg.get_texts():
        text.set_color("#F8FAFC")
    
    plt.tight_layout()
    return fig
