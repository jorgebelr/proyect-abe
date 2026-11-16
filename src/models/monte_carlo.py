"""
monte_carlo.py
Simulador estocástico Monte Carlo de la temporada restante de Liga ABE.
Simula miles de escenarios de los partidos pendientes usando las probabilidades
calculadas por el modelo predictivo, generando distribuciones probabilísticas
de posición final, probabilidad de clasificación al 'Ocho Grandes' y riesgo de descenso.
"""

import numpy as np
import pandas as pd


class ABEMonteCarloSimulator:
    def __init__(self, predictor, data_loader):
        self.predictor = predictor
        self.loader = data_loader
        
    def simulate_season(self, n_simulations=500, random_seed=42):
        """
        Ejecuta N simulaciones del resto de la temporada.
        Retorna un DataFrame con métricas consolidadas por equipo
        y la matriz completa de posiciones para visualizaciones en histograma/KDE.
        """
        np.random.seed(random_seed)
        
        matches_df = self.loader.get_matches()
        standings_df = self.loader.get_standings()
        
        scheduled_matches = matches_df[matches_df["status"] == "SCHEDULED"].copy()
        teams_df = self.loader.get_teams()
        team_ids = teams_df["id"].tolist()
        
        # Precomputar probabilidades de victoria de cada partido pendiente
        match_probs = []
        for _, match in scheduled_matches.iterrows():
            pred = self.predictor.predict_matchup(match["home_id"], match["away_id"], standings_df)
            match_probs.append({
                "match_id": match["match_id"],
                "home_id": match["home_id"],
                "away_id": match["away_id"],
                "p_home": pred["home_win_prob"]
            })
            
        # Victorias y derrotas actuales
        current_w = dict(zip(standings_df["team_id"], standings_df["W"]))
        current_l = dict(zip(standings_df["team_id"], standings_df["L"]))
        current_diff = dict(zip(standings_df["team_id"], standings_df["DIFF"]))
        
        # Matriz de posiciones finales: filas = equipos, columnas = número de simulación
        team_positions = {tid: np.zeros(n_simulations, dtype=int) for tid in team_ids}
        team_final_wins = {tid: np.zeros(n_simulations, dtype=int) for tid in team_ids}
        
        num_matches = len(match_probs)
        if num_matches == 0:
            # Si no hay partidos pendientes, retornar posición actual
            current_pos = dict(zip(standings_df["team_id"], standings_df["Pos"]))
            summary = []
            for tid in team_ids:
                pos = current_pos[tid]
                summary.append({
                    "team_id": tid,
                    "team_name": teams_df.loc[teams_df["id"] == tid, "name"].values[0],
                    "mean_pos": float(pos),
                    "median_pos": int(pos),
                    "ci_low_pos": int(pos),
                    "ci_high_pos": int(pos),
                    "playoff_prob": 1.0 if pos <= 8 else 0.0,
                    "relegation_prob": 1.0 if pos >= 17 else 0.0,
                    "safe_prob": 1.0 if (8 < pos < 17) else 0.0,
                    "expected_wins": float(current_w[tid])
                })
            return pd.DataFrame(summary), {tid: np.full(n_simulations, current_pos[tid]) for tid in team_ids}
            
        p_homes = np.array([m["p_home"] for m in match_probs])
        home_ids = [m["home_id"] for m in match_probs]
        away_ids = [m["away_id"] for m in match_probs]
        
        for sim_idx in range(n_simulations):
            # Tiradas aleatorias para todos los partidos pendientes de una vez
            random_draws = np.random.rand(num_matches)
            home_wins = random_draws < p_homes
            
            sim_w = current_w.copy()
            sim_diff = current_diff.copy()
            
            for is_hw, h_id, a_id in zip(home_wins, home_ids, away_ids):
                # Margen simulado simple
                margin = int(np.random.normal(8, 5))
                margin = max(1, margin)
                
                if is_hw:
                    sim_w[h_id] += 1
                    sim_diff[h_id] += margin
                    sim_diff[a_id] -= margin
                else:
                    sim_w[a_id] += 1
                    sim_diff[a_id] += margin
                    sim_diff[h_id] -= margin
                    
            # Determinar orden final de la temporada en esta simulación
            # Criterio: victorias descendente, luego diferencial descendente
            ranked = sorted(
                team_ids,
                key=lambda tid: (sim_w[tid], sim_diff[tid], np.random.rand()),
                reverse=True
            )
            
            for rank_0, tid in enumerate(ranked):
                pos = rank_0 + 1
                team_positions[tid][sim_idx] = pos
                team_final_wins[tid][sim_idx] = sim_w[tid]
                
        # Construir resumen estadístico
        summary_rows = []
        name_map = dict(zip(teams_df["id"], teams_df["name"]))
        color_map = dict(zip(teams_df["id"], teams_df["primary_color"]))
        
        num_total_teams = len(team_ids)
        relegation_cutoff = num_total_teams - 1  # Últimos 2 puestos descienden
        
        for tid in team_ids:
            pos_arr = team_positions[tid]
            wins_arr = team_final_wins[tid]
            
            playoff_count = np.sum(pos_arr <= 8)
            relegation_count = np.sum(pos_arr >= relegation_cutoff)
            
            p_playoff = round(float(playoff_count / n_simulations) * 100, 1)
            p_relegation = round(float(relegation_count / n_simulations) * 100, 1)
            p_safe = round(100.0 - p_playoff - p_relegation, 1)
            
            summary_rows.append({
                "team_id": tid,
                "team_name": name_map.get(tid, tid),
                "primary_color": color_map.get(tid, "#333333"),
                "mean_pos": round(float(np.mean(pos_arr)), 1),
                "median_pos": int(np.median(pos_arr)),
                "ci_low_pos": int(np.percentile(pos_arr, 5)),
                "ci_high_pos": int(np.percentile(pos_arr, 95)),
                "expected_wins": round(float(np.mean(wins_arr)), 1),
                "playoff_prob": p_playoff,
                "relegation_prob": p_relegation,
                "safe_prob": p_safe
            })
            
        summary_df = pd.DataFrame(summary_rows).sort_values("mean_pos").reset_index(drop=True)
        summary_df["Rank_Proyectado"] = summary_df.index + 1
        
        return summary_df, team_positions
