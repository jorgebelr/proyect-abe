"""
data_loader.py
Gestión, carga y enriquecimiento de datos de la Liga ABE (División I).
Calcula clasificaciones, métricas avanzadas (Off/Def Rating, Pace, Four Factors),
rachas y desgloses de rendimiento local/visitante.
"""

import os
import pandas as pd
import numpy as np


class ABEDataLoader:
    def __init__(self, data_dir=None):
        if data_dir is None:
            project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            data_dir = os.path.join(project_root, "data", "processed")
        
        self.data_dir = data_dir
        self.teams_path = os.path.join(data_dir, "teams.csv")
        self.matches_path = os.path.join(data_dir, "matches.csv")
        self.players_path = os.path.join(data_dir, "players.csv")
        
        # Si no existen, generarlos con el generador
        if not os.path.exists(self.matches_path):
            from data.sample_data_generator import build_and_save_dataset
            build_and_save_dataset()
            
        self.teams_df = pd.read_csv(self.teams_path)
        self.matches_df = pd.read_csv(self.matches_path)
        self.players_df = pd.read_csv(self.players_path)
        
        # Normalizar tipos
        self.matches_df["date"] = pd.to_datetime(self.matches_df["date"])
        
    def get_teams(self):
        """Retorna el DataFrame de equipos."""
        return self.teams_df.copy()

    def get_team_by_id(self, team_id):
        """Retorna la información básica de un equipo."""
        team = self.teams_df[self.teams_df["id"] == team_id]
        if not team.empty:
            return team.iloc[0].to_dict()
        return None

    def get_matches(self, status=None):
        """Retorna los partidos, opcionalmente filtrados por status."""
        df = self.matches_df.copy()
        if status:
            df = df[df["status"] == status]
        return df

    def get_available_dates(self):
        """Retorna lista ordenada de fechas con partidos disponibles."""
        dates = self.matches_df["date"].dt.strftime("%Y-%m-%d").unique()
        return sorted(list(dates))

    def get_matches_for_date(self, date_str):
        """Retorna los partidos programados o jugados en una fecha específica."""
        target_date = pd.to_datetime(date_str).date()
        df = self.matches_df[self.matches_df["date"].dt.date == target_date].copy()
        
        # Enriquecer con nombres de equipos
        team_map = dict(zip(self.teams_df["id"], self.teams_df["name"]))
        df["home_name"] = df["home_id"].map(team_map)
        df["away_name"] = df["away_id"].map(team_map)
        return df

    def get_standings(self):
        """
        Calcula la tabla de posiciones oficial con métricas avanzadas:
        Partidos Jugados, Victorias, Derrotas, %, Puntos Favor, Contra, Diferencial,
        Offensive Rating, Defensive Rating, Net Rating, Racha y Récord Local/Visitante.
        """
        finished = self.matches_df[self.matches_df["status"] == "FINISHED"].copy()
        teams = self.teams_df.copy()
        
        records = []
        for _, t in teams.iterrows():
            t_id = t["id"]
            
            # Partidos como local
            home_games = finished[finished["home_id"] == t_id]
            h_played = len(home_games)
            h_wins = (home_games["home_score"] > home_games["away_score"]).sum()
            h_losses = h_played - h_wins
            h_pf = home_games["home_score"].sum()
            h_pa = home_games["away_score"].sum()
            
            # Partidos como visitante
            away_games = finished[finished["away_id"] == t_id]
            a_played = len(away_games)
            a_wins = (away_games["away_score"] > away_games["home_score"]).sum()
            a_losses = a_played - a_wins
            a_pf = away_games["away_score"].sum()
            a_pa = away_games["home_score"].sum()
            
            # Totales
            gp = h_played + a_played
            w = h_wins + a_wins
            l = h_losses + a_losses
            win_pct = round(w / gp, 3) if gp > 0 else 0.0
            pf = h_pf + a_pf
            pa = h_pa + a_pa
            diff = pf - pa
            ppg = round(pf / gp, 1) if gp > 0 else 0.0
            opp_ppg = round(pa / gp, 1) if gp > 0 else 0.0
            
            # Posesiones estimadas y Ratings por 100 posesiones
            h_pace = home_games["pace"].sum() if h_played > 0 else 0
            a_pace = away_games["pace"].sum() if a_played > 0 else 0
            total_poss = h_pace + a_pace
            
            if total_poss > 0:
                off_rating = round((pf / total_poss) * 100, 1)
                def_rating = round((pa / total_poss) * 100, 1)
            else:
                off_rating = 100.0
                def_rating = 100.0
            net_rating = round(off_rating - def_rating, 1)
            
            # eFG% promedio
            h_efg = home_games["home_efg_pct"].mean() if h_played > 0 else 0.5
            a_efg = away_games["away_efg_pct"].mean() if a_played > 0 else 0.5
            avg_efg = round(((h_efg * h_played) + (a_efg * a_played)) / gp, 3) if gp > 0 else 0.5
            
            # Pérdidas por juego
            h_tov = home_games["home_turnovers"].sum() if h_played > 0 else 0
            a_tov = away_games["away_turnovers"].sum() if a_played > 0 else 0
            avg_tov = round((h_tov + a_tov) / gp, 1) if gp > 0 else 0.0
            
            # Calcular racha reciente
            team_games = finished[(finished["home_id"] == t_id) | (finished["away_id"] == t_id)].sort_values("date")
            streak = 0
            streak_type = ""
            for _, g in team_games.iterrows():
                is_home = (g["home_id"] == t_id)
                won = (g["home_score"] > g["away_score"]) if is_home else (g["away_score"] > g["home_score"])
                curr_type = "G" if won else "P"
                if curr_type == streak_type:
                    streak += 1
                else:
                    streak_type = curr_type
                    streak = 1
            streak_str = f"{streak_type}{streak}" if streak > 0 else "-"
            
            # Últimos 5 juegos
            last_5 = team_games.tail(5)
            l5_wins = 0
            for _, g in last_5.iterrows():
                is_home = (g["home_id"] == t_id)
                if (g["home_score"] > g["away_score"] and is_home) or (g["away_score"] > g["home_score"] and not is_home):
                    l5_wins += 1
            l5_str = f"{l5_wins}-{len(last_5) - l5_wins}"
            
            records.append({
                "team_id": t_id,
                "team_name": t["name"],
                "short_name": t["short_name"],
                "primary_color": t["primary_color"],
                "secondary_color": t["secondary_color"],
                "GP": gp,
                "W": w,
                "L": l,
                "PCT": win_pct,
                "PF": pf,
                "PA": pa,
                "DIFF": diff,
                "PPG": ppg,
                "OPP_PPG": opp_ppg,
                "Home": f"{h_wins}-{h_losses}",
                "Away": f"{a_wins}-{a_losses}",
                "L5": l5_str,
                "Streak": streak_str,
                "Off_Rating": off_rating,
                "Def_Rating": def_rating,
                "Net_Rating": net_rating,
                "eFG_Pct": avg_efg,
                "TOV_PG": avg_tov
            })
            
        standings = pd.DataFrame(records)
        # Ordenar por porcentaje de victorias, luego diferencial de puntos, luego puntos a favor
        standings = standings.sort_values(by=["PCT", "DIFF", "PF"], ascending=[False, False, False]).reset_index(drop=True)
        standings["Pos"] = standings.index + 1
        return standings

    def get_team_history(self, team_id):
        """Retorna el historial de partidos jugados por un equipo con sus métricas."""
        finished = self.matches_df[self.matches_df["status"] == "FINISHED"].copy()
        games = finished[(finished["home_id"] == team_id) | (finished["away_id"] == team_id)].sort_values("date").copy()
        
        team_map = dict(zip(self.teams_df["id"], self.teams_df["name"]))
        
        records = []
        for _, g in games.iterrows():
            is_home = (g["home_id"] == team_id)
            opp_id = g["away_id"] if is_home else g["home_id"]
            pts_for = g["home_score"] if is_home else g["away_score"]
            pts_against = g["away_score"] if is_home else g["home_score"]
            won = pts_for > pts_against
            margin = pts_for - pts_against
            
            records.append({
                "match_id": g["match_id"],
                "date": g["date"],
                "jornada": g["jornada"],
                "is_home": is_home,
                "venue": "Local" if is_home else "Visitante",
                "opponent_id": opp_id,
                "opponent_name": team_map.get(opp_id, opp_id),
                "pts_for": pts_for,
                "pts_against": pts_against,
                "won": won,
                "result": "Victoria" if won else "Derrota",
                "margin": margin,
                "pace": g["pace"],
                "efg_pct": g["home_efg_pct"] if is_home else g["away_efg_pct"],
                "turnovers": g["home_turnovers"] if is_home else g["away_turnovers"]
            })
            
        df = pd.DataFrame(records)
        if not df.empty:
            df["rolling_margin_5"] = df["margin"].rolling(5, min_periods=1).mean().round(1)
            df["rolling_pts_for_5"] = df["pts_for"].rolling(5, min_periods=1).mean().round(1)
            df["rolling_pts_against_5"] = df["pts_against"].rolling(5, min_periods=1).mean().round(1)
        return df

    def get_head_to_head(self, team_a_id, team_b_id):
        """Retorna los antecedentes entre dos equipos específicos."""
        finished = self.matches_df[self.matches_df["status"] == "FINISHED"].copy()
        h2h = finished[
            ((finished["home_id"] == team_a_id) & (finished["away_id"] == team_b_id)) |
            ((finished["home_id"] == team_b_id) & (finished["away_id"] == team_a_id))
        ].sort_values("date")
        
        team_map = dict(zip(self.teams_df["id"], self.teams_df["name"]))
        h2h["home_name"] = h2h["home_id"].map(team_map)
        h2h["away_name"] = h2h["away_id"].map(team_map)
        return h2h

    def get_team_players(self, team_id):
        """Retorna los jugadores de un equipo específico ordenados por PPG."""
        return self.players_df[self.players_df["team_id"] == team_id].sort_values("ppg", ascending=False).reset_index(drop=True)
