"""
analysis.py
Generador estructurado de análisis e inteligencia deportiva para la Liga ABE.
Genera tanto diagnósticos de preparación previa (partidos programados)
como conclusiones tácticas post-partido (partidos ya disputados con resultado final).
"""

import numpy as np
import pandas as pd


class ABEAutomatedAnalysis:
    def __init__(self, data_loader):
        self.loader = data_loader

    def generate_match_conclusion(self, match_row):
        """
        Genera el informe y conclusión de la IA para un partido que YA OCURRIÓ ('FINISHED').
        Explica las causas tácticas y estadísticas del desenlace:
        marcador final, eficiencia de tiro (eFG%), control de rebotes y pérdidas de balón.
        """
        standings = self.loader.get_standings()
        home_id = match_row["home_id"]
        away_id = match_row["away_id"]
        
        home_team = self.loader.get_team_by_id(home_id)
        away_team = self.loader.get_team_by_id(away_id)
        
        h_score = int(match_row["home_score"])
        a_score = int(match_row["away_score"])
        h_won = h_score > a_score
        
        winner_name = home_team["name"] if h_won else away_team["name"]
        loser_name = away_team["name"] if h_won else home_team["name"]
        winner_score = max(h_score, a_score)
        loser_score = min(h_score, a_score)
        margin = abs(h_score - a_score)
        
        # Factores determinantes
        factors = []
        
        # 1. Margen del partido
        if margin <= 4:
            game_intensity = f"Encuentro sumamente parejo que se resolvió en las posesiones finales por apenas {margin} puntos de diferencia."
        elif margin >= 15:
            game_intensity = f"Victoria contundente con un margen dominante de {margin} puntos sobre la duela."
        else:
            game_intensity = f"Triunfo trabajado con una ventaja de {margin} puntos en el marcador."
            
        # 2. Eficacia en el tiro (eFG%)
        h_efg = match_row.get("home_efg_pct", 0.50)
        a_efg = match_row.get("away_efg_pct", 0.50)
        win_efg = h_efg if h_won else a_efg
        lose_efg = a_efg if h_won else h_efg
        
        if win_efg > lose_efg + 0.04:
            factors.append(f"Superior puntería efectiva: {winner_name} registró un {win_efg*100:.1f}% eFG frente al {lose_efg*100:.1f}% de su rival.")
        elif lose_efg > win_efg:
            factors.append(f"A pesar de que {loser_name} tiró con mayor porcentaje de campo ({lose_efg*100:.1f}%), {winner_name} compensó con segundas oportunidades y tiros libres.")
            
        # 3. Rebotes
        h_reb = match_row.get("home_rebounds", 40)
        a_reb = match_row.get("away_rebounds", 40)
        win_reb = h_reb if h_won else a_reb
        lose_reb = a_reb if h_won else h_reb
        
        if win_reb > lose_reb + 5:
            factors.append(f"Dominio claro de la pintura: controló el tablero con {win_reb} rebotes totales (contra {lose_reb} del rival).")
        elif lose_reb > win_reb + 5:
            factors.append(f"{winner_name} cedió la batalla del rebote ({win_reb} vs {lose_reb}), pero neutralizó el daño con defensa perimetral.")
            
        # 4. Pérdidas
        h_tov = match_row.get("home_turnovers", 14)
        a_tov = match_row.get("away_turnovers", 14)
        win_tov = h_tov if h_won else a_tov
        lose_tov = a_tov if h_won else h_tov
        
        if lose_tov > win_tov + 3:
            factors.append(f"Presión defensiva y castigo al contraataque: provocó {lose_tov} pérdidas de balón mientras cuidó sus propias posesiones ({win_tov} pérdidas).")
        elif win_tov > lose_tov + 4:
            factors.append(f"Padeció con {win_tov} pérdidas de balón, pero logró sobreponerse gracias a su efectividad ofensiva en tiros clave.")
            
        if not factors:
            factors.append("El ritmo de juego y el acierto en tiros libres definieron el desenlace en los minutos decisivos.")
            
        # Síntesis
        summary = (
            f"Resultado Final: {home_team['short_name']} {h_score} - {a_score} {away_team['short_name']}. "
            f"{winner_name} aseguró la victoria ({winner_score}-{loser_score}). {game_intensity} "
            f"La clave del encuentro radicó en {' y '.join(factors[:2]).lower()}."
        )
        
        return {
            "winner_name": winner_name,
            "loser_name": loser_name,
            "winner_score": winner_score,
            "loser_score": loser_score,
            "margin": margin,
            "intensity_text": game_intensity,
            "summary_text": summary,
            "key_factors": factors
        }

    def generate_matchup_preview(self, home_team_id, away_team_id, prediction_result):
        """
        Genera el diagnóstico automatizado para partidos aún NO jugados ('SCHEDULED').
        """
        standings = self.loader.get_standings()
        h_row = standings[standings["team_id"] == home_team_id].iloc[0]
        a_row = standings[standings["team_id"] == away_team_id].iloc[0]
        
        prob_h = prediction_result["home_prob_pct"]
        prob_a = prediction_result["away_prob_pct"]
        spread = prediction_result["expected_point_margin"]
        
        fav_team = h_row["team_name"] if prob_h >= 50 else a_row["team_name"]
        fav_prob = max(prob_h, prob_a)
        
        text = (
            f"Proyección Pre-Encuentro: {h_row['team_name']} (Local, récord {h_row['W']}-{h_row['L']}) vs "
            f"{a_row['team_name']} (Visitante, récord {a_row['W']}-{a_row['L']}). "
            f"El modelo estadístico proyecta una probabilidad de victoria de {fav_prob}% para {fav_team} "
            f"(con un diferencial estimado de {abs(spread):.1f} puntos). "
        )
        
        keys = []
        if h_row["Off_Rating"] > a_row["Def_Rating"]:
            keys.append(f"Ventaja de tiro local: {h_row['short_name']} ({h_row['Off_Rating']:.1f} Off Rtg) puede explotar las concesiones defensivas de {a_row['short_name']} ({a_row['Def_Rating']:.1f} Def Rtg).")
        else:
            keys.append(f"Rigor táctico defensivo: {a_row['short_name']} cuenta con las herramientas para reducir el ritmo ofensivo local.")
            
        keys.append("El factor cancha otorga una ventaja estadística de aproximadamente +3.5 puntos al anfitrión.")
        
        h_l5_w = int(h_row["L5"].split("-")[0])
        a_l5_w = int(a_row["L5"].split("-")[0])
        if h_l5_w > a_l5_w:
            keys.append(f"Tendencia reciente a favor de {h_row['short_name']} ({h_row['L5']} en los últimos 5 compromisos).")
        elif a_l5_w > h_l5_w:
            keys.append(f"{a_row['short_name']} llega con mejor ritmo competitivo ({a_row['L5']} en últimos 5).")
            
        return {
            "summary_text": text,
            "favorite": fav_team,
            "favorite_prob": fav_prob,
            "spread": spread,
            "key_factors": keys
        }

    def generate_team_diagnosis(self, team_id, monte_carlo_summary=None):
        """
        Genera el informe cualitativo fundamentado en evidencia cuantitativa por equipo.
        """
        standings = self.loader.get_standings()
        team_row = standings[standings["team_id"] == team_id]
        if team_row.empty:
            return {"error": "Equipo no encontrado"}
            
        t = team_row.iloc[0]
        
        avg_off = standings["Off_Rating"].mean()
        avg_def = standings["Def_Rating"].mean()
        avg_tov = standings["TOV_PG"].mean()
        avg_efg = standings["eFG_Pct"].mean()
        
        strengths = []
        if t["Off_Rating"] > avg_off + 2.0:
            strengths.append(f"Potencia ofensiva de élite: anota {t['Off_Rating']:.1f} pts por 100 posesiones (media liga: {avg_off:.1f}).")
        elif t["Off_Rating"] > avg_off:
            strengths.append(f"Ataque eficaz por encima de la media ({t['Off_Rating']:.1f} pts/100 pos).")
            
        if t["Def_Rating"] < avg_def - 2.0:
            strengths.append(f"Solidez defensiva destacada: permite solo {t['Def_Rating']:.1f} pts por 100 posesiones (media: {avg_def:.1f}).")
            
        if t["eFG_Pct"] > avg_efg + 0.02:
            strengths.append(f"Alta puntería efectiva de campo ({t['eFG_Pct']*100:.1f}% eFG).")
            
        if t["TOV_PG"] < avg_tov - 1.5:
            strengths.append(f"Excelente control de balón ({t['TOV_PG']:.1f} pérdidas/juego frente a {avg_tov:.1f} de la liga).")
            
        h_w, h_l = map(int, t["Home"].split("-"))
        if h_w + h_l > 0 and (h_w / (h_w + h_l)) >= 0.70:
            strengths.append(f"Fuerte localía con récord de {t['Home']} en su gimnasio universitario.")
            
        if not strengths:
            strengths.append("Rendimiento regular equilibrado en la media de la competencia.")
            
        weaknesses = []
        if t["Def_Rating"] > avg_def + 2.0:
            weaknesses.append(f"Vulnerabilidad defensiva: concede {t['Def_Rating']:.1f} pts por 100 posesiones (peor que el promedio de {avg_def:.1f}).")
            
        if t["Off_Rating"] < avg_off - 2.0:
            weaknesses.append(f"Dificultad de generación ofensiva ({t['Off_Rating']:.1f} pts/100 pos).")
            
        if t["TOV_PG"] > avg_tov + 1.5:
            weaknesses.append(f"Elevada tasa de pérdidas ({t['TOV_PG']:.1f} por partido), facilitando puntos en transición.")
            
        a_w, a_l = map(int, t["Away"].split("-"))
        if a_w + a_l > 0 and (a_w / (a_w + a_l)) <= 0.35:
            weaknesses.append(f"Caída notable de rendimiento en condición de visitante ({t['Away']}).")
            
        if not weaknesses:
            weaknesses.append("No presenta deficiencias estadísticas severas en la fase regular.")
            
        players = self.loader.get_team_players(team_id)
        dep_text = "Distribución de anotación equilibrada."
        if len(players) >= 2:
            top_2_ppg = players.iloc[0]["ppg"] + players.iloc[1]["ppg"]
            team_ppg = t["PPG"]
            if team_ppg > 0:
                share = round((top_2_ppg / team_ppg) * 100, 1)
                star_names = f"{players.iloc[0]['name']} ({players.iloc[0]['ppg']} pts) y {players.iloc[1]['name']} ({players.iloc[1]['ppg']} pts)"
                if share > 42.0:
                    dep_text = f"Alta dependencia ofensiva: {share}% de los puntos totales recaen en su dupla titular: {star_names}."
                else:
                    dep_text = f"Aporte compartido con volumen principal en {star_names} ({share}% del total)."
                    
        l5_w, l5_l = map(int, t["L5"].split("-"))
        if l5_w >= 4:
            trend_text = f"Excelente momento de forma ({t['L5']} en los últimos 5) con racha de {t['Streak']}."
        elif l5_w <= 1:
            trend_text = f"Bache de rendimiento con racha negativa de {t['Streak']} ({t['L5']} en últimos 5 compromisos)."
        else:
            trend_text = f"Rendimiento estable ({t['L5']} en últimos 5) y racha actual {t['Streak']}."
            
        forecast_text = ""
        if monte_carlo_summary is not None and not monte_carlo_summary.empty:
            mc_team = monte_carlo_summary[monte_carlo_summary["team_id"] == team_id]
            if not mc_team.empty:
                mc = mc_team.iloc[0]
                p_playoff = mc["playoff_prob"]
                p_relegation = mc["relegation_prob"]
                mean_pos = mc["mean_pos"]
                ci_low = mc["ci_low_pos"]
                ci_high = mc["ci_high_pos"]
                
                if p_playoff >= 75.0:
                    status_desc = f"Firme candidato a 'Ocho Grandes' ({p_playoff}% probabilidad)."
                elif p_playoff >= 40.0:
                    status_desc = f"En la pelea directa por clasificar ({p_playoff}% probabilidad)."
                elif p_relegation >= 40.0:
                    status_desc = f"Riesgo crítico de descenso a División II ({p_relegation}% probabilidad)."
                else:
                    status_desc = f"Permanencia asegurada en División I ({mc['safe_prob']}% de certeza)."
                    
                forecast_text = (
                    f"Posición proyectada: {mean_pos:.1f}ª (IC 90%: [{ci_low}ª a {ci_high}ª]). {status_desc}"
                )
        else:
            forecast_text = f"Actualmente ubicado en posición {t['Pos']}ª con récord {t['W']}-{t['L']} y diferencial {int(t['DIFF']):+d} pts."
            
        summary_paragraph = (
            f"El equipo {t['team_name']} promedia {t['PPG']} puntos por juego con un Net Rating de {t['Net_Rating']:+.1f}. "
            f"{trend_text} {dep_text} {forecast_text}"
        )
        
        return {
            "team_id": team_id,
            "team_name": t["team_name"],
            "summary_text": summary_paragraph,
            "strengths": strengths,
            "weaknesses": weaknesses,
            "scoring_dependency": dep_text,
            "trend": trend_text,
            "forecast": forecast_text
        }
