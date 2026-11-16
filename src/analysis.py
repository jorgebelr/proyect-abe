"""
analysis.py
Generador del bloque estructurado de "Análisis Automático" (IA determinista / basada en reglas cuantitativas).
Tal como se especifica en la propuesta técnica:
Compara los indicadores del equipo contra el promedio de la Liga ABE, detectando fortalezas,
debilidades, dependencia anotadora, tendencia reciente y pronóstico final sin riesgo de alucinación.
"""

import numpy as np
import pandas as pd


class ABEAutomatedAnalysis:
    def __init__(self, data_loader):
        self.loader = data_loader
        
    def generate_team_diagnosis(self, team_id, monte_carlo_summary=None):
        """
        Genera el informe cualitativo fundamentado en evidencia cuantitativa.
        """
        standings = self.loader.get_standings()
        team_row = standings[standings["team_id"] == team_id]
        if team_row.empty:
            return {"error": "Equipo no encontrado"}
            
        t = team_row.iloc[0]
        
        # Promedios de la liga
        avg_off = standings["Off_Rating"].mean()
        avg_def = standings["Def_Rating"].mean()
        avg_tov = standings["TOV_PG"].mean()
        avg_efg = standings["eFG_Pct"].mean()
        
        # 1. Fortalezas
        strengths = []
        if t["Off_Rating"] > avg_off + 2.0:
            strengths.append(f"Potencia ofensiva de élite: anota {t['Off_Rating']:.1f} pts por 100 posesiones (media de liga: {avg_off:.1f}).")
        elif t["Off_Rating"] > avg_off:
            strengths.append(f"Ataque eficiente por encima de la media de la liga ({t['Off_Rating']:.1f} pts/100 pos).")
            
        if t["Def_Rating"] < avg_def - 2.0:
            strengths.append(f"Solidez defensiva destacada: permite solo {t['Def_Rating']:.1f} pts por 100 posesiones (media: {avg_def:.1f}).")
            
        if t["eFG_Pct"] > avg_efg + 0.02:
            strengths.append(f"Alta puntería efectiva en tiros de campo ({t['eFG_Pct']*100:.1f}% eFG).")
            
        if t["TOV_PG"] < avg_tov - 1.5:
            strengths.append(f"Excelente control de posesión ({t['TOV_PG']:.1f} pérdidas/juego frente a {avg_tov:.1f} de la liga).")
            
        # Récord local
        h_w, h_l = map(int, t["Home"].split("-"))
        if h_w + h_l > 0 and (h_w / (h_w + h_l)) >= 0.70:
            strengths.append(f"Fuerte localía con récord de {t['Home']} en su gimnasio universitario.")
            
        if not strengths:
            strengths.append("Rendimiento regular equilibrado en la media de la competencia.")
            
        # 2. Debilidades
        weaknesses = []
        if t["Def_Rating"] > avg_def + 2.0:
            weaknesses.append(f"Vulnerabilidad defensiva: concede {t['Def_Rating']:.1f} pts por 100 posesiones (peor que el promedio de {avg_def:.1f}).")
            
        if t["Off_Rating"] < avg_off - 2.0:
            weaknesses.append(f"Dificultad para generar puntos ({t['Off_Rating']:.1f} pts/100 pos).")
            
        if t["TOV_PG"] > avg_tov + 1.5:
            weaknesses.append(f"Elevada tasa de pérdidas de balón ({t['TOV_PG']:.1f} por partido), concediendo puntos en transición.")
            
        # Récord visitante
        a_w, a_l = map(int, t["Away"].split("-"))
        if a_w + a_l > 0 and (a_w / (a_w + a_l)) <= 0.35:
            weaknesses.append(f"Caída notable de rendimiento en gira como visitante ({t['Away']}).")
            
        if not weaknesses:
            weaknesses.append("No presenta deficiencias estadísticas severas en la fase regular.")
            
        # 3. Dependencia Anotadora (Mencionada explícitamente en el PDF)
        players = self.loader.get_team_players(team_id)
        dep_text = "Distribución de minutos y anotación equilibrada."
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
                    
        # 4. Tendencia Reciente
        l5_w, l5_l = map(int, t["L5"].split("-"))
        if l5_w >= 4:
            trend_text = f"Excelente momento de forma ({t['L5']} en los últimos 5 partidos) con racha activa de {t['Streak']}."
        elif l5_w <= 1:
            trend_text = f"Bache de rendimiento con racha negativa de {t['Streak']} ({t['L5']} en sus últimos 5 compromisos)."
        else:
            trend_text = f"Rendimiento estable ({t['L5']} en los últimos 5) y racha actual {t['Streak']}."
            
        # 5. Diagnóstico de Posición Final / Pronóstico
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
                    status_desc = f"Firme candidato a postemporada 'Ocho Grandes' ({p_playoff}% de probabilidad)."
                elif p_playoff >= 40.0:
                    status_desc = f"En la pelea directa por un boleto a 'Ocho Grandes' ({p_playoff}% probabilidad)."
                elif p_relegation >= 40.0:
                    status_desc = f"Riesgo crítico de descenso a División II ({p_relegation}% de probabilidad)."
                else:
                    status_desc = f"Zona media de permanencia asegurada en División I ({mc['safe_prob']}% de certeza)."
                    
                forecast_text = (
                    f"El simulador proyecta una posición media de {mean_pos:.1f}ª "
                    f"(Intervalo de confianza 90%: [{ci_low}ª a {ci_high}ª]). {status_desc}"
                )
        else:
            forecast_text = f"Actualmente ubicado en posición {t['Pos']}ª con récord {t['W']}-{t['L']} y diferencial {t['DIFF']:+d} pts."
            
        # Síntesis estilo texto del PDF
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

    def generate_matchup_preview(self, home_team_id, away_team_id, prediction_result):
        """
        Genera el diagnóstico automatizado para la preparación del encuentro del día.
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
            f"Encuentro proyectado: {h_row['team_name']} (Local, récord {h_row['W']}-{h_row['L']}) vs "
            f"{a_row['team_name']} (Visitante, récord {a_row['W']}-{a_row['L']}). "
            f"El modelo asigna una probabilidad de victoria de {fav_prob}% a favor de {fav_team} "
            f"(margen esperado: {abs(spread):.1f} pts). "
        )
        
        # Claves del partido
        keys = []
        if h_row["Off_Rating"] > a_row["Def_Rating"]:
            keys.append(f"Ventaja ofensiva local: {h_row['short_name']} supera el umbral defensivo de {a_row['short_name']}.")
        else:
            keys.append(f"Duelo defensivo: {a_row['short_name']} buscará reducir el ritmo de anotación en media cancha.")
            
        keys.append(f"La localía otorga un impulso estadístico aproximado de +3.5 puntos.")
        
        h_l5_w = int(h_row["L5"].split("-")[0])
        a_l5_w = int(a_row["L5"].split("-")[0])
        if h_l5_w > a_l5_w:
            keys.append(f"Momento anímico favorable a {h_row['short_name']} ({h_row['L5']} vs {a_row['L5']} en últimos 5).")
        elif a_l5_w > h_l5_w:
            keys.append(f"{a_row['short_name']} llega con mejor ritmo competitivo reciente ({a_row['L5']} en últimos 5).")
            
        return {
            "summary_text": text,
            "favorite": fav_team,
            "favorite_prob": fav_prob,
            "spread": spread,
            "key_factors": keys
        }
