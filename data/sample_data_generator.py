"""
Generador de datos realistas para la Liga ABE (División I Varonil).
Asociación de Basquetbol Estudiantil de México.
Genera información de equipos, calendario, partidos jugados con estadísticas
avanzadas y jugadores líderes.
"""

import os
import json
import random
from datetime import datetime, timedelta
import pandas as pd
import numpy as np

# Semilla reproducible
np.random.seed(42)
random.seed(42)

TEAMS_LIGA_ABE = [
    {
        "id": "UDLAP",
        "name": "Aztecas UDLAP",
        "short_name": "UDLAP",
        "campus": "Cholula, Puebla",
        "base_rating": 86.5,
        "primary_color": "#006341",  # Verde Azteca
        "secondary_color": "#E57200"  # Naranja
    },
    {
        "id": "UPAEP",
        "name": "Águilas UPAEP",
        "short_name": "UPAEP",
        "campus": "Puebla, Puebla",
        "base_rating": 85.0,
        "primary_color": "#D32F2F",  # Rojo
        "secondary_color": "#FFFFFF"
    },
    {
        "id": "ITESM_MTY",
        "name": "Borregos Tec Monterrey",
        "short_name": "Tec MTY",
        "campus": "Monterrey, N.L.",
        "base_rating": 87.0,
        "primary_color": "#002B49",  # Azul Tec
        "secondary_color": "#FFFFFF"
    },
    {
        "id": "ITESM_TOL",
        "name": "Borregos Tec Toluca",
        "short_name": "Tec Toluca",
        "campus": "Toluca, Edo. Méx.",
        "base_rating": 84.5,
        "primary_color": "#002B49",
        "secondary_color": "#B1B3B3"
    },
    {
        "id": "ITESM_GDL",
        "name": "Borregos Tec Guadalajara",
        "short_name": "Tec GDL",
        "campus": "Guadalajara, Jal.",
        "base_rating": 82.0,
        "primary_color": "#002B49",
        "secondary_color": "#008080"
    },
    {
        "id": "ITESM_PUE",
        "name": "Borregos Tec Puebla",
        "short_name": "Tec Puebla",
        "campus": "Puebla, Puebla",
        "base_rating": 83.5,
        "primary_color": "#002B49",
        "secondary_color": "#00A3E0"
    },
    {
        "id": "ITESM_HGO",
        "name": "Borregos Tec Hidalgo",
        "short_name": "Tec Hidalgo",
        "campus": "Pachuca, Hgo.",
        "base_rating": 83.0,
        "primary_color": "#002B49",
        "secondary_color": "#4A777A"
    },
    {
        "id": "CEU",
        "name": "Gallos CEU",
        "short_name": "CEU Monterrey",
        "campus": "Monterrey, N.L.",
        "base_rating": 85.5,
        "primary_color": "#FDB813",  # Amarillo Gallo
        "secondary_color": "#00205B"
    },
    {
        "id": "UANL",
        "name": "Tigres UANL",
        "short_name": "Tigres UANL",
        "campus": "San Nicolás, N.L.",
        "base_rating": 81.5,
        "primary_color": "#FFC72C",  # Dorado Tigre
        "secondary_color": "#003DA5"  # Azul UANL
    },
    {
        "id": "UP_MEX",
        "name": "Panteras UP México",
        "short_name": "UP CDMX",
        "campus": "Ciudad de México",
        "base_rating": 80.5,
        "primary_color": "#8B0000",
        "secondary_color": "#000000"
    },
    {
        "id": "UP_GDL",
        "name": "Panteras UP Guadalajara",
        "short_name": "UP GDL",
        "campus": "Guadalajara, Jal.",
        "base_rating": 81.0,
        "primary_color": "#8B0000",
        "secondary_color": "#DAA520"
    },
    {
        "id": "UNAM",
        "name": "Pumas UNAM",
        "short_name": "Pumas UNAM",
        "campus": "Ciudad de México",
        "base_rating": 79.0,
        "primary_color": "#002B49",  # Azul y Oro
        "secondary_color": "#B3995D"
    },
    {
        "id": "UAMN",
        "name": "Leones Anáhuac México Norte",
        "short_name": "Anáhuac Norte",
        "campus": "Huixquilucan, Edo. Méx.",
        "base_rating": 80.0,
        "primary_color": "#FF5900",  # Naranja León
        "secondary_color": "#FFFFFF"
    },
    {
        "id": "UAQ",
        "name": "Leones Anáhuac Querétaro",
        "short_name": "Anáhuac QRO",
        "campus": "Querétaro, Qro.",
        "base_rating": 77.5,
        "primary_color": "#FF5900",
        "secondary_color": "#333333"
    },
    {
        "id": "UV",
        "name": "Halcones UV",
        "short_name": "Halcones UV",
        "campus": "Xalapa, Ver.",
        "base_rating": 76.5,
        "primary_color": "#00853E",  # Verde UV
        "secondary_color": "#FFFFFF"
    },
    {
        "id": "INTER",
        "name": "Halcones U. Interamericana",
        "short_name": "Interamericana",
        "campus": "Puebla, Puebla",
        "base_rating": 78.5,
        "primary_color": "#FF6B00",
        "secondary_color": "#002855"
    },
    {
        "id": "CETYS",
        "name": "Zorros CETYS Universidad",
        "short_name": "CETYS",
        "campus": "Mexicali, B.C.",
        "base_rating": 75.0,
        "primary_color": "#FFE500",
        "secondary_color": "#000000"
    },
    {
        "id": "ITESM_SF",
        "name": "Borregos Tec Santa Fe",
        "short_name": "Tec Santa Fe",
        "campus": "Ciudad de México",
        "base_rating": 74.0,
        "primary_color": "#002B49",
        "secondary_color": "#768692"
    }
]

POSITIONS = ["Base", "Escolta", "Alero", "Ala-Pívot", "Pívot"]

FIRST_NAMES = [
    "Carlos", "Mateo", "Santiago", "Emiliano", "Diego", "Alejandro",
    "Sebastián", "Rodrigo", "David", "Gabriel", "Bruno", "Eduardo",
    "Iván", "Fernando", "Mauricio", "Javier", "Luis", "Daniel"
]

LAST_NAMES = [
    "Hernández", "García", "Martínez", "López", "González", "Pérez",
    "Rodríguez", "Sánchez", "Ramírez", "Cruz", "Flores", "Gómez",
    "Morales", "Vázquez", "Reyes", "Jiménez", "Torres", "Díaz"
]


def generate_season_schedule(teams, start_date=datetime(2025, 9, 12)):
    """
    Genera calendario de todos contra todos (ida y vuelta para 18 equipos = 34 jornadas).
    Simulamos una temporada en curso donde se han jugado ~20-24 jornadas
    y restan 10-14 jornadas pendientes.
    """
    num_teams = len(teams)
    team_ids = [t["id"] for t in teams]
    
    matches = []
    current_date = start_date
    match_id = 1
    
    # Generar enfrentamientos de round-robin
    all_pairs = []
    for i in range(num_teams):
        for j in range(num_teams):
            if i != j:
                all_pairs.append((team_ids[i], team_ids[j]))
    
    random.shuffle(all_pairs)
    
    # Dividir en jornadas (aproximadamente 9 partidos por jornada / fin de semana)
    jornada = 1
    matches_in_jornada = 0
    games_per_round = num_teams // 2
    
    for home_id, away_id in all_pairs:
        # Calcular fecha del partido (partidos se juegan viernes, sábado o domingo)
        day_offset = random.choice([0, 1, 2])  # Viernes=0, Sábado=1, Domingo=2
        game_date = current_date + timedelta(days=day_offset)
        
        matches.append({
            "match_id": f"M{match_id:04d}",
            "jornada": jornada,
            "date": game_date.strftime("%Y-%m-%d"),
            "home_id": home_id,
            "away_id": away_id,
            "status": "SCHEDULED",  # Será modificado
            "home_score": None,
            "away_score": None,
            "home_efg_pct": None,
            "away_efg_pct": None,
            "home_turnovers": None,
            "away_turnovers": None,
            "home_rebounds": None,
            "away_rebounds": None,
            "home_ft_pct": None,
            "away_ft_pct": None,
            "pace": None
        })
        
        match_id += 1
        matches_in_jornada += 1
        if matches_in_jornada >= games_per_round:
            jornada += 1
            matches_in_jornada = 0
            current_date += timedelta(days=7)
            
    return matches


def simulate_played_matches(matches, teams, played_jornadas_limit=22):
    """
    Simula partidos jugados hasta una jornada límite con estadísticas realistas
    de basquetbol universitario mexicano (posesiones, porcentajes, rebotes).
    """
    team_dict = {t["id"]: t for t in teams}
    
    for m in matches:
        if m["jornada"] <= played_jornadas_limit:
            m["status"] = "FINISHED"
            home = team_dict[m["home_id"]]
            away = team_dict[m["away_id"]]
            
            # Ventaja de localía: +3.5 puntos esperados
            home_adv = 3.5
            rating_diff = home["base_rating"] - away["base_rating"] + home_adv
            
            # Posesiones (Pace promedio ~72 por 40 min)
            pace = int(np.clip(np.random.normal(72, 4), 62, 85))
            m["pace"] = pace
            
            # Eficiencia ofensiva esperada (puntos por 100 posesiones ~ 95 a 115)
            home_off_eff = np.random.normal(104 + (rating_diff * 0.8), 8)
            away_off_eff = np.random.normal(104 - (rating_diff * 0.8), 8)
            
            # Puntos calculados
            h_score = int(round((home_off_eff * pace) / 100))
            a_score = int(round((away_off_eff * pace) / 100))
            
            # En baloncesto no hay empates
            if h_score == a_score:
                if np.random.rand() > 0.5:
                    h_score += np.random.choice([2, 3, 5])
                else:
                    a_score += np.random.choice([2, 3, 5])
            
            m["home_score"] = h_score
            m["away_score"] = a_score
            
            # Estadísticas detalladas de apoyo (Four Factors)
            m["home_efg_pct"] = round(float(np.clip(np.random.normal(0.49 + rating_diff * 0.005, 0.05), 0.35, 0.65)), 3)
            m["away_efg_pct"] = round(float(np.clip(np.random.normal(0.48 - rating_diff * 0.005, 0.05), 0.35, 0.65)), 3)
            
            m["home_turnovers"] = int(np.clip(np.random.normal(14, 3), 7, 24))
            m["away_turnovers"] = int(np.clip(np.random.normal(14, 3), 7, 24))
            
            total_reb = int(np.clip(np.random.normal(78, 6), 65, 92))
            home_reb_share = np.clip(np.random.normal(0.51 + rating_diff * 0.004, 0.04), 0.38, 0.64)
            m["home_rebounds"] = int(round(total_reb * home_reb_share))
            m["away_rebounds"] = total_reb - m["home_rebounds"]
            
            m["home_ft_pct"] = round(float(np.clip(np.random.normal(0.70, 0.08), 0.45, 0.90)), 3)
            m["away_ft_pct"] = round(float(np.clip(np.random.normal(0.69, 0.08), 0.45, 0.90)), 3)
        else:
            m["status"] = "SCHEDULED"
            
    return matches


def generate_players(teams):
    """
    Genera lista de jugadores por equipo con estadísticas acumuladas
    (puntos por partido, rebotes, asistencias, minutos y uso).
    """
    players = []
    player_id = 1
    
    for team in teams:
        num_players = 10
        used_names = set()
        
        # Asignar 2 estrellas por equipo (dependencia anotadora mencionada en el PDF)
        star_indices = [0, 1]
        
        for idx in range(num_players):
            while True:
                name = f"{random.choice(FIRST_NAMES)} {random.choice(LAST_NAMES)}"
                if name not in used_names:
                    used_names.add(name)
                    break
            
            pos = POSITIONS[idx % len(POSITIONS)]
            jersey = random.choice([0, 1, 3, 4, 7, 9, 10, 11, 13, 21, 23, 24, 33, 34, 44])
            
            is_star = idx in star_indices
            is_starter = idx < 5
            
            if is_star:
                ppg = round(float(np.random.uniform(15.5, 23.8)), 1)
                rpg = round(float(np.random.uniform(4.5, 9.5)), 1)
                apg = round(float(np.random.uniform(3.0, 6.5)), 1)
                mpg = round(float(np.random.uniform(28.0, 36.0)), 1)
                usage_rate = round(float(np.random.uniform(24.0, 32.0)), 1)
            elif is_starter:
                ppg = round(float(np.random.uniform(8.5, 14.5)), 1)
                rpg = round(float(np.random.uniform(3.0, 7.5)), 1)
                apg = round(float(np.random.uniform(1.8, 4.2)), 1)
                mpg = round(float(np.random.uniform(20.0, 29.0)), 1)
                usage_rate = round(float(np.random.uniform(16.0, 22.0)), 1)
            else:
                ppg = round(float(np.random.uniform(2.0, 7.5)), 1)
                rpg = round(float(np.random.uniform(1.0, 4.0)), 1)
                apg = round(float(np.random.uniform(0.5, 2.0)), 1)
                mpg = round(float(np.random.uniform(7.0, 18.0)), 1)
                usage_rate = round(float(np.random.uniform(10.0, 16.0)), 1)
                
            players.append({
                "player_id": f"P{player_id:04d}",
                "name": name,
                "team_id": team["id"],
                "team_name": team["name"],
                "position": pos,
                "jersey": jersey,
                "ppg": ppg,
                "rpg": rpg,
                "apg": apg,
                "mpg": mpg,
                "usage_pct": usage_rate,
                "is_starter": is_starter
            })
            player_id += 1
            
    return players


def build_and_save_dataset(base_dir=None):
    if base_dir is None:
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    
    data_dir = os.path.join(base_dir, "data")
    raw_dir = os.path.join(data_dir, "raw")
    processed_dir = os.path.join(data_dir, "processed")
    
    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(processed_dir, exist_ok=True)
    
    # 1. Equipos
    teams_df = pd.DataFrame(TEAMS_LIGA_ABE)
    teams_df.to_csv(os.path.join(processed_dir, "teams.csv"), index=False)
    
    # 2. Partidos y Calendario
    raw_matches = generate_season_schedule(TEAMS_LIGA_ABE)
    matches = simulate_played_matches(raw_matches, TEAMS_LIGA_ABE, played_jornadas_limit=22)
    matches_df = pd.DataFrame(matches)
    matches_df.to_csv(os.path.join(processed_dir, "matches.csv"), index=False)
    
    # 3. Jugadores
    players = generate_players(TEAMS_LIGA_ABE)
    players_df = pd.DataFrame(players)
    players_df.to_csv(os.path.join(processed_dir, "players.csv"), index=False)
    
    print(f"Dataset generado con exito:")
    print(f" - {len(teams_df)} equipos")
    print(f" - {len(matches_df)} partidos ({len(matches_df[matches_df['status'] == 'FINISHED'])} jugados)")
    print(f" - {len(players_df)} jugadores")


if __name__ == "__main__":
    build_and_save_dataset()
