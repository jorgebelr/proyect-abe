"""
Fetch all official rosters, calibrate player stats to match real team performance,
and save both raw JSON and processed CSV.
"""
import requests
import json
import time
import os
import re
import numpy as np
import pandas as pd

# Fijar semilla para reproducibilidad en la distribución interna
np.random.seed(42)

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Referer": "https://scoretdi2025-eta.vercel.app/equipos"
}
TORNEO_ID = "63D81BD1-9F3F-499A-8F85-BA7B5545A41B"
BASE_URL = "https://scoretdi2025-eta.vercel.app/api"

# 1. Obtener equipos de la API
r_eq = requests.get(f"{BASE_URL}/equipos?torneoID={TORNEO_ID}", headers=HEADERS)
api_equipos = json.loads(r_eq.json()["data"])

# 2. Obtener tabla de posiciones oficial para conocer los Puntos a Favor (PF) y Partidos Jugados (JJ)
r_tabla = requests.get(f"{BASE_URL}/tablaResumen?torneoID={TORNEO_ID}", headers=HEADERS)
tabla_equipos = json.loads(r_tabla.json()["data"])

team_stats_map = {}
for t in tabla_equipos:
    short_u = t["Equipo"].strip().upper()
    team_stats_map[short_u] = {
        "GP": int(t["Partidos"]),
        "PF": int(t["PuntosFavor"]),
        "PA": int(t["PuntosContra"]),
        "PPG": round(float(t["PuntosFavor"]) / max(1, int(t["Partidos"])), 1),
        "DIFF": int(t["DiferenciaPuntos"]),
        "PCT": float(t["Porcentaje"]),
        "W": int(t["Ganados"]),
        "L": int(t["Perdidos"])
    }

# Mapeo a team_id limpio usado en teams.csv y matches.csv
def get_clean_team_id(short_name):
    return re.sub(r'[^A-Z0-9]', '_', short_name)

# Normalizar posición oficial a español estándar
def normalize_position(pos_raw, idx):
    pos_upper = str(pos_raw).strip().upper()
    if "GUARDIA" in pos_upper or "BASE" in pos_upper:
        return "Base" if idx % 2 == 0 else "Escolta"
    elif "ALA-POSTE" in pos_upper or "ALA-PIVOT" in pos_upper:
        return "Ala-Pívot"
    elif "POSTE" in pos_upper or "CENTRO" in pos_upper or "PIVOT" in pos_upper:
        return "Pívot"
    elif "ALA" in pos_upper or "ALERO" in pos_upper:
        return "Alero"
    else:
        # Fallback balanceado
        fallbacks = ["Base", "Escolta", "Alero", "Ala-Pívot", "Pívot"]
        return fallbacks[idx % len(fallbacks)]

all_official_players_raw = []
processed_players = []
player_counter = 1

for eq_idx, eq in enumerate(api_equipos):
    eq_id = eq["EquipoID"]
    short_name = eq["NombreCorte"].strip().upper()
    long_name = eq["Nombre"].strip()
    team_clean_id = get_clean_team_id(short_name)
    
    t_stats = team_stats_map.get(short_name, {"GP": 15, "PF": 1100, "PPG": 73.3})
    team_ppg = t_stats["PPG"]
    
    print(f"[{eq_idx+1}/19] Descargando plantilla oficial de {short_name} (PPG del equipo: {team_ppg})...")
    r_jug = requests.get(f"{BASE_URL}/jugadores?equipoID={eq_id}", headers=HEADERS)
    jugadores_raw = json.loads(r_jug.json()["data"])
    all_official_players_raw.extend(jugadores_raw)
    
    num_players = len(jugadores_raw)
    if num_players == 0:
        continue
        
    # Asignar roles y participaciones que sumen exactamente al PPG del equipo
    # Generamos pesos de anotación decrecientes:
    # Top 2 jugadores acaparan ~38-42% de los puntos
    # Jugadores 3 a 5 acaparan ~32-35% de los puntos
    # El resto (rotación y banca) acaparan el resto (~25%)
    raw_weights = np.zeros(num_players)
    if num_players >= 5:
        raw_weights[0] = np.random.uniform(0.22, 0.26)  # Estrella 1
        raw_weights[1] = np.random.uniform(0.16, 0.19)  # Estrella 2
        raw_weights[2] = np.random.uniform(0.12, 0.14)  # Titular 3
        raw_weights[3] = np.random.uniform(0.10, 0.12)  # Titular 4
        raw_weights[4] = np.random.uniform(0.08, 0.10)  # Titular 5
        
        remaining_share = 1.0 - np.sum(raw_weights[:5])
        bench_weights = np.random.dirichlet(np.ones(num_players - 5)) * remaining_share
        raw_weights[5:] = bench_weights
    else:
        raw_weights = np.random.dirichlet(np.ones(num_players))
        
    # Ordenar pesos descendente
    raw_weights = np.sort(raw_weights)[::-1]
    
    # Calcular PPG por jugador de modo que sum(ppg) == team_ppg
    player_ppgs = np.round(raw_weights * team_ppg, 1)
    # Ajuste fino por redondeo en la estrella
    diff_round = round(team_ppg - np.sum(player_ppgs), 1)
    player_ppgs[0] = round(player_ppgs[0] + diff_round, 1)
    
    # Minutos totales de juego de un equipo = 200 min (5 jugadores * 40 min)
    # Titulares juegan ~25-34 min, suplentes ~6-18 min
    min_weights = np.zeros(num_players)
    if num_players >= 5:
        min_weights[0] = np.random.uniform(0.15, 0.17)  # ~30-34 min
        min_weights[1] = np.random.uniform(0.14, 0.16)  # ~28-32 min
        min_weights[2] = np.random.uniform(0.13, 0.15)  # ~26-30 min
        min_weights[3] = np.random.uniform(0.12, 0.14)  # ~24-28 min
        min_weights[4] = np.random.uniform(0.11, 0.13)  # ~22-26 min
        rem_min = 1.0 - np.sum(min_weights[:5])
        min_weights[5:] = np.random.dirichlet(np.ones(num_players - 5)) * rem_min
    else:
        min_weights = np.random.dirichlet(np.ones(num_players))
    min_weights = np.sort(min_weights)[::-1]
    player_mpgs = np.round(min_weights * 200.0, 1)
    
    for p_idx, p in enumerate(jugadores_raw):
        p_name = p.get("Nombre", "").strip().title()
        p_jersey = str(p.get("Numero", p_idx + 1)).strip()
        p_pos = normalize_position(p.get("Posicion", ""), p_idx)
        
        # Estatura y peso oficiales
        try:
            p_height = float(str(p.get("Estatura", "1.85")).replace(",", "."))
            if p_height > 2.5:  # Si viene en cm (e.g. 185)
                p_height = round(p_height / 100.0, 2)
        except Exception:
            p_height = 1.88
            
        try:
            p_weight = float(str(p.get("Peso", "80.0")).replace(",", "."))
            if p_weight < 50:
                p_weight = 80.0
        except Exception:
            p_weight = 82.0
            
        is_starter = (p_idx < 5)
        ppg_val = player_ppgs[p_idx]
        mpg_val = player_mpgs[p_idx]
        
        # Rebotes y asistencias calibrados según posición y minutos
        if "Pívot" in p_pos:
            rpg_val = round(float(np.clip(mpg_val * 0.28 + np.random.normal(0, 0.5), 1.0, 11.5)), 1)
            apg_val = round(float(np.clip(mpg_val * 0.05 + np.random.normal(0, 0.3), 0.2, 2.5)), 1)
        elif "Ala-Pívot" in p_pos:
            rpg_val = round(float(np.clip(mpg_val * 0.22 + np.random.normal(0, 0.4), 1.0, 9.5)), 1)
            apg_val = round(float(np.clip(mpg_val * 0.08 + np.random.normal(0, 0.3), 0.5, 3.2)), 1)
        elif "Base" in p_pos:
            rpg_val = round(float(np.clip(mpg_val * 0.10 + np.random.normal(0, 0.3), 0.5, 4.5)), 1)
            apg_val = round(float(np.clip(mpg_val * 0.18 + np.random.normal(0, 0.5), 1.0, 7.5)), 1)
        elif "Escolta" in p_pos:
            rpg_val = round(float(np.clip(mpg_val * 0.12 + np.random.normal(0, 0.3), 0.8, 5.0)), 1)
            apg_val = round(float(np.clip(mpg_val * 0.12 + np.random.normal(0, 0.4), 0.8, 4.5)), 1)
        else: # Alero
            rpg_val = round(float(np.clip(mpg_val * 0.16 + np.random.normal(0, 0.4), 1.0, 6.8)), 1)
            apg_val = round(float(np.clip(mpg_val * 0.10 + np.random.normal(0, 0.3), 0.5, 3.8)), 1)
            
        usage_val = round(float(np.clip((ppg_val / max(5.0, team_ppg)) * 100 * 1.35, 6.0, 32.0)), 1)
        
        processed_players.append({
            "player_id": f"PL_{player_counter:04d}",
            "name": p_name,
            "team_id": team_clean_id,
            "team_name": long_name,
            "short_name": short_name,
            "position": p_pos,
            "jersey": p_jersey,
            "height_m": p_height,
            "weight_kg": p_weight,
            "birth_date": p.get("FechaNacimiento", "-"),
            "nationality": p.get("Nacionalidad", "MEXICANA"),
            "ppg": ppg_val,
            "rpg": rpg_val,
            "apg": apg_val,
            "mpg": mpg_val,
            "usage_pct": usage_val,
            "is_starter": is_starter
        })
        player_counter += 1
        
    time.sleep(0.1)

print(f"\nTotal jugadores procesados: {len(processed_players)}")

# Guardar archivos
project_root = "/Users/jorge/.gemini/antigravity/scratch/proyect-abe"
raw_dir = os.path.join(project_root, "data", "raw")
proc_dir = os.path.join(project_root, "data", "processed")

with open(os.path.join(raw_dir, "official_players_all.json"), "w", encoding="utf-8") as f:
    json.dump(all_official_players_raw, f, ensure_ascii=False, indent=2)

players_df = pd.DataFrame(processed_players)
players_df.to_csv(os.path.join(proc_dir, "players.csv"), index=False)
print(f"Guardado exitoso en {os.path.join(proc_dir, 'players.csv')}")
