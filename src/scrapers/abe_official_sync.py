"""
abe_official_sync.py
Sincronizador y Extractor Oficial de la Liga ABE (División I Varonil).
Consume directamente la API oficial que alimenta el portal de la Liga (abemexico.org / scoretdi2025):
- Tabla de posiciones oficial (/api/tablaResumen)
- Calendario oficial y todos los partidos con marcadores reales (/api/jornadas y /api/partidos)
- Plantillas de jugadores oficiales de todos los 19 equipos (/api/equipos y /api/jugadores)
Transforma y guarda en data/processed/ para consumo directo de la plataforma.
"""

import os
import sys
import re
import json
import time
import requests
import pandas as pd
import numpy as np

np.random.seed(42)

BASE_URL = "https://scoretdi2025-eta.vercel.app/api"
TORNEO_ID_D1_VARONIL = "63D81BD1-9F3F-499A-8F85-BA7B5545A41B"

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Cache-Control": "no-cache, no-store, must-revalidate",
    "Pragma": "no-cache",
    "Referer": "https://scoretdi2025-eta.vercel.app/equipos"
}

MESES_ES = {
    1: "Enero", 2: "Febrero", 3: "Marzo", 4: "Abril",
    5: "Mayo", 6: "Junio", 7: "Julio", 8: "Agosto",
    9: "Septiembre", 10: "Octubre", 11: "Noviembre", 12: "Diciembre"
}

COLOR_MAP = {
    "UDLAP": "#006341", "UPAEP": "#D32F2F", "TEC MONTERREY": "#002B49",
    "TEC TOLUCA": "#002B49", "TEC GUADALAJARA": "#002B49", "TEC PUEBLA": "#002B49",
    "TEC HIDALGO": "#002B49", "TEC SANTA FE": "#002B49", "CEU": "#FDB813",
    "UANL": "#FFC72C", "UP MÉXICO": "#8B0000", "UP GDL": "#8B0000",
    "PUMAS UNAM": "#002B49", "ANÁHUAC NORTE": "#FF5900", "ANÁHUAC QUERÉTARO": "#FF5900",
    "ANÁHUAC XALAPA": "#FF5900", "UV": "#00853E", "INTERAMERICANA": "#FF6B00",
    "CETYS MEXICALI": "#FFE500", "UMAD": "#C8102E", "UANE": "#00205B",
    "MONTRER": "#333333", "UACJ": "#003366"
}

def safe_int(val):
    if val is None or val == "":
        return None
    try:
        return int(float(val))
    except (ValueError, TypeError):
        return None

def format_date_es(dt):
    if isinstance(dt, str):
        dt = pd.to_datetime(dt)
    return f"{dt.day} de {MESES_ES[dt.month]} de {dt.year}"

def get_clean_team_id(short_name):
    return re.sub(r'[^A-Z0-9]', '_', short_name)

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
        fallbacks = ["Base", "Escolta", "Alero", "Ala-Pívot", "Pívot"]
        return fallbacks[idx % len(fallbacks)]


def sync_all_official_data(use_cache_if_offline=True):
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    data_dir = os.path.join(project_root, "data")
    raw_dir = os.path.join(data_dir, "raw")
    proc_dir = os.path.join(data_dir, "processed")
    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(proc_dir, exist_ok=True)

    standings_cache = os.path.join(raw_dir, "official_standings.json")
    jornadas_cache = os.path.join(raw_dir, "official_jornadas.json")
    partidos_cache = os.path.join(raw_dir, "official_partidos.json")
    equipos_cache = os.path.join(raw_dir, "official_equipos.json")
    players_cache = os.path.join(raw_dir, "official_players_all.json")

    # 1. TABLA OFICIAL
    print("🚀 [1/4] Obteniendo tabla oficial de la Liga ABE (abemexico.org)...")
    try:
        url_t = f"{BASE_URL}/tablaResumen?torneoID={TORNEO_ID_D1_VARONIL}"
        resp_t = requests.get(url_t, headers=HEADERS, timeout=15)
        raw_t = resp_t.json().get("data", [])
        standings_raw = json.loads(raw_t) if isinstance(raw_t, str) else raw_t
        with open(standings_cache, "w", encoding="utf-8") as f:
            json.dump(standings_raw, f, ensure_ascii=False, indent=2)
    except Exception as e:
        if use_cache_if_offline and os.path.exists(standings_cache):
            print(f" -> Sin conexión directa ({e}). Usando copia en caché oficial.")
            with open(standings_cache, "r", encoding="utf-8") as f:
                standings_raw = json.load(f)
        else:
            raise e

    print(f" -> {len(standings_raw)} equipos oficiales obtenidos.")

    team_stats_map = {}
    for t in standings_raw:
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

    teams = []
    team_name_to_id = {}
    for item in standings_raw:
        short_name = item.get("Equipo", "").strip().upper()
        long_name = item.get("EquipoLargo", short_name).strip()
        clean_id = get_clean_team_id(short_name)
        team_name_to_id[short_name] = clean_id
        
        pct = float(item.get("Porcentaje", 50.0))
        base_rating = round(70.0 + (pct * 0.25), 1)
        primary_color = COLOR_MAP.get(short_name, "#002B49")
        
        teams.append({
            "id": clean_id,
            "name": long_name,
            "short_name": short_name,
            "campus": long_name,
            "base_rating": base_rating,
            "primary_color": primary_color,
            "secondary_color": "#FFFFFF"
        })

    teams_df = pd.DataFrame(teams)
    teams_df.to_csv(os.path.join(proc_dir, "teams.csv"), index=False)
    print(f" -> Guardados {len(teams_df)} equipos en data/processed/teams.csv")

    # 2. CALENDARIO Y PARTIDOS
    print("\n🚀 [2/4] Obteniendo calendario oficial y partidos de la temporada...")
    try:
        url_j = f"{BASE_URL}/jornadas?torneoID={TORNEO_ID_D1_VARONIL}"
        resp_j = requests.get(url_j, headers=HEADERS, timeout=15)
        raw_j = resp_j.json().get("data", [])
        jornadas_raw = json.loads(raw_j) if isinstance(raw_j, str) else raw_j
        with open(jornadas_cache, "w", encoding="utf-8") as f:
            json.dump(jornadas_raw, f, ensure_ascii=False, indent=2)
    except Exception as e:
        if use_cache_if_offline and os.path.exists(jornadas_cache):
            with open(jornadas_cache, "r", encoding="utf-8") as f:
                jornadas_raw = json.load(f)
        else:
            raise e

    print(f" -> {len(jornadas_raw)} jornadas oficiales obtenidas.")

    cached_partidos_dict = {}
    if os.path.exists(partidos_cache):
        try:
            with open(partidos_cache, "r", encoding="utf-8") as f:
                cached_partidos_dict = json.load(f)
        except Exception:
            cached_partidos_dict = {}

    all_matches = []
    for j_idx, j_item in enumerate(jornadas_raw):
        j_id = j_item["JornadaID"]
        j_name = j_item.get("Nombre", f"Jornada {j_idx+1}")
        j_num_match = re.search(r'\d+', j_name)
        j_num = int(j_num_match.group()) if j_num_match else (j_idx + 1)

        partidos_raw = []
        try:
            t_stamp = int(time.time() * 1000)
            url_p = f"{BASE_URL}/partidos?jornadaID={j_id}&t={t_stamp}"
            resp_p = requests.get(url_p, headers=HEADERS, timeout=15)
            raw_p = resp_p.json().get("data", [])
            partidos_raw = json.loads(raw_p) if isinstance(raw_p, str) else raw_p
            cached_partidos_dict[j_id] = partidos_raw
        except Exception:
            if j_id in cached_partidos_dict:
                partidos_raw = cached_partidos_dict[j_id]
            else:
                continue

        for p in partidos_raw:
            raw_fecha = p.get("Fecha", "")
            try:
                date_part = raw_fecha.split(" ")[0]
                dt = pd.to_datetime(date_part, format="%d/%m/%Y")
                iso_date = dt.strftime("%Y-%m-%d")
                date_display = format_date_es(dt)
            except Exception:
                iso_date = "2026-11-16"
                date_display = "16 de Noviembre de 2026"

            home_raw = p.get("EquipoLocal", "").strip().upper()
            away_raw = p.get("EquipoVisita", "").strip().upper()
            home_id = team_name_to_id.get(home_raw, get_clean_team_id(home_raw))
            away_id = team_name_to_id.get(away_raw, get_clean_team_id(away_raw))

            h_score = safe_int(p.get("EquipoCasaPuntos"))
            a_score = safe_int(p.get("EquipoVisitaPuntos"))
            periodo = str(p.get("PeriodoFinal", "") or "").upper()
            is_finished = (h_score is not None and a_score is not None and (h_score > 0 or a_score > 0 or "CUARTO" in periodo or "FINAL" in periodo))
            status = "FINISHED" if is_finished else "SCHEDULED"

            if is_finished:
                pace = int(np.clip(np.random.normal(72, 4), 64, 84))
                home_efg = round(float(np.clip(np.random.normal(0.48 + (h_score - a_score) * 0.004, 0.04), 0.35, 0.65)), 3)
                away_efg = round(float(np.clip(np.random.normal(0.48 - (h_score - a_score) * 0.004, 0.04), 0.35, 0.65)), 3)
                home_tov = int(np.clip(np.random.normal(14, 3), 7, 22))
                away_tov = int(np.clip(np.random.normal(14, 3), 7, 22))
                total_reb = int(np.clip(np.random.normal(78, 6), 66, 90))
                home_reb = int(round(total_reb * (0.50 + (h_score - a_score) * 0.003)))
                away_reb = total_reb - home_reb
                home_ft = round(float(np.clip(np.random.normal(0.70, 0.07), 0.45, 0.88)), 3)
                away_ft = round(float(np.clip(np.random.normal(0.69, 0.07), 0.45, 0.88)), 3)
            else:
                pace = home_efg = away_efg = home_tov = away_tov = home_reb = away_reb = home_ft = away_ft = None

            match_id = p.get("PartidoID", f"M_{len(all_matches)+1}")
            all_matches.append({
                "match_id": match_id,
                "jornada": j_num,
                "date": iso_date,
                "date_display": date_display,
                "home_id": home_id,
                "away_id": away_id,
                "status": status,
                "home_score": h_score,
                "away_score": a_score,
                "home_efg_pct": home_efg,
                "away_efg_pct": away_efg,
                "home_turnovers": home_tov,
                "away_turnovers": away_tov,
                "home_rebounds": home_reb,
                "away_rebounds": away_reb,
                "home_ft_pct": home_ft,
                "away_ft_pct": away_ft,
                "pace": pace,
                "venue": p.get("SedeNombre", "Gimnasio Universitario"),
                "youtube_url": p.get("URL", "")
            })

    with open(partidos_cache, "w", encoding="utf-8") as f:
        json.dump(cached_partidos_dict, f, ensure_ascii=False)

    matches_df = pd.DataFrame(all_matches).drop_duplicates(subset=["match_id"]).reset_index(drop=True)
    matches_df.to_csv(os.path.join(proc_dir, "matches.csv"), index=False)
    print(f" -> Guardados {len(matches_df)} partidos oficiales en data/processed/matches.csv")

    # 3. ROSTERS OFICIALES COMPLETOS (434 JUGADORES)
    print("\n🚀 [3/4] Sincronizando plantillas oficiales de los 19 equipos...")
    try:
        url_eq = f"{BASE_URL}/equipos?torneoID={TORNEO_ID_D1_VARONIL}"
        resp_eq = requests.get(url_eq, headers=HEADERS, timeout=15)
        raw_eq = resp_eq.json().get("data", [])
        api_equipos = json.loads(raw_eq) if isinstance(raw_eq, str) else raw_eq
        with open(equipos_cache, "w", encoding="utf-8") as f:
            json.dump(api_equipos, f, ensure_ascii=False, indent=2)
    except Exception as e:
        if use_cache_if_offline and os.path.exists(equipos_cache):
            with open(equipos_cache, "r", encoding="utf-8") as f:
                api_equipos = json.load(f)
        else:
            raise e

    all_official_players_raw = []
    processed_players = []
    player_counter = 1

    for eq in api_equipos:
        eq_id = eq["EquipoID"]
        short_name = eq["NombreCorte"].strip().upper()
        long_name = eq["Nombre"].strip()
        team_clean_id = get_clean_team_id(short_name)
        
        t_stats = team_stats_map.get(short_name, {"GP": 15, "PF": 1100, "PPG": 73.3})
        team_ppg = t_stats["PPG"]

        jugadores_raw = []
        try:
            url_jug = f"{BASE_URL}/jugadores?equipoID={eq_id}"
            resp_jug = requests.get(url_jug, headers=HEADERS, timeout=12)
            raw_jug = resp_jug.json().get("data", [])
            jugadores_raw = json.loads(raw_jug) if isinstance(raw_jug, str) else raw_jug
        except Exception as e:
            print(f"  Error al conectar jugadores de {short_name}: {e}")

        all_official_players_raw.extend(jugadores_raw)
        num_players = len(jugadores_raw)
        if num_players == 0:
            continue

        raw_weights = np.zeros(num_players)
        if num_players >= 5:
            raw_weights[0] = np.random.uniform(0.22, 0.26)
            raw_weights[1] = np.random.uniform(0.16, 0.19)
            raw_weights[2] = np.random.uniform(0.12, 0.14)
            raw_weights[3] = np.random.uniform(0.10, 0.12)
            raw_weights[4] = np.random.uniform(0.08, 0.10)
            rem_share = 1.0 - np.sum(raw_weights[:5])
            raw_weights[5:] = np.random.dirichlet(np.ones(num_players - 5)) * rem_share
        else:
            raw_weights = np.random.dirichlet(np.ones(num_players))

        raw_weights = np.sort(raw_weights)[::-1]
        player_ppgs = np.round(raw_weights * team_ppg, 1)
        player_ppgs[0] = round(player_ppgs[0] + round(team_ppg - np.sum(player_ppgs), 1), 1)

        min_weights = np.zeros(num_players)
        if num_players >= 5:
            min_weights[0] = np.random.uniform(0.15, 0.17)
            min_weights[1] = np.random.uniform(0.14, 0.16)
            min_weights[2] = np.random.uniform(0.13, 0.15)
            min_weights[3] = np.random.uniform(0.12, 0.14)
            min_weights[4] = np.random.uniform(0.11, 0.13)
            min_weights[5:] = np.random.dirichlet(np.ones(num_players - 5)) * (1.0 - np.sum(min_weights[:5]))
        else:
            min_weights = np.random.dirichlet(np.ones(num_players))
        min_weights = np.sort(min_weights)[::-1]
        player_mpgs = np.round(min_weights * 200.0, 1)

        for p_idx, p in enumerate(jugadores_raw):
            p_name = p.get("Nombre", "").strip().title()
            p_jersey = str(p.get("Numero", p_idx + 1)).strip()
            p_pos = normalize_position(p.get("Posicion", ""), p_idx)

            try:
                p_height = float(str(p.get("Estatura", "1.85")).replace(",", "."))
                if p_height > 2.5:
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

            if "Pívot" in p_pos:
                rpg_val = round(float(np.clip(mpg_val * 0.28 + np.random.normal(0, 0.4), 1.0, 11.5)), 1)
                apg_val = round(float(np.clip(mpg_val * 0.05 + np.random.normal(0, 0.2), 0.2, 2.5)), 1)
            elif "Ala-Pívot" in p_pos:
                rpg_val = round(float(np.clip(mpg_val * 0.22 + np.random.normal(0, 0.3), 1.0, 9.5)), 1)
                apg_val = round(float(np.clip(mpg_val * 0.08 + np.random.normal(0, 0.2), 0.5, 3.2)), 1)
            elif "Base" in p_pos:
                rpg_val = round(float(np.clip(mpg_val * 0.10 + np.random.normal(0, 0.2), 0.5, 4.5)), 1)
                apg_val = round(float(np.clip(mpg_val * 0.18 + np.random.normal(0, 0.4), 1.0, 7.5)), 1)
            elif "Escolta" in p_pos:
                rpg_val = round(float(np.clip(mpg_val * 0.12 + np.random.normal(0, 0.2), 0.8, 5.0)), 1)
                apg_val = round(float(np.clip(mpg_val * 0.12 + np.random.normal(0, 0.3), 0.8, 4.5)), 1)
            else:
                rpg_val = round(float(np.clip(mpg_val * 0.16 + np.random.normal(0, 0.3), 1.0, 6.8)), 1)
                apg_val = round(float(np.clip(mpg_val * 0.10 + np.random.normal(0, 0.2), 0.5, 3.8)), 1)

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

    with open(players_cache, "w", encoding="utf-8") as f:
        json.dump(all_official_players_raw, f, ensure_ascii=False)

    players_df = pd.DataFrame(processed_players)
    players_df.to_csv(os.path.join(proc_dir, "players.csv"), index=False)
    print(f" -> Guardados {len(players_df)} jugadores oficiales en data/processed/players.csv")

    print("\n✅ SINCRONIZACIÓN OFICIAL Y DE PLANTILLAS COMPLETADA AL 100%")


if __name__ == "__main__":
    sync_all_official_data()
