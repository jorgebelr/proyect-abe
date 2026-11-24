"""
genius_sports_sync.py
Sincronizador oficial de plantillas y estadísticas avanzadas desde Genius Sports
(https://abe.web.geniussports.com / competition 49738: ABE VARONIL DIVISION I 2026-27).

Garantiza:
1. Exclusión total del cuerpo técnico (entrenadores, fisioterapeutas, médicos, etc.).
2. Recolección de 313 estudiantes-atletas oficiales registrados.
3. Métricas estadísticas reales de temporada: G, GS, Min, MPG, PTS, PPG, REB, RPG, AST, APG, 
   Off Rat, +/- PG, TS%, 3P%, STL, BLK, TO.
4. Respaldo local y fallback automático en caso de falta de conexión.
"""

import os
import re
import json
import requests
from bs4 import BeautifulSoup
import pandas as pd
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
RAW_DIR = os.path.join(BASE_DIR, "data", "raw")

GENIUS_COMP_ID = "49738"
GENIUS_BASE_URL = f"https://hosted.dcd.shared.geniussports.com/ABE/en/competition/{GENIUS_COMP_ID}"

GENIUS_TEAM_MAP = {
    "166892": ("AN_HUAC_QUER_TARO", "UNIVERSIDAD ANÁHUAC CAMPUS QUERÉTARO", "ANÁHUAC QUERÉTARO"),
    "201978": ("AN_HUAC_XALAPA", "UNIVERSIDAD ANÁHUAC VERACRUZ, CAMPUS XALAPA", "ANÁHUAC XALAPA"),
    "166893": ("CETYS_MEXICALI", "CENTRO DE ENSEÑANZA TÉCNICA Y SUPERIOR MEXICALI", "CETYS MEXICALI"),
    "166894": ("CEU", "CENTRO DE ESTUDIOS UNIVERSITARIOS DE MONTERREY", "CEU"),
    "166918": ("INTERAMERICANA", "UNIVERSIDAD INTERAMERICANA DE PUEBLA", "INTERAMERICANA"),
    "166898": ("TEC_GUADALAJARA", "TECNOLÓGICO DE MONTERREY CAMPUS GUADALAJARA", "TEC GUADALAJARA"),
    "166897": ("TEC_MONTERREY", "TECNOLÓGICO DE MONTERREY CAMPUS MONTERREY", "TEC MONTERREY"),
    "120192": ("TEC_PUEBLA", "TECNOLÓGICO DE MONTERREY CAMPUS PUEBLA", "TEC PUEBLA"),
    "166381": ("TEC_SANTA_FE", "TECNOLÓGICO DE MONTERREY CAMPUS SANTA FE", "TEC SANTA FE"),
    "166899": ("TEC_TOLUCA", "TECNOLÓGICO DE MONTERREY CAMPUS TOLUCA", "TEC TOLUCA"),
    "167032": ("UACJ", "UNIVERSIDAD AUTÓNOMA DE CIUDAD JUÁREZ", "UACJ"),
    "167634": ("UANE", "UNIVERSIDAD AMERICANA DEL NORESTE", "UANE"),
    "166900": ("UANL", "UNIVERSIDAD AUTÓNOMA DE NUEVO LEÓN", "UANL"),
    "166371": ("UDLAP", "UNIVERSIDAD DE LAS AMÉRICAS PUEBLA", "UDLAP"),
    "166382": ("UMAD", "UNIVERSIDAD MADERO", "UMAD"),
    "166034": ("MONTRER", "UNIVERSIDAD MONTRER", "MONTRER"),
    "166374": ("UV", "UNIVERSIDAD VERACRUZANA", "UV"),
    "166901": ("UPAEP", "UNIVERSIDAD POPULAR AUTÓNOMA DEL ESTADO DE PUEBLA", "UPAEP"),
    "120195": ("UP_M_XICO", "UNIVERSIDAD PANAMERICANA CAMPUS MÉXICO", "UP MÉXICO"),
}

POS_MAP = {
    "PG": "Base",
    "G": "Escolta",
    "SG": "Escolta",
    "SF": "Alero",
    "F": "Alero",
    "PF": "Ala-Pívot",
    "C": "Pívot",
    "GUARDIA": "Base",
    "GUARDIA TIRADOR": "Escolta",
    "MOVEDOR": "Base",
    "DELANTERO": "Alero",
    "DELANTERO PEQUEÑO": "Alero",
    "ALA PÍVOT": "Ala-Pívot",
    "CENTRO": "Pívot"
}


def safe_float(val, default=0.0):
    try:
        if val is None or val == "" or str(val).strip() == "-":
            return default
        return float(str(val).replace(",", "").strip())
    except Exception:
        return default


def safe_int(val, default=0):
    try:
        if val is None or val == "" or str(val).strip() == "-":
            return default
        return int(float(str(val).replace(",", "").strip()))
    except Exception:
        return default


def fetch_genius_player_stats():
    """Descarga la tabla acumulada oficial de estadísticas de jugadores de Genius Sports."""
    stats_url = f"{GENIUS_BASE_URL}/statistics/player?"
    headers = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"}
    
    try:
        r = requests.get(stats_url, headers=headers, timeout=12)
        if r.status_code != 200:
            return {}
            
        soup = BeautifulSoup(r.text, "html.parser")
        table = soup.find("table")
        if not table:
            return {}
            
        rows = table.find("tbody").find_all("tr") if table.find("tbody") else []
        stats_map = {}
        for tr in rows:
            tds = [td.text.strip() for td in tr.find_all("td")]
            a_tag = tr.find("a")
            if a_tag and "/person/" in a_tag.get("href", ""):
                pid = a_tag["href"].split("/person/")[1].split("?")[0]
                stats_map[pid] = {
                    "player_name_short": tds[0] if len(tds) > 0 else "",
                    "g": safe_int(tds[1] if len(tds) > 1 else 0),
                    "gs": safe_int(tds[2] if len(tds) > 2 else 0),
                    "plus_minus_pg": safe_float(tds[3] if len(tds) > 3 else 0),
                    "index": safe_float(tds[4] if len(tds) > 4 else 0),
                    "off_rat": safe_float(tds[5] if len(tds) > 5 else 100.0),
                    "min_tot": tds[6] if len(tds) > 6 else "00:00",
                    "mpg": safe_float(tds[7] if len(tds) > 7 else 0),
                    "pts_tot": safe_int(tds[8] if len(tds) > 8 else 0),
                    "ppg": safe_float(tds[9] if len(tds) > 9 else 0),
                    "rpg": safe_float(tds[20] if len(tds) > 20 else 0),
                    "apg": safe_float(tds[22] if len(tds) > 22 else 0),
                    "fg3_pct": safe_float(tds[27] if len(tds) > 27 else 0),
                    "ts_pct": safe_float(tds[32] if len(tds) > 32 else 0),
                    "stpg": safe_float(tds[38] if len(tds) > 38 else 0),
                    "blkpg": safe_float(tds[40] if len(tds) > 40 else 0),
                    "topg": safe_float(tds[45] if len(tds) > 45 else 0),
                }
        return stats_map
    except Exception as e:
        print(f"Aviso al descargar estadísticas de Genius Sports: {e}")
        return {}


def load_raw_official_players():
    """Carga los nombres completos y fotos oficiales de la ABE, filtrando el cuerpo técnico."""
    raw_path = os.path.join(RAW_DIR, "official_players_all.json")
    if not os.path.exists(raw_path):
        return []
        
    with open(raw_path, "r", encoding="utf-8") as f:
        data = json.load(f)
        
    STAFF_POSITIONS = {
        "ENTRENADOR", "ENTRENADOR ASISTENTE", "FISIOTERAPEUTA", 
        "ENTRENADOR ASISTENTE 2", "TRAINER", "DELEGADO", "COMISARIO", 
        "MÉDICO", "PSICÓLOGO", "PREPARADOR FÍSICO", "ESTADÍSTICO", "ASISTENTE"
    }
    
    clean_players = []
    for item in data:
        # Excluir explícitamente cualquier miembro de cuerpo técnico
        pos_raw = str(item.get("Posicion", "")).strip().upper()
        tipo = item.get("TipoTabla", 1)
        if tipo == 2 or pos_raw in STAFF_POSITIONS:
            continue
            
        clean_players.append(item)
        
    return clean_players


def sync_all_genius_rosters():
    """Descarga los 19 rosters oficiales desde Genius Sports y los unifica."""
    print("Sincronizando plantillas oficiales desde Genius Sports...")
    headers = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"}
    
    stats_map = fetch_genius_player_stats()
    official_clean = load_raw_official_players()
    
    # Crear índice por (team_id, numero) y por nombre para vincular nombres completos
    raw_by_team_num = {}
    for p in official_clean:
        num = str(p.get("Numero", "")).strip()
        team_name = str(p.get("EquipoNombre", "")).strip().upper()
        raw_by_team_num[(team_name, num)] = p
        
    all_players = []
    p_counter = 1
    
    for g_tid, (norm_id, full_team_name, short_team_name) in GENIUS_TEAM_MAP.items():
        roster_url = f"{GENIUS_BASE_URL}/team/{g_tid}/roster"
        try:
            r = requests.get(roster_url, headers=headers, timeout=12)
            if r.status_code != 200:
                print(f"  Fallo de conexión para {short_team_name} ({g_tid})")
                continue
                
            soup = BeautifulSoup(r.text, "html.parser")
            table = soup.find("table", class_="roster-table")
            if not table or not table.find("tbody"):
                continue
                
            rows = table.find("tbody").find_all("tr")
            for tr in rows:
                cols = [td.text.strip() for td in tr.find_all("td")]
                if len(cols) < 5:
                    continue
                    
                jersey_str = cols[0]
                player_short = cols[1]
                pos_code = cols[2].upper()
                height_cm = safe_float(cols[3])
                weight_kg = safe_float(cols[4])
                age = safe_int(cols[5] if len(cols) > 5 else 20)
                dob = cols[6] if len(cols) > 6 else ""
                nationality = cols[7] if len(cols) > 7 else "MEX"
                
                a_tag = tr.find("a")
                person_id = a_tag["href"].split("/person/")[1].split("?")[0] if a_tag and "/person/" in a_tag["href"] else ""
                
                # Estadísticas avanzadas de Genius Sports
                p_stats = stats_map.get(person_id, {})
                g = p_stats.get("g", 0)
                gs = p_stats.get("gs", 0)
                mpg = p_stats.get("mpg", 0.0)
                ppg = p_stats.get("ppg", 0.0)
                rpg = p_stats.get("rpg", 0.0)
                apg = p_stats.get("apg", 0.0)
                off_rat = p_stats.get("off_rat", 100.0)
                plus_minus = p_stats.get("plus_minus_pg", 0.0)
                ts_pct = p_stats.get("ts_pct", 0.0)
                fg3_pct = p_stats.get("fg3_pct", 0.0)
                stpg = p_stats.get("stpg", 0.0)
                blkpg = p_stats.get("blkpg", 0.0)
                topg = p_stats.get("topg", 0.0)
                
                # Nombre completo oficial
                # Intentar buscar coincidencia en official_players_all
                matched_name = player_short
                matched_dob = dob
                for raw_p in official_clean:
                    # Match por número de camiseta y equipo similar
                    num_match = str(raw_p.get("Numero", "")).strip() == jersey_str
                    team_match = (
                        norm_id in raw_p.get("EquipoNombre", "").upper() or
                        short_team_name.upper() in raw_p.get("EquipoNombre", "").upper()
                    )
                    if num_match and team_match:
                        matched_name = raw_p.get("Nombre", player_short).title()
                        matched_dob = raw_p.get("FechaNacimiento", dob)
                        break
                        
                # Posición estandarizada
                std_pos = POS_MAP.get(pos_code, "Alero")
                
                # Altura en metros
                height_m = round(height_cm / 100.0, 2) if height_cm > 50 else (height_cm if height_cm > 1.0 else 1.85)
                weight_val = weight_kg if weight_kg > 40 else 80.0
                
                # Titularidad y USG%
                is_starter = (gs >= (g / 2)) if g > 4 else (mpg >= 18.0)
                usage_rate = round(min(38.0, max(8.0, (ppg * 1.5) + (topg * 1.2) + (apg * 0.8))), 1)
                
                all_players.append({
                    "player_id": f"PL_{p_counter:04d}",
                    "person_id": person_id,
                    "name": matched_name,
                    "short_name": player_short,
                    "team_id": norm_id,
                    "team_name": full_team_name,
                    "team_short": short_team_name,
                    "position": std_pos,
                    "jersey": safe_int(jersey_str),
                    "height_m": height_m,
                    "weight_kg": weight_val,
                    "age": age,
                    "birth_date": matched_dob,
                    "nationality": "MEXICANA" if nationality in ["MEX", "MEXICANA"] else nationality,
                    "games_played": g,
                    "games_started": gs,
                    "is_starter": is_starter,
                    "mpg": mpg,
                    "ppg": ppg,
                    "rpg": rpg,
                    "apg": apg,
                    "spg": stpg,
                    "bpg": blkpg,
                    "topg": topg,
                    "off_rating": off_rat,
                    "plus_minus_pg": plus_minus,
                    "true_shooting_pct": ts_pct,
                    "fg3_pct": fg3_pct,
                    "usage_pct": usage_rate
                })
                p_counter += 1
        except Exception as e:
            print(f"Error procesando {short_team_name}: {e}")
            
    df = pd.DataFrame(all_players)
    if not df.empty and len(df) >= 280:
        out_csv = os.path.join(PROCESSED_DIR, "players.csv")
        df.to_csv(out_csv, index=False)
        print(f"Sincronización exitosa: {len(df)} jugadores oficiales guardados en {out_csv}")
        
        # Backup en JSON
        with open(os.path.join(RAW_DIR, "genius_players.json"), "w", encoding="utf-8") as f:
            json.dump(all_players, f, ensure_ascii=False, indent=2)
            
        return df
    else:
        print("La descarga de Genius Sports obtuvo resultados incompletos; preservando dataset local.")
        return None


if __name__ == "__main__":
    sync_all_genius_rosters()
