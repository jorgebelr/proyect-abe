"""
scheduled_sync.py
Módulo de recolección y actualización programada para la Liga ABE.
Permite ejecutar la sincronización automática de forma autónoma:
- Ejecución única (para crontab o pipelines CI/CD).
- Modo daemon / scheduler: se ejecuta diariamente a una hora configurada (ej. 06:00 hrs).
"""

import os
import sys
import time
import logging
import argparse
from datetime import datetime, timedelta

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
sys.path.append(BASE_DIR)

from src.scrapers.abe_official_sync import sync_all_official_data
from src.scrapers.genius_sports_sync import sync_all_genius_rosters


def run_full_sync():
    """Ejecuta la recolección integral de partidos, clasificaciones y plantillas Genius Sports."""
    start_time = datetime.now()
    successful = True
    print(f"\n=======================================================")
    print(f"[{start_time.strftime('%Y-%m-%d %H:%M:%S')}] Iniciando sincronización programada...")
    print(f"=======================================================")
    
    try:
        print("\n1/2 Sincronizando partidos y resultados oficiales de abemexico.org...")
        sync_all_official_data()
    except Exception as e:
        successful = False
        print(f"Error al sincronizar partidos: {e}")
        logging.exception("Falló la sincronización de partidos y datos oficiales.")
        
    try:
        print("\n2/2 Sincronizando plantillas y estadísticas avanzadas de Genius Sports...")
        sync_all_genius_rosters()
    except Exception as e:
        successful = False
        print(f"Error al sincronizar plantillas Genius Sports: {e}")
        logging.exception("Falló la sincronización de plantillas Genius Sports.")
        
    end_time = datetime.now()
    duration = (end_time - start_time).total_seconds()
    result = "completada correctamente" if successful else "completada con errores"
    print(f"\n[{end_time.strftime('%Y-%m-%d %H:%M:%S')}] Sincronización {result} en {duration:.1f} segundos.")
    print(f"=======================================================\n")
    return successful


def data_is_stale(max_age_hours=24):
    """Indica si falta algún dataset procesado o si ya superó su antigüedad máxima."""
    now = time.time()
    paths = [
        os.path.join(PROCESSED_DIR, filename)
        for filename in ("teams.csv", "matches.csv", "players.csv")
    ]
    return any(
        not os.path.exists(path) or (now - os.path.getmtime(path)) >= max_age_hours * 3600
        for path in paths
    )


def run_daily_scheduler(target_hour=6, target_minute=0):
    """
    Sincroniza los datos vencidos al iniciar y, después, una vez al día a la hora configurada.
    """
    print(f"Iniciando servicio de recolección diaria programada a las {target_hour:02d}:{target_minute:02d} hrs.")
    if data_is_stale():
        run_full_sync()

    while True:
        now = datetime.now()
        next_run = now.replace(hour=target_hour, minute=target_minute, second=0, microsecond=0)
        if next_run <= now:
            next_run += timedelta(days=1)
        time.sleep((next_run - now).total_seconds())
        run_full_sync()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sincronizador programado Liga ABE")
    parser.add_argument("--daemon", action="store_true", help="Ejecutar en bucle permanente diario")
    parser.add_argument("--hour", type=int, default=6, help="Hora de ejecución diaria (0-23)")
    parser.add_argument("--minute", type=int, default=0, help="Minuto de ejecución diaria (0-59)")
    args = parser.parse_args()
    
    if args.daemon:
        run_daily_scheduler(args.hour, args.minute)
    else:
        run_full_sync()
