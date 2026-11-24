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
import argparse
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(BASE_DIR)

from src.scrapers.abe_official_sync import sync_all_official_data
from src.scrapers.genius_sports_sync import sync_all_genius_rosters


def run_full_sync():
    """Ejecuta la recolección integral de partidos, clasificaciones y plantillas Genius Sports."""
    start_time = datetime.now()
    print(f"\n=======================================================")
    print(f"[{start_time.strftime('%Y-%m-%d %H:%M:%S')}] Iniciando sincronización programada...")
    print(f"=======================================================")
    
    # 1. Partidos, calendario y tabla de posiciones oficial
    try:
        print("\n1/2 Sincronizando partidos y resultados oficiales de abemexico.org...")
        sync_all_official_data()
    except Exception as e:
        print(f"⚠️ Error al sincronizar partidos: {e}")
        
    # 2. Plantillas oficiales y estadísticas avanzadas de Genius Sports
    try:
        print("\n2/2 Sincronizando plantillas y estadísticas avanzadas de Genius Sports...")
        sync_all_genius_rosters()
    except Exception as e:
        print(f"⚠️ Error al sincronizar plantillas Genius Sports: {e}")
        
    end_time = datetime.now()
    duration = (end_time - start_time).total_seconds()
    print(f"\n[{end_time.strftime('%Y-%m-%d %H:%M:%S')}] Sincronización completada en {duration:.1f} segundos.")
    print(f"=======================================================\n")


def run_daily_scheduler(target_hour=6, target_minute=0):
    """
    Ejecuta un bucle continuo que se activa todos los días a la hora especificada.
    Por defecto: 06:00 hrs.
    """
    print(f"Iniciando servicio de recolección diaria programada a las {target_hour:02d}:{target_minute:02d} hrs.")
    print("Presiona Ctrl+C para detener el servicio.")
    
    while True:
        now = datetime.now()
        if now.hour == target_hour and now.minute == target_minute:
            run_full_sync()
            # Esperar 65 segundos para no ejecutar dos veces en el mismo minuto
            time.sleep(65)
        else:
            # Comprobar cada 30 segundos
            time.sleep(30)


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
