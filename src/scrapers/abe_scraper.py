"""
abe_scraper.py
Punto de entrada para la sincronización y extracción de datos oficiales de la Liga ABE.
"""
from src.scrapers.abe_official_sync import sync_all_official_data

if __name__ == "__main__":
    sync_all_official_data()
