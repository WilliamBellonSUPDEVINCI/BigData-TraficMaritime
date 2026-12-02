# Échantillon hors ligne (mode fallback)

Permet d'exécuter **tout le pipeline sans réseau ni BigQuery** (`AIS_FORCE_FALLBACK=1`,
ou automatiquement quand une source est indisponible). Régénérable avec
`python scripts/build_sample.py --zip aisdk-2025-02-20.zip`.

| Fichier | Contenu | Origine |
|---|---|---|
| `dma_positions_sample.parquet` | Positions AIS du 20/02/2025, 00:00 → 23:00 UTC, zone des détroits danois, cargos / tankers / passagers, 1 position par minute et par navire (schéma `ais_raw.positions_hist`) | **Données réelles** DMA (`aisdk-2025-02-20.zip`) |
| `aisstream_sample.jsonl.gz` | Dernière heure (23:00 → 24:00 UTC) du même fichier, **non sous-échantillonnée**, au format JSON des messages AISStream (`PositionReport` + un `ShipStaticData` par navire) | Reconstruit depuis la DMA : **pas une capture AISStream** |
| `weather_sample.parquet` | Hauteur des vagues, houle, vent, heure par heure, grille de 0,5° | **Données réelles** Open-Meteo (Marine + Archive ERA5) |
| `sample_stats.json` | Volumétrie avant / après filtrage | — |

Conditions d'utilisation : données AIS © Danish Maritime Authority (réutilisation libre avec mention
de la source) ; météo © Open-Meteo, licence CC BY 4.0.
