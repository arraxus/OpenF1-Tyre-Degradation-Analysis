from pathlib import Path

RAW = Path("data/raw")
RAW.mkdir(parents=True, exist_ok=True)
PROC = Path("data/processed")
PROC.mkdir(parents=True, exist_ok=True)

# api
BASE = "https://api.openf1.org/v1"
API_RATE_LIMIT_PER_SECOND = 3
API_RATE_LIMIT_PER_MINUTE = 30

# okna i filtrowanie (windows.py)
WINDOW_SEC = 10
FUEL_START_KG = 100.0
FUEL_LOSS_S = 0.030       # s / kg paliwa
SC_BUFFER_LAPS = 2
PIT_BUFFER_LAPS = 1

# cechy i etykiety (features.py)
CLIFF_THRESHOLD_PCT = 1.5  # stare progi, tylko do naiwnego etykietowania
RISK_THRESHOLD_PCT = 0.5
BRAKE_ENERGY_WINDOW = 6  # liczba okien, przy WINDOW_SEC = 10 to 60 s
LAG_STEPS = 3
METADATA_EXCLUDE = {
    "ts", "date", "session_key", "driver_number", "stint_number",
    "lap_number", "compound", "target", "lap_time_corr",
    "fuel_mass_kg", "n_samples",
    "location", "gp_name", "driver", "race_date", "quali_best_lap_s",
    "gear_mean",  # korelacja ~1 z speed_mean (eda.py)
}

# modele (models.py)
N_SPLITS = 3
RANDOM_STATE = 42
OPTUNA_TRIALS = 50

# wybrane wyścigi
TRACK_MAP = {
    "Sakhir": "Bahrain GP",
    "Imola": "Emilia Romagna GP",
    "Monaco": "Monaco GP",
    "Spa-Francorchamps": "Belgian GP",
    "Zandvoort": "Dutch GP",
    "Monza": "Italian GP",
    "Suzuka": "Japanese GP",
    "Spielberg": "Austrian GP",
    "Silverstone": "British GP",
    "Yas Island": "Abu Dhabi GP",
}
TARGET_GPS = set(TRACK_MAP.values())