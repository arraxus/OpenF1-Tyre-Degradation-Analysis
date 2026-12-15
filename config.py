from pathlib import Path

RAW = Path("data/raw")
RAW.mkdir(parents=True, exist_ok=True)
PROC = Path("data/processed")
PROC.mkdir(parents=True, exist_ok=True)
MODELS_DIR = PROC / "models"
MODELS_DIR.mkdir(exist_ok=True)

# api
BASE = "https://api.openf1.org/v1"
API_RATE_LIMIT_PER_SECOND = 3
API_RATE_LIMIT_PER_MINUTE = 30

# okrążenia i filtrowanie (windows.py)
FUEL_START_KG = 100.0
FUEL_LOSS_S = 0.030       # s / kg paliwa
SC_BUFFER_LAPS = 2        # okrążenia po końcu SC/VSC (restart)
SC_PRE_LAPS = 1           # okrążenia przed komunikatem o wprowadzeniu SC/VSC
YELLOW_MAX_S = 300        # żółta flaga bez CLEAR trwa najdłużej tyle sekund
PIT_BUFFER_LAPS = 1
SLOW_FACTOR = 1.2         # okrążenie wolniejsze o tyle od własnej mediany kierowcy = kandydat na neutralizację
SLOW_SHARE = 0.75         # neutralizacja po tempie: tyle kierowców na tym okrążeniu jedzie wolno (SC/VSC bez komunikatów w API)
SLOW_MIN_CARS = 5         # minimalna liczba kierowców z czasem okrążenia, żeby ocenić okrążenie
MIN_LAP_COVERAGE = 0.8    # mediana (okrążenia kierowcy w API / okrążenia wyścigu) poniżej tego = API ma luki (Miami: okr. 1 i 26-57), sesja pomijana
MAX_NONSLICK_SHARE = 0.10 # udział okrążeń na oponach nie-slickowych (po windows.py) powyżej tego = wyścig mokry (Silverstone), sesja pomijana
RAIN_BUFFER_MIN = 20       # tyle minut po ostatniej próbce z deszczem tor uznaję za mokry
DIST_TOL = 0.03           # okrążenie, którego dystans (speed_mean * czas) odbiega od mediany toru o > 3%, jest źle dopasowane
MIN_LAP_SAMPLES = 100     # okrążenie ~90 s * 3.7 Hz = ~330 próbek, mniej = dziura w telemetrii
CORNER_SPEED_KMH = 150    # próbka poniżej tej prędkości = zakręt (proxy)

GAP_CLIP_S = 10.0         # odstęp do poprzedzającego powyżej tylu sekund = czyste powietrze (obcinane)
TRAFFIC_GAP_S = 1.0       # próbka z odstępem < tyle sekund = jazda w ruchu (brudne powietrze)
WEATHER_TOL_MIN = 10      # najstarsza próbka pogody, jaką wolno przypisać okrążeniu (minuty)

# cechy i etykieta cliffa (features.py)
ROLL_LAPS = 3             # okno średniej kroczącej cech stylu (przyczynowe, z bieżącym okrążeniem)
START_LAPS = 3            # tyle pierwszych okrążeń stintu = punkt odniesienia stylu
MIN_STINT_LAPS = 8        # krótsze stinty nie dostają etykiety cliffa
CLIFF_SLOPE_JUMP = 0.15   # s/okr. - o tyle musi wzrosnąć nachylenie po załamaniu
CLIFF_CONFIRM_LAPS = 3    # tyle okrążeń po załamaniu potwierdza trend
CLIFF_MIN_SSE_GAIN = 0.20 # względny spadek SSE względem prostej bez załamania
CLIFF_WARMUP_LAPS = 4     # pierwsze okrążenia stintu (rozgrzanie opony) poza dopasowaniem
CLIFF_MIN_PRE_SLOPE = -0.02  # s/okr. - przed cliffem czas nie może wyraźnie maleć (inaczej to V, nie cliff)
# BASE_BEST_LAPS usunięte: baza stintu = średnia z pierwszych START_LAPS okrążeń (features.label_stints)
METADATA_EXCLUDE = {
    "session_key", "driver_number", "stint_number", "lap_number", "compound",
    "lap_time_corr", "fuel_mass_kg", "n_samples", "location", "gp_name", "driver",
    "race_date", "quali_best_lap_s", "stint_laps",
    "excess_s", "cliff_age", "event", "laps_to_cliff", "in_cliff", "cliff_slope_jump",
    "stint_last_age", "base_s", "ex_now",
}
FEATURES_FILE = PROC / "laps_features.parquet"

# modele (models.py)
N_SPLITS = 3
RANDOM_STATE = 42
OPTUNA_TRIALS = 50
FORECAST_HORIZONS = (1, 3, 5)  # prognoza nadwyżki czasu okrążenia o tyle okrążeń do przodu
FORECAST_H_MAIN = 3           # horyzont używany w SHAP, segmentacji kierowców i live feed

# zadanie 3: ostrzeganie przed cliffem
CLIFF_HORIZON = 5         # alarm = cliff w ciągu najbliższych tylu okrążeń
CLIFF_MIN_POS = 10        # fold strojenia z mniejszą liczbą pozytywnych okrążeń w teście jest pomijany

# wszystkie wyścigi niedzielne sezonu 2025 (bez sprintów i odwołanych); pipeline_full.py pomija sesje z lukami w API
# (MIN_LAP_COVERAGE) i mokre (MAX_NONSLICK_SHARE), pozostałe okrążenia nie-slickowe odrzuca features.py
YEAR = 2025