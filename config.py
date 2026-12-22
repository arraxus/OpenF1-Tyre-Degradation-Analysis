from pathlib import Path

RAW = Path("data/raw")
PROC = Path("data/processed")
MODELS_DIR = PROC / "models"
for d in (RAW, PROC, MODELS_DIR):
    d.mkdir(parents=True, exist_ok=True)
FEATURES_FILE = PROC / "laps_features.parquet"
YEAR = 2025

# API OpenF1
BASE = "https://api.openf1.org/v1"
API_RATE_LIMIT_PER_SECOND = 3
API_RATE_LIMIT_PER_MINUTE = 30

# paliwo i filtry okrążeń (windows.py, pipeline_full.py)
FUEL_START_KG = 100.0
FUEL_LOSS_S = 0.030        # s/kg
SC_PRE_LAPS = 1            # okrążenia przed SC/VSC
SC_BUFFER_LAPS = 2         # okrążenia po SC/VSC (restart)
PIT_BUFFER_LAPS = 1
YELLOW_MAX_S = 300         # żółta flaga bez CLEAR trwa najdłużej tyle
SLOW_FACTOR = 1.2          # neutralizacja po tempie: okrążenie > 1,2 x mediana kierowcy...
SLOW_SHARE = 0.75          # ...u co najmniej 75% kierowców (SC/VSC bez komunikatów w API)
SLOW_MIN_CARS = 5
MIN_LAP_COVERAGE = 0.8     # mniejsze pokrycie okrążeń w API = sesja pominięta (Miami)
MAX_NONSLICK_SHARE = 0.10  # więcej okrążeń na oponach nie-slick = wyścig mokry, pominięty
RAIN_BUFFER_MIN = 20       # tor mokry jeszcze tyle minut po ostatnim deszczu
DIST_TOL = 0.03            # speed_mean * czas odbiega od mediany toru o > 3% = zła telemetria
MIN_LAP_SAMPLES = 100      # ~330 próbek na okrążenie, mniej = dziura w telemetrii
CORNER_SPEED_KMH = 150     # próbka wolniejsza = zakręt
GAP_CLIP_S = 10.0          # odstęp > 10 s = czyste powietrze
TRAFFIC_GAP_S = 1.0        # odstęp < 1 s = jazda w ruchu
WEATHER_TOL_MIN = 10       # najstarsza próbka pogody przypisywana okrążeniu

# cechy i klif (features.py)
ROLL_LAPS = 3              # średnia krocząca, z bieżącym okrążeniem
START_LAPS = 3             # okrążenia bazy stintu (cechy *_dstart, ex_*, excess_s)
BASE_FIRST = 0             # pierwsze okrążenie bazy (0 = pierwsze zachowane); baza = okrążenia BASE_FIRST..START_LAPS-1
BASE_AGG = "mean"          # mean / median / min z okrążeń bazy (warianty w sensitivity.py)
BASE_MAX_SPAN = 4          # okrążenia bazy rozrzucone na więcej niż tyle okrążeń wieku = stint odpada
MIN_STINT_LAPS = 8
CLIFF_SLOPE_JUMP = 0.15    # s/okr., minimalny wzrost nachylenia
CLIFF_MIN_PRE_SLOPE = -0.02  # przed klifem czas nie może wyraźnie maleć
CLIFF_CONFIRM_LAPS = 3     # okrążenia po klifie potwierdzające trend
CLIFF_MIN_SSE_GAIN = 0.20  # względny spadek SSE wobec jednej prostej
CLIFF_WARMUP_LAPS = 4      # rozgrzewanie opony, poza dopasowaniem
CLIFF_MIN_LEVEL = None     # s; jeśli liczba: średni czas po klifie >= baza + tyle i > mediana sprzed klifu (wariant 0.3)

# modele (models.py)
N_SPLITS = 3
RANDOM_STATE = 42
OPTUNA_TRIALS = 50
FORECAST_HORIZONS = (1, 3, 5)
FORECAST_H_MAIN = 3        # horyzont do SHAP i odtworzenia stintów
CLIFF_HORIZON = 5          # alarm = klif w ciągu tylu okrążeń
CLIFF_MIN_POS = 10         # fold strojenia z mniejszą liczbą pozytywnych w teście odpada
ALARM_MAX_FA = 0.05        # drugi próg alarmu: najwyżej 5 fałszywych alarmów na 100 okrążeń bez klifu (foldy strojenia)
