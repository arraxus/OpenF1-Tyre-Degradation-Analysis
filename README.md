# OpenF1 Tyre Degradation Analysis
Modelowanie degradacji opon w wyścigach F1 2025 na podstawie telemetrii z OpenF1 (wszystkie niedzielne wyścigi sezonu 2025, tylko ten sezon; okrążenia na oponach innych niż slick odrzucane). Jednostką analizy jest okrążenie w stincie.
Cel: nadwyżka czasu okrążenia `excess_s` (czas po korekcie paliwa minus średnia 3 pierwszych zachowanych okrążeń stintu; te 3 okrążenia nie mają celu).
Dwa zadania: (1) prognoza nadwyżki h okrążeń do przodu (h = 1, 3, 5), (2) ostrzeganie przed cliffem (klasyfikacja: cliff w ciągu najbliższych 5 okrążeń).
Cechy otoczenia: temperatura toru (`weather`) i odstęp do poprzedzającego (`intervals`).
Pytanie badawcze: ile telemetria dokłada ponad wiek opony, mieszankę i ostatnie tempo.

## Kolejność uruchamiania
Wszystko naraz: `python run_all.py` (pełny log w `data/processed/console_output.txt`). Albo po kolei:
1. `config.py` - ścieżki i parametry (nic się nie odpala)
2. `python pipeline_full.py` - pobranie danych (cache w `data/raw`; `intervals` to jedno zapytanie na kierowcę, pierwsze uruchomienie po tej zmianie trwa kilkanaście minut), filtrowanie okrążeń, cechy, etykieta cliffa -> `data/processed/laps_features.parquet`; tabele diagnostyczne: `diag_rejections.csv` (powody odrzuceń z `windows.py`), `diag_features.csv` (okrążenia i stinty per GP po `features.py`), `diag_sessions_skipped.csv` (pominięte sesje i powód). Pomijane są sesje, w których API ma luki w okrążeniach (mediana z liczby okrążeń kierowcy / okrążeń wyścigu < `MIN_LAP_COVERAGE`, tak jest w Miami: okr. 1 i 26-57) oraz mokre (udział okrążeń na oponach nie-slickowych > `MAX_NONSLICK_SHARE`, tak jest w Silverstone); neutralizacje bez komunikatów w `race_control` (Spa) wykrywane są po tempie (>= `SLOW_SHARE` kierowców wolniejszych niż `SLOW_FACTOR` x własna mediana), a oznaczone okrążenia wypisuje log
3. `python eda.py` - etykieta cliffa na stintach, wrażliwość progu, krzywa Kaplana-Meiera (`cliff_km.png`), kontrola dystansu `speed_mean * czas`, wykresy
4. `python models.py` - zadania 1-2: XGBoost + Optuna na zestawach cech, modele pomocnicze (Ridge, MLP, drzewo), bootstrap po stintach; tabele `results_all.csv`, `results_diffs.csv`, `results_cliff.csv`, `results_cliff_diffs.csv`, `hyperparams.csv`
5. `python plots.py` - dodatkowe wykresy (wymaga kroku 4): degradacja wg mieszanki, macierz korelacji, forest plot różnic MAE, MAE vs horyzont, prognoza vs rzeczywistość i residua, krzywe PR i kalibracja cliffa
6. `python shap_analysis.py` - SHAP (beeswarm i słupkowy), live feed i wykres ostrzeżeń przed cliffem na wyścigach spoza treningu; stinty dobierane deterministycznie (w każdej mieszance stint o medianie wieku cliffa / długości)

## Pliki
- `config.py` - stałe i ustawienia
- `rate_limiter.py`, `data_download.py` - zapytania do OpenF1 z limitem i cache
- `windows.py` - korekta paliwowa, odrzucanie okrążeń (out/in-lap, pit, SC/VSC, żółte flagi, deszcz), cechy stylu jazdy z okrążenia
- `features.py` - cechy przyczynowe, etykieta cliffa (regresja kawałkami), ramka prognozy
- `pipeline_full.py`, `eda.py`, `models.py`, `plots.py`, `shap_analysis.py`, `run_all.py`

## Wymagania
- Python 3.13+
- `pip install -r requirements.txt`

## Wyniki
Wykresy, tabele CSV i reguły drzewa trafiają do `data/processed`; modele (`xgb_<zadanie>_<zestaw>.json`) i `feature_sets.json` do `data/processed/models`.