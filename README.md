# OpenF1 Tyre Degradation Analysis
Modelowanie degradacji opon w wyścigach F1 2025 na podstawie telemetrii z OpenF1. Jednostką analizy jest okrążenie w stincie.
Cel: nadwyżka czasu okrążenia `excess_s` (czas po korekcie paliwa minus mediana 3 najszybszych okrążeń stintu).
Dwa zadania: (1) bieżąca nadwyżka z cech tego samego okrążenia, (2) prognoza nadwyżki h okrążeń do przodu (h = 1, 3, 5).
Pytanie badawcze: ile telemetria dokłada ponad wiek opony, mieszankę i ostatnie tempo.

## Kolejność uruchamiania
Wszystko naraz: `python run_all.py` (pełny log w `data/processed/console_output.txt`). Albo po kolei:
1. `config.py` - ścieżki i parametry (nic się nie odpala)
2. `python pipeline_full.py` - pobranie danych (cache w `data/raw`), filtrowanie okrążeń, cechy, etykieta cliffa -> `data/processed/laps_features.parquet`; tabela odrzuceń `diag_rejections.csv`
3. `python eda.py` - etykieta cliffa na stintach, wrażliwość progu, kontrola dystansu `speed_mean * czas`, wykresy
4. `python models.py` - zadanie 1 i 2: XGBoost + Optuna na zestawach cech, modele pomocnicze (Ridge, MLP, drzewo), bootstrap po stintach, segmentacja kierowców; tabele `results_all.csv`, `results_diffs.csv`
5. `python shap_analysis.py` - SHAP (wymaga kroku 4) i live feed na wyścigach spoza treningu

## Pliki
- `config.py` - stałe i ustawienia
- `rate_limiter.py`, `data_download.py` - zapytania do OpenF1 z limitem i cache
- `windows.py` - korekta paliwowa, odrzucanie okrążeń (out/in-lap, pit, SC/VSC, żółte flagi, deszcz), cechy stylu jazdy z okrążenia
- `features.py` - cechy przyczynowe, etykieta cliffa (regresja kawałkami), ramka prognozy
- `pipeline_full.py`, `eda.py`, `models.py`, `shap_analysis.py`, `run_all.py`

## Wymagania
- Python 3.13+
- `pip install -r requirements.txt`

## Wyniki
Wykresy, modele (`xgb_<zadanie>_<zestaw>.json`), reguły drzewa i tabele trafiają do `data/processed`.