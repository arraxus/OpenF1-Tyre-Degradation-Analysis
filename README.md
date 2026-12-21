# Degradacja opon F1 2025 (OpenF1)

Kod do pracy inżynierskiej. Jednostka analizy: okrążenie w stincie. Cel: `excess_s`, czyli czas okrążenia po korekcie paliwa minus średnia z 3 pierwszych zachowanych okrążeń stintu.
Zadania: (1) prognoza `excess_s` za h = 1, 3, 5 okrążeń, (2) ostrzeganie przed klifem w ciągu 5 okrążeń.

## Uruchomienie
```
pip install -r requirements.txt
python run_all.py
```
Pełny log: `data/processed/console_output.txt`. Kolejność kroków:
1. `pipeline_full.py`: pobranie danych (cache w `data/raw`), filtry okrążeń, cechy, etykieta klifu -> `laps_features.parquet`, `diag_*.csv`
2. `eda.py`: statystyki klifu, wrażliwość etykiety, Kaplan-Meier, degradacja wg mieszanki, kontrola `speed_mean`
3. `models.py`: XGBoost + Optuna na zestawach cech, modele pomocnicze, bootstrap po stintach -> `results_*.csv`, `hyperparams.csv`
4. `plots.py`: MAE vs horyzont, reszty prognozy, krzywe PR i kalibracja
5. `shap_analysis.py`: SHAP, symulacja okrążenie po okrążeniu

## Pliki
- `config.py`: wszystkie stałe
- `rate_limiter.py`, `data_download.py`: zapytania do OpenF1 z limitem i cache
- `windows.py`: korekta paliwa, filtry okrążeń, 16 cech telemetrii na okrążenie, otoczenie
- `features.py`: cechy przyczynowe, etykieta klifu, ramki zadań

## Testy
```
python -m pytest tests
```
`tests/test_features.py` sprawdza na sztucznych stintach: opóźnienia po wieku opony (luka po SC = brak wartości), brak wpływu przyszłych okrążeń na cechy, bazę z 3 pierwszych okrążeń i odrzucenie stintu z rozrzuconą bazą (`BASE_MAX_SPAN`), start prognozy od znanego `ex_now`, wykrywanie klifu i ramkę ostrzegania.

`tests/test_raw.py` sprawdza pobrany cache `data/raw`: czy każdy plik JSON to lista rekordów z polami, których używa pipeline, czy numery są liczbami i czy daty się parsują. Bez pobranych danych jest pomijany.

Python 3.13+.
