# Degradacja opon F1 2025 (OpenF1)

Kod do pracy inżynierskiej. Jednostka analizy: okrążenie w stincie. Cel: `excess_s`, czyli czas okrążenia po korekcie paliwa minus średnia z 3 pierwszych zachowanych okrążeń stintu.
Zadania: (1) prognoza `excess_s` za h = 1, 3, 5 okrążeń, (2) ostrzeganie przed klifem w ciągu 5 okrążeń.

## Uruchomienie
```
pip install -r requirements.txt
python run_all.py                  # pełny przebieg z pobraniem danych
python run_all.py --skip-download # gdy data/processed/laps_features.parquet już jest
python run_all.py --skip-download --sensitivity   # dodatkowo podrozdział 4.4 (sensitivity.py, sector_bands.py dla ziaren 42, 1, 2); log w console_output.txt
python sensitivity.py              # 4.4: baza, paliwo, etykieta klifu, T bez speed_mean
python sector_bands.py [--seed N]   # 4.4: sektory i pasma prędkości -> data/processed/results_c/
```
Log całego przebiegu trafia do `data/processed/console_output.txt` (UTF-8). Nie przekierowuj wyjścia w PowerShellu (`*>`): zapisuje plik w UTF-16 i psuje polskie znaki.
Wyniki w pracy pochodzą z przebiegu lokalnego (`praca_v3/results_local`).
XGBoost i Optuna dają inne liczby na 3. miejscu po przecinku przy innych wersjach.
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
- `sensitivity.py`: warianty bazy stintu, korekty paliwa, etykiety klifu i zestaw T bez `speed_mean_dstart`
- `sector_bands.py`: cechy sektorowe i pasma prędkości (dołączane do parquet) i ich porównanie z P i PT

## Testy
```
python -m pytest tests
```
41 testów na sztucznych danych o znanym wyniku:
- `tests/test_windows.py` (24): paliwo od długości wyścigu (nie przejazdu kierowcy), pary komunikatów SC/VSC i komunikat bez pary, próg neutralizacji po tempie (75%, min. 5 aut), koniec żółtej flagi po CLEAR w tym samym sektorze lub po 300 s, łączenie próbek deszczu i bufor 20 min, granica okrążeń przy `bisect_right`, odrzucanie okrążeń < 100 próbek, strefy hamowania liczone w obrębie okrążenia, wiek używanego kompletu, temperatura toru z `join_asof` (tylko wstecz, tolerancja 10 min), odstęp obcięty do 10 s.
- `tests/test_features.py` (7): opóźnienia po wieku opony (luka po SC = brak wartości), brak wpływu przyszłych okrążeń na cechy, baza z 3 pierwszych okrążeń i odrzucenie stintu z rozrzuconą bazą (`BASE_MAX_SPAN`), start prognozy od znanego `ex_now`, wykrywanie klifu i ramka ostrzegania.
- `tests/test_models.py` (8): foldy rozłączne po wyścigach, trening zawsze wcześniejszy niż test, rosnące okno, 6 GP w ostatnim foldzie; bootstrap losuje całe stinty, te same próby dla wszystkich modeli, powtarzalny przy ziarnie; persystencja bez celu testowego; `prune_correlated` zostawia cechę wcześniejszą.
- `tests/test_raw.py` (2): struktura pobranego cache `data/raw` (pola, typy, daty). Bez pobranych danych pomijany.

Python 3.13+.
