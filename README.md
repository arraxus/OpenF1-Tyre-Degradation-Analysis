# OpenF1 Tyre Degradation Analysis
Klasyfikacja stanu opon w wyścigach F1 2025 na podstawie telemetrii z OpenF1. Pobieranie danych, cechy, etykiety PELT, modele (XGBoost + inne), kalibracja, SHAP i symulacja live feed.

## Kolejność uruchamiania
1. `config.py` - ścieżki i parametry (nic się nie odpala)
2. `python data_download.py` - szybki test połączenia z API
3. `python pipeline_full.py` - pobranie danych, cechy, etykiety -> `data/processed/features_all.parquet`
4. `python eda.py` - wykresy eksploracyjne
5. `python models.py` - regresja logistyczna, MLP, drzewo, XGBoost + Optuna, kalibracja, ablacja, segmentacja kierowców (zapisuje `xgb_model.pkl` i `xgb_calibrated_model.pkl`)
6. `python shap_analysis.py` - SHAP, porównanie kalibracji, ablacja, live feed na wyścigach spoza treningu (wymaga plików z kroku 5)

## Pliki
- `config.py` - stałe i ustawienia
- `rate_limiter.py`, `data_download.py` - zapytania do OpenF1 z limitem i cache w `data/raw`
- `windows.py` - korekta paliwowa, odrzucanie złych okrążeń
- `features.py` - cechy, lagi
- `pipeline_full.py` - składa powyższe w jeden zbiór
- `eda.py` - wykresy
- `models.py` - modele i podział chronologiczny po wyścigach
- `shap_analysis.py` - wyjaśnialność i live feed

## Wymagania
- Python 3.13+
- `pip install -r requirements.txt`

## Wyniki
Wykresy, modele i reguły drzewa trafiają do `data/processed`.