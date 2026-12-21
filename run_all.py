import os
import subprocess
import sys
from config import PROC

sys.stdout.reconfigure(errors="replace")  # konsola bez UTF-8 nie przerwie przebiegu

# cały potok po kolei, log do data/processed/console_output.txt
STEPS = [["pipeline_full.py"], ["eda.py"], ["models.py"], ["plots.py"], ["shap_analysis.py"]]
# --skip-download: gotowy laps_features.parquet, bez ponownego pobierania i filtracji
if "--skip-download" in sys.argv:
    STEPS = STEPS[1:]
# --sensitivity: dodatkowo eksperymenty z podrozdziału 4.4 (sector_bands dla ziaren 42, 1, 2)
if "--sensitivity" in sys.argv:
    STEPS += [["sensitivity.py"], ["sector_bands.py"], ["sector_bands.py", "--seed", "1"], ["sector_bands.py", "--seed", "2"]]

with open(PROC / "console_output.txt", "w", encoding="utf-8") as log:
    for s in STEPS:
        head = f"\n{'#' * 100}\n# {' '.join(s)}\n{'#' * 100}\n"
        print(head, end="")
        log.write(head)
        # na Windowsie proces potomny pisałby w cp1250; wymuszamy UTF-8 po obu stronach
        env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
        p = subprocess.Popen([sys.executable, "-u", *s], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, encoding="utf-8", errors="replace", env=env)
        for line in p.stdout:
            print(line, end="")
            log.write(line)
        if p.wait() != 0:
            sys.exit(f"{' '.join(s)} zakończył się błędem")
