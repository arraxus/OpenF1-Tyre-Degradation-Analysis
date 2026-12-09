import subprocess
import sys
from config import PROC

# całość po kolei; pełny log trafia do data/processed/console_output.txt
STEPS = ["pipeline_full.py", "eda.py", "models.py", "plots.py", "shap_analysis.py"]

with open(PROC / "console_output.txt", "w", encoding="utf-8") as log:
    for s in STEPS:
        head = f"\n{'#' * 100}\n# {s}\n{'#' * 100}\n"
        print(head, end="")
        log.write(head)
        p = subprocess.Popen([sys.executable, "-u", s], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, encoding="utf-8")
        for line in p.stdout:
            print(line, end="")
            log.write(line)
        if p.wait() != 0:
            sys.exit(f"{s} zakończył się błędem")