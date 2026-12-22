import os
import platform
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path
from config import PROC, RAW, FEATURES_FILE

sys.stdout.reconfigure(errors="replace")  # konsola bez UTF-8 nie przerwie przebiegu

LIBS = ["polars", "numpy", "pandas", "pyarrow", "scikit-learn", "xgboost", "optuna", "shap", "matplotlib", "requests"]
LOG = PROC / "console_output.txt"

# cały potok po kolei, log do data/processed/console_output.txt
STEPS = [["pipeline_full.py"], ["eda.py"], ["models.py"], ["plots.py"], ["shap_analysis.py"]]
# --skip-download: gotowy laps_features.parquet, bez ponownego pobierania i filtracji
if "--skip-download" in sys.argv:
    STEPS = STEPS[1:]
# --sensitivity: dodatkowo eksperymenty z podrozdziału 4.4 (sector_bands dla ziaren 42, 1, 2)
if "--sensitivity" in sys.argv:
    STEPS += [["sensitivity.py"], ["sector_bands.py"], ["sector_bands.py", "--seed", "1"], ["sector_bands.py", "--seed", "2"]]


def cpu_name():
    try:
        if platform.system() == "Windows":
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
                return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
        return next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
    except (OSError, StopIteration):
        return platform.processor()


def version(lib):
    try:
        return metadata.version(lib)
    except metadata.PackageNotFoundError:
        return "BRAK"


def mb(files):
    return sum(f.stat().st_size for f in files) / 1e6


def main():
    if missing := sorted({s[0] for s in STEPS if not Path(s[0]).exists()}):
        sys.exit(f"brak plików w folderze projektu: {', '.join(missing)}")
    t_all = time.perf_counter()
    with open(LOG, "w", encoding="utf-8") as log:
        def out(text):
            print(text, end="", flush=True)
            log.write(text)
            log.flush()

        out(f"start: {time.strftime('%Y-%m-%d %H:%M')}, polecenie: run_all.py {' '.join(sys.argv[1:])}\n")
        out(f"Python {platform.python_version()}, {platform.platform()}\nprocesor: {cpu_name()}, wątków: {os.cpu_count()}\n")
        out("biblioteki: " + ", ".join(f"{l} {version(l)}" for l in LIBS) + "\n")
        freeze = sorted({f"{d.metadata['Name']}=={d.version}" for d in metadata.distributions()}, key=str.lower)
        (PROC / "environment_pip_freeze.txt").write_text(f"# Python {platform.python_version()}\n" + "\n".join(freeze) + "\n", encoding="utf-8")
        times = []
        for s in STEPS:
            name = " ".join(s)
            out(f"\n{'#' * 100}\n# {name}\n{'#' * 100}\n")
            t0 = time.perf_counter()
            # na Windowsie proces potomny pisałby w cp1250; wymuszamy UTF-8 po obu stronach
            env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
            p = subprocess.Popen([sys.executable, "-u", *s], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 text=True, encoding="utf-8", errors="replace", env=env)
            for line in p.stdout:
                out(line)
            code = p.wait()
            times.append((name, time.perf_counter() - t0))
            out(f"czas kroku: {times[-1][1]:.0f} s\n")
            if code != 0:
                out(f"{name} zakończył się błędem, przebieg przerwany\n")
                sys.exit(1)
        out(f"\n{'#' * 100}\n# PODSUMOWANIE\n{'#' * 100}\n")
        out("".join(f"{n:<60}{t / 60:>7.1f} min\n" for n, t in times) + f"{'razem':<60}{(time.perf_counter() - t_all) / 60:>7.1f} min\n")
        raw = list(RAW.glob("*.json"))
        out(f"data/raw: {len(raw)} plików, {mb(raw):.0f} MB; {FEATURES_FILE.name}: {mb([FEATURES_FILE]):.1f} MB\n")


if __name__ == "__main__":
    main()
