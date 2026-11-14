"""Executa todo o trabalho: investigação, experimentos e figuras.

Uso:
    python main.py            # tudo
    python main.py --eda      # só a investigação
    python main.py --plots    # só regera as figuras a partir de results/
"""
import sys
import time

from src import eda, experiments, plots

if __name__ == "__main__":
    t0 = time.time()
    args = set(sys.argv[1:])
    if not args or "--eda" in args:
        eda.run()
    if not args:
        experiments.run_all()
    if not args or "--plots" in args:
        plots.run()
    print(f"\nConcluído em {(time.time() - t0) / 60:.1f} min")
