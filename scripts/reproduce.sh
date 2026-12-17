#!/usr/bin/env bash
# Rebuild data, fake worlds, experiments and the report from scratch.
set -euo pipefail

cd "$(dirname "$0")/.."

fbtrap download --symbol BTCUSDT --interval 1h --start 2019-01 --end 2026-11
fbtrap make-fakes --kind gaussian --n 50 --seed 0
fbtrap make-fakes --kind shuffle --n 50 --seed 0
fbtrap make-fakes --kind sbootstrap --n 50 --seed 0
python experiments/exp1_noise_grid.py
python experiments/exp3_real_dsr.py
python experiments/exp4_sensitivity.py
python experiments/exp2_agent_noise.py --backend recorded
python scripts/export_latex.py
(cd docs/math && latexmk -pdf main.tex)
