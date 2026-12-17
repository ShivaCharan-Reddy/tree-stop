#!/bin/sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
out=${1:-regenerated}
if [ -e "$out" ]; then echo "Choose a new output directory" >&2; exit 1; fi
g++ -Wall -Wextra -O3 -std=c++17 -shared -fPIC -fno-fast-math -ffp-contract=off kernel.cpp -o kernel.so
python -m unittest -v
python experiment.py "$out"
python summarize.py "$out"
python verify.py "$out"
