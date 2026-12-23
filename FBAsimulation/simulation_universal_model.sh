#!/bin/bash

# Input and output paths can be customized in simulation_universal_model_by_file.py.

set -euo pipefail

for seed in {0..20}; do
    echo "Running seed=${seed}..."

    python FBAsimulation/simulation_universal_model_by_file.py "$seed"

done