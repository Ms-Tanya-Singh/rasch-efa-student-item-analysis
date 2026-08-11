#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python -m scripts.generate_synthetic
python -m scripts.analyze
python -m scripts.map_skills_template
echo "DEMONSTRATION / SYNTHETIC ONLY: workflow complete"

