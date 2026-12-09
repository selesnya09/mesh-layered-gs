#!/usr/bin/env bash
set -euo pipefail

for config in \
  configs/fastlivo2_none.yaml \
  configs/fastlivo2_hard_gate.yaml \
  configs/fastlivo2_soft_gate.yaml
do
  echo "Running ${config}"
  mlgs-train --config "${config}"
done

