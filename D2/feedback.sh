#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
python_bin=SensorFault-Bench/.venv/bin/python
mkdir -p D2/runs
{
  "$python_bin" D2/test_training_arms.py
  "$python_bin" -u D2/feedback.py preflight --device mps
  "$python_bin" -u D2/feedback.py smoke --device mps
  "$python_bin" D2/feedback_report.py --smoke --device mps
  for arm in adaptive outage; do
    "$python_bin" -u D2/feedback.py run --device mps --arm "$arm"
    "$python_bin" D2/feedback_report.py --device mps --arm "$arm"
  done
  "$python_bin" D2/feedback_report.py --device mps
} 2>&1 | tee -a D2/runs/feedback-mps.log
