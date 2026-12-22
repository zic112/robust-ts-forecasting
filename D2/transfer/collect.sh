set -euo pipefail
cd "$(dirname "$0")"
SensorFault-Bench/.venv/bin/python D2/feedback_report.py --device mps
target="$HOME/Downloads/D2-results.zip"
tmp=$(mktemp -d "$HOME/Downloads/D2-export.XXXXXX")
zip -qr "$tmp/D2-results.zip" D2/runs/feedback-full-mps D2/runs/feedback-mps.log D2/portable.py requirements.txt -x '*/.lock'
unzip -tq "$tmp/D2-results.zip"
mv "$tmp/D2-results.zip" "$target"
rmdir "$tmp"
shasum -a 256 "$target"
