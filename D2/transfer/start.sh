set -euo pipefail
cd "$(dirname "$0")"
bash D2/feedback.sh
bash collect.sh
