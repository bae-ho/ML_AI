# Shared setup for run_demo.sh / run_demo_saved.sh (sourced, not executed).
# conda env MVTecAD2, repo root, and a DISPLAY for eog:
#  - inside a remote-desktop terminal DISPLAY is already set and is kept;
#  - otherwise the Chrome Remote Desktop virtual session (X display :20 or higher) is used, then :1.
CONDA_SH=${CONDA_SH:-$HOME/anaconda3/etc/profile.d/conda.sh}
ENV_NAME=${ENV_NAME:-MVTecAD2}
OUT=${OUT:-/tmp/demo}
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# shellcheck disable=SC1090
source "$CONDA_SH" && conda activate "$ENV_NAME" || { echo "conda 환경 $ENV_NAME 활성화 실패"; exit 1; }
cd "$REPO" || exit 1

if [ -z "${DISPLAY:-}" ]; then
  crd=$(ls /tmp/.X11-unix/ 2>/dev/null | sed -n 's/^X//p' | awk '$1 >= 20' | sort -n | tail -1)
  export DISPLAY=":${crd:-1}"
  echo "DISPLAY가 비어 있어 $DISPLAY 화면에 그림을 엽니다"
fi

show_figures() {
  if command -v eog >/dev/null; then
    eog "$OUT/figures/" >/dev/null 2>&1 &
  else
    echo "eog가 없습니다. 그림 위치: $OUT/figures/"
  fi
}
