#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODE="auto"
USE_SAFE_NPM=0
WEB_PORT="5173"
SAFE_NPM_FLAGS=()

usage() {
  echo "Uso: ./start.sh [opciones]"
  echo ""
  echo "Modos de terminal:"
  echo "  (por defecto)        Abre 3 terminales (Python :8000, C# :7071, Web :5173)"
  echo "  --tmux               Inicia los 3 servicios en una sesion tmux con 3 paneles"
  echo "  --inline             Ejecuta los 3 servicios en la terminal actual"
  echo ""
  echo "Opciones para frontend (safe-npm):"
  echo "  --safe-npm           Ejecuta web/ dentro del contenedor aislado safe-npm (Podman)"
  echo "  --allow-scripts      Reenvia --allow-scripts a safe-npm (implica --safe-npm)"
  echo "  --web-port PUERTO    Puerto del servidor Vite y redireccion de safe-npm (defecto: 5173)"
  echo "  --safe-npm-flag ARG  Flag adicional para safe-npm (repetible, implica --safe-npm)"
  echo "  -h, --help           Muestra esta ayuda"
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --tmux)
      MODE="tmux"
      shift
      ;;
    --inline)
      MODE="inline"
      shift
      ;;
    --safe-npm)
      USE_SAFE_NPM=1
      shift
      ;;
    --allow-scripts)
      USE_SAFE_NPM=1
      SAFE_NPM_FLAGS+=("--allow-scripts")
      shift
      ;;
    --web-port)
      if [[ -z "${2:-}" ]]; then
        echo "Error: --web-port requiere un numero de puerto." >&2
        exit 1
      fi
      WEB_PORT="$2"
      shift 2
      ;;
    --safe-npm-flag)
      if [[ -z "${2:-}" ]]; then
        echo "Error: --safe-npm-flag requiere un argumento." >&2
        exit 1
      fi
      USE_SAFE_NPM=1
      SAFE_NPM_FLAGS+=("$2")
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Opcion desconocida: $1 (usa --help)" >&2
      exit 1
      ;;
  esac
done

if [ -x "$ROOT_DIR/Py/.venv/bin/python" ]; then
  PY_BIN="$ROOT_DIR/Py/.venv/bin/python"
else
  PY_BIN="python3"
fi

CMD_PY="export HANAWALT_DB_PATH='$ROOT_DIR/bd/HanawaltIndex.db'; cd '$ROOT_DIR/Py' && '$PY_BIN' -m uvicorn main:app --host 0.0.0.0 --port 8000 --reload"
CMD_CS="export HANAWALT_DB_PATH='$ROOT_DIR/bd/HanawaltIndex.db' DOTNET_ROOT=\"\$HOME/.dotnet\" PATH=\"\$HOME/.local/bin:\$HOME/.dotnet:\$PATH\"; cd '$ROOT_DIR/Cs/Api' && if command -v func >/dev/null 2>&1; then func start; else echo 'Error: Azure Functions Core Tools (func) no esta instalado en PATH.'; fi"

if [ "$USE_SAFE_NPM" -eq 1 ]; then
  SAFE_NPM_BIN="$(command -v safe-npm 2>/dev/null || true)"
  if [ -z "$SAFE_NPM_BIN" ] && [ -x "$HOME/.local/bin/safe-npm" ]; then
    SAFE_NPM_BIN="$HOME/.local/bin/safe-npm"
  fi
  if [ -z "$SAFE_NPM_BIN" ]; then
    echo "Error: safe-npm no encontrado en PATH ni en $HOME/.local/bin/safe-npm." >&2
    exit 1
  fi
  SAFE_FLAGS_STR=""
  for fl in "${SAFE_NPM_FLAGS[@]}"; do
    SAFE_FLAGS_STR+=" $(printf '%q' "$fl")"
  done
  CMD_WEB="cd '$ROOT_DIR/web' && '$SAFE_NPM_BIN' --port '$WEB_PORT'${SAFE_FLAGS_STR} npm run dev -- --host 0.0.0.0 --port '$WEB_PORT'"
  WEB_LABEL="Web UI safe-npm (:$WEB_PORT)"
else
  CMD_WEB="cd '$ROOT_DIR/web' && if command -v npm >/dev/null 2>&1; then npm run dev -- --port '$WEB_PORT'; else echo 'Error: npm no esta instalado en PATH. Usa ./start.sh --safe-npm si utilizas safe-npm.'; fi"
  WEB_LABEL="Web UI (:$WEB_PORT)"
fi

launch_inline() {
  trap 'kill 0' EXIT INT TERM
  (eval "$CMD_PY") &
  (eval "$CMD_CS") &
  (eval "$CMD_WEB") &
  wait
}

launch_tmux() {
  local session="braggspect"
  tmux kill-session -t "$session" 2>/dev/null || true
  tmux new-session -d -s "$session" -n "services" "bash -lc \"$CMD_PY; exec bash\""
  tmux split-window -h -t "$session:0" "bash -lc \"$CMD_CS; exec bash\""
  tmux split-window -v -t "$session:0.1" "bash -lc \"$CMD_WEB; exec bash\""
  tmux select-layout -t "$session:0" tiled
  exec tmux attach-session -t "$session"
}

launch_gui_terminal() {
  local title="$1"
  local cmd="$2"
  local wrapped="$cmd; echo; echo '[$title] proceso finalizado.'; exec bash"

  if command -v konsole >/dev/null 2>&1; then
    konsole -p "tabtitle=$title" -e bash -lc "$wrapped" >/dev/null 2>&1 &
  elif command -v gnome-terminal >/dev/null 2>&1; then
    gnome-terminal --title="$title" -- bash -lc "$wrapped" >/dev/null 2>&1 &
  elif command -v xfce4-terminal >/dev/null 2>&1; then
    xfce4-terminal --title="$title" -e "bash -lc \"$wrapped\"" >/dev/null 2>&1 &
  elif command -v kitty >/dev/null 2>&1; then
    kitty --title "$title" bash -lc "$wrapped" >/dev/null 2>&1 &
  elif command -v alacritty >/dev/null 2>&1; then
    alacritty --title "$title" -e bash -lc "$wrapped" >/dev/null 2>&1 &
  elif command -v wezterm >/dev/null 2>&1; then
    wezterm start -- bash -lc "$wrapped" >/dev/null 2>&1 &
  elif command -v xterm >/dev/null 2>&1; then
    xterm -T "$title" -e bash -lc "$wrapped" >/dev/null 2>&1 &
  else
    return 1
  fi
}

case "$MODE" in
  inline)
    launch_inline
    ;;
  tmux)
    if ! command -v tmux >/dev/null 2>&1; then
      echo "Error: tmux no esta instalado." >&2
      exit 1
    fi
    launch_tmux
    ;;
  auto)
    if [ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ] && launch_gui_terminal "BraggSpect - Python Engine (:8000)" "$CMD_PY"; then
      launch_gui_terminal "BraggSpect - C# API (:7071)" "$CMD_CS"
      launch_gui_terminal "BraggSpect - $WEB_LABEL" "$CMD_WEB"
      echo "BraggSpect iniciado en 3 terminales:"
      echo "  Python Engine : http://localhost:8000"
      echo "  C# Gateway    : http://localhost:7071"
      echo "  $WEB_LABEL : http://localhost:$WEB_PORT"
    elif command -v tmux >/dev/null 2>&1; then
      launch_tmux
    else
      launch_inline
    fi
    ;;
esac
