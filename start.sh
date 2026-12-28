#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODE="${1:-auto}"

if [ -x "$ROOT_DIR/Py/.venv/bin/python" ]; then
  PY_BIN="$ROOT_DIR/Py/.venv/bin/python"
else
  PY_BIN="python3"
fi

CMD_PY="cd '$ROOT_DIR/Py' && '$PY_BIN' -m uvicorn main:app --host 0.0.0.0 --port 8000 --reload"
CMD_CS="cd '$ROOT_DIR/Cs/Api' && if command -v func >/dev/null 2>&1; then func start; else echo 'Error: Azure Functions Core Tools (func) no esta instalado en PATH.'; fi"
CMD_WEB="cd '$ROOT_DIR/web' && if command -v npm >/dev/null 2>&1; then npm run dev; else echo 'Error: npm no esta instalado en PATH.'; fi"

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
  --inline)
    launch_inline
    ;;
  --tmux)
    if ! command -v tmux >/dev/null 2>&1; then
      echo "Error: tmux no esta instalado." >&2
      exit 1
    fi
    launch_tmux
    ;;
  --help|-h)
    echo "Uso: ./start.sh [--tmux | --inline]"
    echo "  (sin flags)  Abre 3 terminales (Python :8000, C# :7071, Web :5173)"
    echo "  --tmux       Inicia los 3 servicios en una sesion tmux con 3 paneles"
    echo "  --inline     Ejecuta los 3 servicios en la terminal actual"
    exit 0
    ;;
  auto)
    if [ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ] && launch_gui_terminal "BraggSpect - Python Engine (:8000)" "$CMD_PY"; then
      launch_gui_terminal "BraggSpect - C# API (:7071)" "$CMD_CS"
      launch_gui_terminal "BraggSpect - Web UI (:5173)" "$CMD_WEB"
      echo "BraggSpect iniciado en 3 terminales:"
      echo "  Python Engine : http://localhost:8000"
      echo "  C# Gateway    : http://localhost:7071"
      echo "  Web UI        : http://localhost:5173"
    elif command -v tmux >/dev/null 2>&1; then
      launch_tmux
    else
      launch_inline
    fi
    ;;
  *)
    echo "Opcion desconocida: $MODE (usa --help)" >&2
    exit 1
    ;;
esac
