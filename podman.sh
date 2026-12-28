#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ACTION="${1:-help}"
if [[ $# -gt 0 ]]; then
  shift
fi

TORCH_BACKEND="cpu"
PORT="8080"
WITH_LOCAL_CIFS=0
NET_NAME="braggspect-net"
VOL_CACHE="braggspect-cif-cache"

usage() {
  echo "Uso: ./podman.sh <comando> [opciones]"
  echo ""
  echo "Comandos:"
  echo "  build    Construye las 3 imagenes OCI (no inicia contenedores)"
  echo "  up       Inicia BraggSpect en primer plano y apaga todo al pulsar Ctrl+C"
  echo "  down     Detiene y elimina contenedores y red de BraggSpect"
  echo "  status   Muestra el estado actual de los contenedores de BraggSpect"
  echo ""
  echo "Opciones:"
  echo "  --cuda              Usa imagen PyTorch CUDA y dispositivo CDI nvidia.com/gpu=all"
  echo "  --rocm              Usa imagen PyTorch ROCm y dispositivos /dev/kfd + /dev/dri"
  echo "  --port PUERTO       Puerto HTTP local para la interfaz web (defecto: 8080)"
  echo "  --with-local-cifs   Monta Py/SVN/cod_cifs en modo solo lectura dentro de py"
  echo "  -h, --help          Muestra esta ayuda"
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --cuda)
      TORCH_BACKEND="cuda"
      shift
      ;;
    --rocm)
      TORCH_BACKEND="rocm"
      shift
      ;;
    --port)
      if [[ -z "${2:-}" ]]; then
        echo "Error: --port requiere un numero de puerto." >&2
        exit 1
      fi
      PORT="$2"
      shift 2
      ;;
    --with-local-cifs)
      WITH_LOCAL_CIFS=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Opcion desconocida: $1" >&2
      usage
      exit 1
      ;;
  esac
done

PY_IMAGE="localhost/braggspect-py:${TORCH_BACKEND}"
CS_IMAGE="localhost/braggspect-cs:latest"
WEB_IMAGE="localhost/braggspect-web:latest"

stop_all() {
  podman rm -f braggspect-web braggspect-cs braggspect-py >/dev/null 2>&1 || true
  podman network rm "$NET_NAME" >/dev/null 2>&1 || true
}

do_build() {
  podman build --build-arg "TORCH_BACKEND=$TORCH_BACKEND" -f "$ROOT_DIR/Py/Containerfile" -t "$PY_IMAGE" "$ROOT_DIR/Py"
  podman build -f "$ROOT_DIR/Cs/Api/Containerfile" -t "$CS_IMAGE" "$ROOT_DIR/Cs/Api"
  podman build -f "$ROOT_DIR/web/Containerfile" -t "$WEB_IMAGE" "$ROOT_DIR/web"
  echo "Imagenes construidas (ningun contenedor en ejecucion):"
  echo "  $PY_IMAGE"
  echo "  $CS_IMAGE"
  echo "  $WEB_IMAGE"
}

do_up() {
  if [ ! -f "$ROOT_DIR/Py/HanawaltIndex.db" ]; then
    echo "Error: no se encontro $ROOT_DIR/Py/HanawaltIndex.db" >&2
    exit 1
  fi

  for img in "$PY_IMAGE" "$CS_IMAGE" "$WEB_IMAGE"; do
    if ! podman image exists "$img"; then
      echo "Imagen $img no encontrada; ejecutando build..."
      do_build
      break
    fi
  done

  stop_all
  podman network create "$NET_NAME" >/dev/null
  podman volume exists "$VOL_CACHE" 2>/dev/null || podman volume create "$VOL_CACHE" >/dev/null

  PY_ARGS=(
    --rm -d
    --restart=no
    --name braggspect-py
    --network "$NET_NAME"
    --network-alias py
    -e HANAWALT_DB_PATH=/data/HanawaltIndex.db
    -e CIF_ROOT=/data/cod_cifs
    -e "CORS_ORIGINS=http://localhost:${PORT},http://127.0.0.1:${PORT}"
    -v "$ROOT_DIR/Py/HanawaltIndex.db:/data/HanawaltIndex.db:ro,z"
    -v "$VOL_CACHE:/app/cif_cache"
  )

  if [ "$WITH_LOCAL_CIFS" -eq 1 ] && [ -d "$ROOT_DIR/Py/SVN/cod_cifs" ]; then
    PY_ARGS+=(-v "$ROOT_DIR/Py/SVN/cod_cifs:/data/cod_cifs:ro,z")
  fi

  if [ "$TORCH_BACKEND" = "cuda" ]; then
    PY_ARGS+=(--device nvidia.com/gpu=all)
  elif [ "$TORCH_BACKEND" = "rocm" ]; then
    PY_ARGS+=(--device /dev/kfd --device /dev/dri --group-add keep-groups)
  fi

  cleanup_on_exit() {
    trap - INT TERM EXIT
    echo ""
    echo "Deteniendo contenedores de BraggSpect..."
    kill "$(jobs -p)" 2>/dev/null || true
    stop_all
    echo "Todos los contenedores detenidos."
  }
  trap cleanup_on_exit INT TERM EXIT

  podman run "${PY_ARGS[@]}" "$PY_IMAGE" >/dev/null

  podman run --rm -d \
    --restart=no \
    --name braggspect-cs \
    --network "$NET_NAME" \
    --network-alias cs-api \
    -e PYTHON_ENGINE_URL=http://py:8000 \
    -e HANAWALT_DB_PATH=/data/HanawaltIndex.db \
    -v "$ROOT_DIR/Py/HanawaltIndex.db:/data/HanawaltIndex.db:ro,z" \
    "$CS_IMAGE" >/dev/null

  podman run --rm -d \
    --restart=no \
    --name braggspect-web \
    --network "$NET_NAME" \
    --network-alias web \
    -p "127.0.0.1:${PORT}:8080" \
    "$WEB_IMAGE" >/dev/null

  echo "BraggSpect activo en http://localhost:${PORT} (backend: ${TORCH_BACKEND})"
  echo "Presiona Ctrl+C para detener y limpiar todos los contenedores."
  podman logs -f braggspect-web &
  podman logs -f braggspect-py &
  podman logs -f braggspect-cs &
  wait
}

do_status() {
  podman ps -a --filter "name=^braggspect-" --format "table {{.Names}}\t{{.Status}}\t{{.Ports}}"
}

case "$ACTION" in
  build)
    do_build
    ;;
  up)
    do_up
    ;;
  down)
    stop_all
    echo "Contenedores de BraggSpect detenidos y eliminados."
    ;;
  status)
    do_status
    ;;
  help|-h|--help)
    usage
    ;;
  *)
    echo "Comando desconocido: $ACTION" >&2
    usage
    exit 1
    ;;
esac
