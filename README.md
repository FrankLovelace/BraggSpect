# BraggSpect

Estacion analitica de difraccion de rayos X en polvo (XRD) para preprocesamiento de difractogramas, identificacion de fases cristalinas mediante Search-Match (metodo Hanawalt sobre la Crystallography Open Database) y refinamiento de perfil Rietveld restringido por simetria con aceleracion por GPU (NVIDIA CUDA, AMD ROCm y WebGPU).

---

## Tabla de Contenido

1. [Arquitectura del Sistema](#arquitectura-del-sistema)
2. [Pipeline Analitico](#pipeline-analitico)
3. [Aceleracion por Hardware](#aceleracion-por-hardware)
4. [Requisitos Previos](#requisitos-previos)
5. [Instalacion](#instalacion)
6. [Ejecucion Local](#ejecucion)
7. [Ejecucion con Contenedores (Podman)](#ejecucion-con-contenedores-podman)
8. [Reconstruccion del Indice COD](#reconstruccion-del-indice-cod)
9. [Referencia de API HTTP](#referencia-de-api-http)
10. [Variables de Entorno](#variables-de-entorno)
11. [Estructura del Proyecto](#estructura-del-proyecto)
12. [Licencia](#licencia)

---

## Arquitectura del Sistema

BraggSpect sigue una arquitectura de tres servicios locales desacoplados:

```text
+-----------------------------------+
|  web/ (Vue 3 + TypeScript + Vite) |  http://localhost:5173
|  Interfaz Carbon + ECharts + WGSL |
+--------+-----------------+--------+
         |                 |
         | Upload / COD    | Rietveld / CIF / Device
         v                 v
+-----------------+   +------------------------------------+
| Cs/Api/ (.NET 8)|-->| Py/ (FastAPI + SciPy + Pymatgen)   |  http://localhost:8000
| Azure Functions |   | PyTorch CUDA/ROCm + CIF |F_hkl|^2  |
| :7071           |   +-----------------+------------------+
+--------+--------+                     |
         |                              |
         v                              v
+----------------------------------------------------------+
|  bd/HanawaltIndex.db (SQLite, 515,197 fases, 7.66M picos)|
|  Py/cif_cache/ (cache local de CIFs consultados)         |
+----------------------------------------------------------+
```

| Servicio | Ruta | Puerto | Responsabilidad |
| --- | --- | --- | --- |
| Frontend Web | `web/` | `5173` | Estacion interactiva XRD/Rietveld (IBM Carbon v11), graficos ECharts con curva residual y motor Rietveld en WebGPU (WGSL). |
| Gateway API | `Cs/Api/` | `7071` | Ingesta de archivos `.csv`/`.txt`/`.xy`, consulta SQLite por cubetas Hanawalt y consulta al catalogo COD. |
| Motor Matematico | `Py/` | `8000` | Fondo SNIP, stripping Rachinger K-alfa2, scoring bidireccional, deduplicacion cristalografica, refinamiento Rietveld monofase/multifase y extraccion de reflexiones CIF. |

---

## Pipeline Analitico

1. **Adquisicion y Preprocesamiento (`/api/upload` -> `/api/math/process`)**
   - Lectura de columnas `2theta` e intensidad desde archivos `.csv`, `.txt` o `.xy`.
   - Sustraccion opcional del doblete K-alfa2 mediante algoritmo de Rachinger `O(N)` segun la longitud de onda del anodo seleccionado (`Cu`, `Co`, `Mo`, `Fe`, `Cr`, `W`).
   - Estimacion de fondo no parametrico SNIP y extraccion sub-pixel de picos principales con conversion a espaciados interplanares `d` mediante la ley de Bragg (`2d sin(theta) = lambda`).

2. **Search-Match y Deduplicacion (`/api/search/hanawalt` -> `/api/math/pipeline-score`)**
   - Consulta indexada en SQLite (`idx_d_top5`, `rank <= 5`) con tolerancia angular en `2theta` sobre los picos experimentales mas intensos.
   - Scoring bidireccional pico a pico (precision teorica, recall experimental y correlacion de intensidades) sobre hasta 15 picos precalculados por fase.
   - Agrupamiento de duplicados por formula normalizada, grupo espacial canonico (incluyendo pares enantiomorfos, sufijos de setting `:H`/`:R`/`:1`/`:2`/`S` y clones `P 1`) y similitud de celda unitaria.

3. **Refinamiento Rietveld (`/api/math/rietveld-pruning` o WebGPU `/api/math/cif-reflections`)**
   - Carga de estructura cristalina desde el mirror local `Py/SVN/cod_cifs/`, cache `Py/cif_cache/` o servidores COD (`crystallography.net` / `qiserver.ugr.es`) para calcular factores de estructura reales `|F_hkl|^2`.
   - Optimizacion restringida por sistema cristalino (cubico, tetragonal, hexagonal, romboedrico, ortorrombico, monoclinico, triclinico), desplazamiento cero, funcion pseudo-Voigt de Caglioti `(U, V, W, eta)`, fondo de Chebyshev y orientacion preferencial March-Dollase.
   - Evaluacion mediante compuerta de decision (`CONFIRMED_SINGLE`, `AMBIGUOUS_TIE`, `MULTIPHASE_SUSPECTED`, `NO_CONFIDENT_MATCH`), filtros elementales XRF/EDS, extraccion de picos residuales y refinamiento cuantitativo multifase (`/api/math/rietveld-multiphase`).

---

## Aceleracion por Hardware

| Backend | Dispositivo Objetivo | Donde se Ejecuta | Instalacion Adicional |
| --- | --- | --- | --- |
| `CUDA` | GPU NVIDIA | Servidor (`Py/`) | PyTorch con soporte CUDA (`cu128`) |
| `ROCm` | GPU AMD (Linux) | Servidor (`Py/`) | PyTorch con soporte ROCm (`rocm6.2`) |
| `MPS` | Apple Silicon | Servidor (`Py/`) | PyTorch estandar para macOS |
| `WebGPU` | AMD, NVIDIA, Intel, Apple | Navegador (`web/`) | Ninguna (usa Vulkan / DX12 / Metal del navegador) |
| `CPU` | Cualquier arquitectura | Servidor o navegador | Ninguna (fallback automatico multiproceso) |

En la vista de candidatos (`/candidates`), la aplicacion detecta automaticamente el acelerador del servidor (`GET /api/math/device`) y el adaptador `navigator.gpu` del navegador. Si el servidor opera en CPU y el navegador dispone de WebGPU, el motor WebGPU se selecciona por defecto.

---

## Requisitos Previos

- **Sistema Operativo:** Linux (x86_64) o Windows 10/11.
- **Python:** `3.11`, `3.12` o `3.13` junto con `uv` (recomendado) o `pip`.
- **.NET:** SDK `.NET 8.0` y **Azure Functions Core Tools v4** (`func`).
- **Node.js:** `20.x` o superior junto con `npm`.
- **Base de datos:** descargue `HanawaltIndex.db.zip` desde los assets de Releases y descomprimalo en `bd/HanawaltIndex.db`.

---

## Instalacion

### 1. Motor Matematico (`Py/`)

```bash
cd Py
uv sync
```

Para habilitar aceleracion GPU en el servidor (opcional):

GPU NVIDIA (CUDA 12.8):

```bash
uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cu128
```

GPU AMD en Linux (ROCm 6.2):

```bash
uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/rocm6.2
```

Para instalar dependencias adicionales del indexador (`tqdm`, `mysql-connector-python`, `requests`):

```bash
uv sync --extra tools
```

### 2. Gateway C# (`Cs/Api/`)

```bash
cd Cs/Api
dotnet restore
dotnet build
```

### 3. Interfaz Web (`web/`)

Con Node.js / npm local:

```bash
cd web
npm install
```

Con `safe-npm` (contenedor aislado Podman):

```bash
cd web
safe-npm npm install
```

Nota: si el repositorio se clono o copio desde otro sistema operativo (por ejemplo, de Windows a Linux), elimine `web/node_modules` y ejecute `npm install` (o `safe-npm npm install`) para regenerar los binarios nativos de Rollup/esbuild.

---

## Ejecucion

### Inicio Rapido (3 Terminales)

Desde la raiz del repositorio:

```bash
chmod +x start.sh
./start.sh
```

Modos y flags disponibles en `start.sh` (combinables entre si):

| Flag | Comportamiento |
| --- | --- |
| `(sin flags)` | Abre 3 ventanas de terminal independientes (detecta `konsole`, `gnome-terminal`, `xfce4-terminal`, `kitty`, `alacritty`, `wezterm`, `xterm`; con fallback a `tmux`). |
| `--tmux` | Inicia los 3 servicios en una sesion `tmux` llamada `braggspect` con 3 paneles en mosaico. |
| `--inline` | Ejecuta los 3 servicios en la terminal actual y los detiene en conjunto con `Ctrl+C`. |
| `--safe-npm` | Ejecuta el frontend `web/` dentro de `safe-npm` (`--port 5173 npm run dev -- --host 0.0.0.0`). |
| `--allow-scripts` | Reenvia `--allow-scripts` a `safe-npm` (implica `--safe-npm`). |
| `--web-port PUERTO` | Cambia el puerto expuesto por Vite y `safe-npm` (por defecto `5173`). |
| `--safe-npm-flag ARG` | Reenvia un flag adicional a `safe-npm` (repetible; implica `--safe-npm`). |

Ejemplos con `safe-npm`:

```bash
./start.sh --safe-npm
./start.sh --tmux --safe-npm
./start.sh --safe-npm --allow-scripts --web-port 5174
```

### Inicio Manual

Terminal 1 — Motor Matematico (`http://localhost:8000`):

```bash
cd Py
.venv/bin/python -m uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

Terminal 2 — Gateway Azure Functions (`http://localhost:7071`):

```bash
cd Cs/Api
func start
```

Terminal 3 — Interfaz Web (`http://localhost:5173`):

```bash
cd web
npm run dev
```

Alternativa con `safe-npm`:

```bash
cd web
safe-npm --port 5173 npm run dev -- --host 0.0.0.0
```

Una vez iniciados los tres servicios, abra `http://localhost:5173` en el navegador.

---

## Ejecucion con Contenedores (Podman)

BraggSpect incluye definiciones OCI nativas (`Py/Containerfile`, `Cs/Api/Containerfile`, `web/Containerfile`), proxy inverso Nginx en un solo puerto (`http://localhost:8080`), `compose.yml` (con politica `restart: "no"`) y el script `podman.sh` para ejecucion bajo demanda sin dejar servicios en segundo plano.

### Linux (Podman CLI directo, sin `podman-compose`)

Construir las imagenes (no inicia ningun contenedor):

```bash
chmod +x podman.sh
./podman.sh build
```

Iniciar en primer plano (al pulsar `Ctrl+C` detiene y elimina los 3 contenedores automaticamente):

```bash
./podman.sh up
```

Variantes con GPU o espejo local de CIFs:

```bash
./podman.sh build --cuda
./podman.sh up --cuda

./podman.sh build --rocm
./podman.sh up --rocm

./podman.sh up --port 8080 --with-local-cifs
```

Detener explicitamente y verificar estado:

```bash
./podman.sh down
./podman.sh status
```

### Windows 11 o Linux con Podman Desktop / `podman compose`

Requisitos: **Podman Desktop** (con Podman Machine / WSL2) y `bd/HanawaltIndex.db` presente en el repositorio.

Solo construir imagenes (sin iniciar contenedores):

```bash
podman compose -f compose.yml build
```

Iniciar bajo demanda en primer plano (`Ctrl+C` detiene los contenedores; `restart: "no"` impide reinicios automaticos):

```bash
podman compose -f compose.yml up
```

Con aceleracion NVIDIA CUDA (requiere CDI `nvidia.com/gpu=all` configurado en WSL2/Linux):

```bash
podman compose -f compose.yml -f compose.cuda.yml up --build
```

Detener y limpiar contenedores y red:

```bash
podman compose -f compose.yml down
```

Notas operativas:
- `bd/HanawaltIndex.db` se monta en modo solo lectura (`/data/HanawaltIndex.db:ro,z`) y no se copia dentro de las imagenes.
- Los archivos `.cif` descargados bajo demanda se conservan en el volumen nombrado `cif_cache`.
- En Windows 11 con GPU AMD o Intel, el backend corre en CPU dentro del contenedor mientras el navegador del host ejecuta el motor Rietveld **WebGPU (WGSL)** directamente sobre DirectX 12.

---

## Reconstruccion del Indice COD

El script `Py/tools/indexer.py` calcula los patrones teoricos (factores de dispersion atomica De Graef-McHenry y multiplicidad) a partir de un espejo local de archivos `.cif` de la COD y construye `HanawaltIndex.db` con `k` picos por fase, metadatos de celda, grupo espacial e indice parcial `idx_d_top5`.

Seleccion automatica de GPU (CUDA o ROCm):

```bash
Py/.venv/bin/python Py/tools/indexer.py --gpu --peaks 15 --cif-root Py/SVN/cod_cifs --db bd/HanawaltIndex.db
```

Forzar NVIDIA CUDA:

```bash
Py/.venv/bin/python Py/tools/indexer.py --cuda --peaks 15 --workers 20
```

Forzar AMD ROCm:

```bash
Py/.venv/bin/python Py/tools/indexer.py --rocm --peaks 15 --workers 20
```

Modo solo CPU multiproceso:

```bash
Py/.venv/bin/python Py/tools/indexer.py --cpu --peaks 15 --workers 16
```

El archivo generado en `bd/HanawaltIndex.db` es compartido automaticamente por el motor Python, el gateway C# y los contenedores Podman.

---

## Referencia de API HTTP

### Gateway C# (`http://localhost:7071`)

| Metodo | Ruta | Descripcion |
| --- | --- | --- |
| `POST` | `/api/upload` | Recibe `multipart/form-data` (`file`, `anode`, `isStripped`), parsea el archivo y delega el preprocesamiento al motor Python. |
| `POST` | `/api/search/hanawalt` | Consulta cubetas `d` en SQLite (`HanawaltIndex.db`) y solicita el scoring y deduplicacion a Python. |
| `GET` | `/api/search/{formula}` | Busca estructuras por formula quimica en el catalogo COD. |

### Motor Matematico Python (`http://localhost:8000`)

| Metodo | Ruta | Descripcion |
| --- | --- | --- |
| `GET` | `/health` | Verifica disponibilidad de la base de datos SQLite y devuelve el conteo de picos indexados. |
| `GET` | `/api/math/device` | Reporta el backend activo (`cuda`, `rocm`, `mps`, `cpu`), nombre del dispositivo, VRAM y versiones de PyTorch/CUDA/HIP. |
| `POST` | `/api/math/process` | Aplica correccion Rachinger K-alfa2, estimacion de fondo SNIP y extraccion de picos principales. |
| `POST` | `/api/math/pipeline-score` | Ejecuta scoring bidireccional adaptativo y deduplicacion por formula/grupo espacial/picos. |
| `POST` | `/api/math/rietveld-pruning` | Refina en lote los candidatos seleccionados (`device`: `auto`, `cuda`, `rocm`, `cpu`) y devuelve el veredicto de decision. |
| `POST` | `/api/math/cif-reflections` | Extrae reflexiones compactas `|F_hkl|^2`, `bg_snip` y picos experimentales para el motor WebGPU del navegador. |
| `POST` | `/api/math/residual-peaks` | Calcula el espectro residual `I_obs - I_calc` y extrae picos no explicados para busquedas de fases secundarias. |
| `POST` | `/api/math/rietveld-multiphase` | Ejecuta refinamiento simultaneo acoplado de multiples fases y estima fracciones masicas aproximadas (QPA). |
| `POST` | `/api/math/simulate-peaks` | Genera una curva teorica rapida a partir de una lista de espaciados `d` e intensidades. |

---

## Variables de Entorno

| Variable | Servicio | Valor por Defecto | Descripcion |
| --- | --- | --- | --- |
| `HANAWALT_DB_PATH` | `Py/`, `Cs/Api/` | `bd/HanawaltIndex.db` | Ruta absoluta o relativa a la base SQLite del indice Hanawalt. |
| `CIF_ROOT` | `Py/` | `Py/SVN/cod_cifs` | Directorio raiz del espejo local de archivos `.cif` de la COD. |
| `CORS_ORIGINS` | `Py/` | `http://localhost:5173,...` | Lista separada por comas de origenes permitidos por CORS. |
| `PYTHON_ENGINE_URL` | `Cs/Api/` | `http://localhost:8000` | URL base del motor FastAPI consumido por el gateway C#. |

| `VITE_PY_API_URL` | `web/` | `http://localhost:8000` | URL base del motor Python en tiempo de compilacion (`""` para usar proxy inverso Nginx). |
| `VITE_CS_API_URL` | `web/` | `http://localhost:7071` | URL base del gateway C# en tiempo de compilacion (`""` para usar proxy inverso Nginx). |
| `BRAGGSPECT_PORT` | `compose.yml` | `8080` | Puerto local publicado por el contenedor Nginx en modo Podman Compose. |
| `TORCH_BACKEND` | `compose.yml` | `cpu` | Variante de PyTorch al construir `Py/Containerfile` (`cpu`, `cuda`, `rocm`). |

---

## Estructura del Proyecto

```text
BraggSpect/
├── start.sh                     Script de inicio local en 3 terminales (--safe-npm, --tmux, --inline)
├── podman.sh                    Orquestador OCI directo con Podman (build, up, down, status)
├── compose.yml                  Definicion multi-contenedor para Podman Compose / Podman Desktop
├── compose.cuda.yml             Override opcional con GPU NVIDIA (CDI) para Podman Compose
├── README.md                    Documentacion tecnica del proyecto
├── LICENSE                      Licencia Apache 2.0
├── bd/                          Ubicacion de HanawaltIndex.db (descomprimir aqui el asset ZIP)
├── Cs/Api/
│   ├── Containerfile            Imagen multi-etapa .NET 8 / Azure Functions v4
│   ├── Functions/               Endpoints HTTP (UploadFile, SearchHanawalt, SearchCod)
│   ├── Models/                  Modelos de transferencia (CodResult, DrxDisplayData)
│   ├── Parsers/                 Lectores de archivos experimentales CSV/TXT
│   └── Services/                Acceso a SQLite Hanawalt y catalogo COD
├── Py/
│   ├── Containerfile            Imagen Python 3.12 + uv (TORCH_BACKEND=cpu|cuda|rocm)
│   ├── main.py                  Aplicacion FastAPI y definicion de endpoints
│   ├── pyproject.toml           Dependencias del motor Python (uv)
│   ├── core/
│   │   ├── accel.py             Deteccion CUDA/ROCm/MPS y busqueda global batcheada en GPU
│   │   ├── cif_loader.py        Carga local/remota de CIF y calculo de factores |F_hkl|^2
│   │   ├── constants.py         Longitudes de onda K-alfa1 / K-alfa2 por anodo
│   │   ├── death_match.py       Poda adaptativa de candidatos
│   │   ├── decision.py          Compuerta de decision, filtros elementales y residuales
│   │   ├── dedup.py             Normalizacion de formulas, grupos espaciales y deduplicacion
│   │   ├── hanawalt.py          Extraccion sub-pixel de picos y ley de Bragg
│   │   ├── rietveld_engine.py   Refinamiento Rietveld monofase, multifase y exportacion CIF
│   │   ├── scoring.py           Scoring bidireccional de patrones
│   │   └── stripping.py         Fondo SNIP y sustraccion Rachinger K-alfa2
│   └── tools/
│       └── indexer.py           Indexador masivo de archivos CIF COD (--cpu/--gpu/--cuda/--rocm)
├── web/
│   ├── Containerfile            Imagen multi-etapa Node 22 + Nginx unprivileged (puerto 8080)
│   ├── nginx.conf               Proxy inverso (/api/math/ -> py, /api/ -> cs-api, SPA fallback)
│   └── src/
│       ├── App.vue              Shell principal (barra superior, rail y telemetria)
│       ├── style.css            Tokens de diseño Carbon (tema claro y oscuro)
│       ├── components/          XrDChart.vue (curva residual, escala sqrt/log, PNG), FormulaText.vue
│       ├── utils/               api.ts, webgpuRietveld.ts (shader WGSL), theme.ts, formatters.ts
│       └── views/               Workflow.vue, Analysis.vue, Candidates.vue, CodSearch.vue
└── test_files/                  Difractogramas experimentales de referencia y validacion externa
```

---

## Licencia

Distribuido bajo la licencia **Apache License 2.0**. Consulte el archivo `LICENSE` para conocer los terminos completos.
