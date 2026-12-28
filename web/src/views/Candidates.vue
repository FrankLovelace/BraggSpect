<script setup lang="ts">
import { computed, onMounted, ref } from 'vue';
import { useRouter } from 'vue-router';
import axios from 'axios';
import XrdChart from '../components/XrDChart.vue';
import FormulaText from '../components/FormulaText.vue';
import { CS_API_BASE, PY_API_BASE } from '../utils/api';
import { ANODE_WL_MAP, formatBackendLabel, formatDuration } from '../utils/formatters';
import { detectWebGpu, runWebGpuRietveld, type WebGpuStatus } from '../utils/webgpuRietveld';
import { setActiveSample } from '../utils/workbenchState';

const router = useRouter();
const candidates = ref<any[]>([]);
const rawPool = ref<any[]>([]);
const drxData = ref<any>(null);
const activeCandidate = ref<any>(null);
const theoreticalData = ref<{ x: number[]; y: number[] } | null>(null);
const decision = ref<any>(null);
const multiphaseResult = ref<any>(null);

const engineMode = ref<'backend' | 'webgpu'>('backend');
const backendPref = ref<'auto' | 'cpu'>('auto');
const backendDevice = ref<any>(null);
const webgpuStatus = ref<WebGpuStatus>({
  available: false,
  label: 'Detectando WebGPU...',
  vendor: '',
  architecture: '',
});
const lastComputeInfo = ref<{ backend: string; device: string; elapsedMs: number } | null>(null);

const requiredElementsText = ref('');
const excludedElementsText = ref('');

const isFullscreenOpen = ref(false);
const isMultiphaseModalOpen = ref(false);
const loadingCurve = ref(false);
const isRefining = ref(false);
const refiningLabel = ref('');
const refiningDetail = ref('');
const errorMessage = ref('');

const selectedIds = ref<Set<number>>(new Set());
const simCache = new Map<number, { x: number[]; y: number[] }>();

const parseElementList = (raw: string): string[] =>
  raw
    .split(/[\s,;]+/)
    .map((s) => s.trim())
    .filter((s) => s.length > 0);

const loadCurveForCandidate = async (c: any) => {
  activeCandidate.value = c;
  theoreticalData.value = null;
  if (!drxData.value || !c) return;

  if (c.is_refined && Array.isArray(c.refined_y) && c.refined_y.length > 0) {
    theoreticalData.value = { x: drxData.value.twoTheta, y: c.refined_y };
    return;
  }

  const cached = simCache.get(Number(c.id));
  if (cached) {
    theoreticalData.value = cached;
    return;
  }

  loadingCurve.value = true;
  try {
    const res = await axios.post(`${PY_API_BASE}/api/math/simulate-peaks`, {
      peaks: c.theoreticalPeaks || c.TheoreticalPeaks || [],
      anode: drxData.value.anode || 'Cu',
      tmin: drxData.value.twoTheta[0],
      tmax: drxData.value.twoTheta.at(-1),
    });
    if (res.data?.x && res.data?.y) {
      simCache.set(Number(c.id), res.data);
      if (activeCandidate.value?.id === c.id) {
        theoreticalData.value = res.data;
      }
    }
  } catch {
    theoreticalData.value = null;
  } finally {
    loadingCurve.value = false;
  }
};

onMounted(async () => {
  const state = window.history.state;
  const savedData = localStorage.getItem('current_drx_data');
  if (savedData) {
    drxData.value = JSON.parse(savedData);
    setActiveSample(drxData.value);
  }

  let initialPool: any[] = [];
  if (state && state.candidates) {
    initialPool =
      typeof state.candidates === 'string' ? JSON.parse(state.candidates) : state.candidates;
  } else {
    const savedPool = localStorage.getItem('current_candidates_pool');
    if (savedPool) {
      initialPool = JSON.parse(savedPool);
    }
  }

  if (Array.isArray(initialPool) && initialPool.length > 0) {
    initialPool.sort((a: any, b: any) => (b.matchScore || 0) - (a.matchScore || 0));
    candidates.value = initialPool;
    rawPool.value = initialPool;
    initialPool.forEach((c: any) => selectedIds.value.add(c.id));
    void loadCurveForCandidate(initialPool[0]);
  }

  const [gpuInfo, devRes] = await Promise.all([
    detectWebGpu(),
    axios.get(`${PY_API_BASE}/api/math/device`).catch(() => null),
  ]);
  webgpuStatus.value = gpuInfo;
  if (devRes?.data) {
    backendDevice.value = devRes.data;
  }
  if (!backendDevice.value?.gpu_available && gpuInfo.available) {
    engineMode.value = 'webgpu';
  }
});

const backendBadgeLabel = computed(() => {
  const dev = backendDevice.value;
  if (!dev) return 'Python (Detectando...)';
  if (backendPref.value === 'cpu') return 'CPU';
  if (dev.gpu_available) {
    const tag = formatBackendLabel(dev.backend);
    const vram = dev.vram_gb ? ` · ${dev.vram_gb} GB` : '';
    return `${tag} · ${dev.device_name}${vram}`;
  }
  return dev.device_name || 'CPU';
});

const allSelected = computed(
  () => candidates.value.length > 0 && selectedIds.value.size === candidates.value.length,
);

const toggleSelectAll = () => {
  if (allSelected.value) {
    selectedIds.value.clear();
  } else {
    candidates.value.forEach((c) => selectedIds.value.add(c.id));
  }
};

const toggleCandidate = (id: number, event: Event) => {
  event.stopPropagation();
  if (selectedIds.value.has(id)) selectedIds.value.delete(id);
  else selectedIds.value.add(id);
};

const addElementFilter = (symbol: string, mode: 'require' | 'exclude') => {
  const target = mode === 'require' ? requiredElementsText : excludedElementsText;
  const list = parseElementList(target.value);
  if (!list.includes(symbol)) {
    list.push(symbol);
    target.value = list.join(', ');
  }
  void runBatchRietveld(rawPool.value.length > 0 ? rawPool.value : candidates.value);
};

const clearElementFilters = () => {
  requiredElementsText.value = '';
  excludedElementsText.value = '';
  errorMessage.value = '';
  if (rawPool.value.length > 0) {
    candidates.value = [...rawPool.value];
    decision.value = null;
    if (candidates.value.length > 0) {
      void loadCurveForCandidate(candidates.value[0]);
    }
  }
};

const runBatchRietveld = async (overrideList?: any[]) => {
  const sourceList = overrideList
    ? overrideList
    : candidates.value.filter((c) => selectedIds.value.has(c.id));

  if (!drxData.value || sourceList.length === 0) return;

  isRefining.value = true;
  errorMessage.value = '';
  const anodeName = String(drxData.value.anode || 'Cu');
  const t0 = performance.now();

  try {
    if (engineMode.value === 'webgpu') {
      refiningLabel.value = webgpuStatus.value.available
        ? 'Rietveld WebGPU (WGSL)'
        : 'Rietveld Web (CPU Fallback)';
      refiningDetail.value = `Extrayendo reflexiones CIF |F|² (${sourceList.length} candidatos)...`;

      const reflRes = await axios.post(`${PY_API_BASE}/api/math/cif-reflections`, {
        x: drxData.value.twoTheta,
        y: drxData.value.intensity,
        candidates: sourceList,
        anode: anodeName,
        required_elements: parseElementList(requiredElementsText.value),
        excluded_elements: parseElementList(excludedElementsText.value),
        use_cif: true,
      });

      const extracted = reflRes.data?.candidates || [];
      const out = await runWebGpuRietveld({
        x: drxData.value.twoTheta,
        y: drxData.value.intensity,
        bgSnip: reflRes.data?.bg_snip || [],
        noiseFloor: Number(reflRes.data?.noise_floor || 0),
        expPeaks: reflRes.data?.exp_peaks || [],
        anodeWl: ANODE_WL_MAP[anodeName] ?? 1.5406,
        candidates: extracted,
        onProgress: (done, total, currentName) => {
          refiningDetail.value = `Shader WGSL (${Math.min(done + 1, total)}/${total}): ${currentName}`;
        },
      });

      candidates.value = out.candidates;
      decision.value = out.decision;
      lastComputeInfo.value = {
        backend: out.compute_backend,
        device: out.compute_device,
        elapsedMs: Math.round(performance.now() - t0),
      };
    } else {
      refiningLabel.value = `Refinamiento Rietveld (${backendBadgeLabel.value})`;
      refiningDetail.value = `Refinando ${sourceList.length} candidatos con factores de estructura CIF |F|²...`;

      const res = await axios.post(`${PY_API_BASE}/api/math/rietveld-pruning`, {
        x: drxData.value.twoTheta,
        y: drxData.value.intensity,
        candidates: sourceList,
        anode: anodeName,
        required_elements: parseElementList(requiredElementsText.value),
        excluded_elements: parseElementList(excludedElementsText.value),
        use_cif: true,
        device: backendPref.value,
      });

      if (Array.isArray(res.data)) {
        candidates.value = res.data;
        decision.value = null;
      } else {
        candidates.value = res.data.candidates || [];
        decision.value = res.data.decision || null;
        lastComputeInfo.value = {
          backend: res.data.compute_backend || backendPref.value,
          device: res.data.compute_device || backendBadgeLabel.value,
          elapsedMs: Math.round(performance.now() - t0),
        };
      }
    }

    selectedIds.value.clear();
    if (candidates.value.length > 0) {
      await loadCurveForCandidate(candidates.value[0]);
    } else {
      activeCandidate.value = null;
      theoreticalData.value = null;
    }
  } catch (err: unknown) {
    const msg = axios.isAxiosError(err)
      ? String(err.response?.data?.detail || err.message)
      : 'Error inesperado en el motor Rietveld.';
    errorMessage.value = `Error en refinamiento Rietveld: ${msg}`;
  } finally {
    isRefining.value = false;
  }
};

const runMultiphaseRietveld = async () => {
  if (!drxData.value || selectedIds.value.size < 2) return;
  const toRefine = candidates.value.filter((c) => selectedIds.value.has(c.id));

  isRefining.value = true;
  errorMessage.value = '';
  refiningLabel.value = `Rietveld Multifase (${toRefine.length} fases)`;
  refiningDetail.value = 'Ajustando factores de escala acoplados y celda unitaria por fase...';

  try {
    const res = await axios.post(`${PY_API_BASE}/api/math/rietveld-multiphase`, {
      x: drxData.value.twoTheta,
      y: drxData.value.intensity,
      candidates: toRefine,
      anode: drxData.value.anode || 'Cu',
      use_cif: true,
    });
    multiphaseResult.value = res.data;
    isMultiphaseModalOpen.value = true;
  } catch (err: unknown) {
    const msg = axios.isAxiosError(err)
      ? String(err.response?.data?.detail || err.message)
      : 'Error ejecutando el refinamiento multifase.';
    errorMessage.value = `Error en Rietveld multifase: ${msg}`;
  } finally {
    isRefining.value = false;
  }
};

const searchResidualPhase = async () => {
  if (!drxData.value || !decision.value?.residual_peaks?.length || !candidates.value.length) return;
  const primary = candidates.value[0];
  if (!primary?.refined_y) return;

  isRefining.value = true;
  errorMessage.value = '';
  refiningLabel.value = 'Búsqueda de fase residual';
  refiningDetail.value = 'Sustrayendo fase primaria y buscando picos remanentes en índice COD...';

  try {
    const resSpec = await axios.post(`${PY_API_BASE}/api/math/residual-peaks`, {
      x: drxData.value.twoTheta,
      y: drxData.value.intensity,
      refined_y: primary.refined_y,
      anode: drxData.value.anode || 'Cu',
    });

    const dValues = (resSpec.data.residual_peaks || [])
      .map((p: any) => Number(p.d_spacing || 0))
      .filter((v: number) => v > 0);

    if (dValues.length === 0) {
      errorMessage.value = 'No se detectaron picos residuales significativos sobre el ruido.';
      return;
    }

    const searchRes = await axios.post(`${CS_API_BASE}/api/search/hanawalt`, {
      dValues,
      x: drxData.value.twoTheta,
      y: resSpec.data.residual_y,
      anode: drxData.value.anode || 'Cu',
    });

    const newCands = (searchRes.data || []).filter((c: any) => c.id !== primary.id);
    const merged = [primary, ...newCands];
    candidates.value = merged;
    rawPool.value = merged;
    selectedIds.value.clear();
    selectedIds.value.add(primary.id);
    if (newCands.length > 0) {
      selectedIds.value.add(newCands[0].id);
      await loadCurveForCandidate(newCands[0]);
    }
  } catch (err: unknown) {
    const msg = axios.isAxiosError(err) ? err.message : 'Error buscando fase residual en COD.';
    errorMessage.value = `Error buscando fase residual: ${msg}`;
  } finally {
    isRefining.value = false;
  }
};

const decisionBannerClass = computed(() => {
  const status = decision.value?.status;
  if (status === 'CONFIRMED_SINGLE') return 'sci-banner-success';
  if (status === 'AMBIGUOUS_TIE') return 'sci-banner-warning';
  if (status === 'MULTIPHASE_SUSPECTED') return 'sci-banner-info';
  return 'sci-banner-error';
});

const decisionBadgeClass = computed(() => {
  const status = decision.value?.status;
  if (status === 'CONFIRMED_SINGLE') return 'sci-tag-success';
  if (status === 'AMBIGUOUS_TIE') return 'sci-tag-warning';
  if (status === 'MULTIPHASE_SUSPECTED') return 'sci-tag-accent';
  return 'sci-tag-error';
});

const decisionBadgeText = computed(() => {
  const status = decision.value?.status;
  if (status === 'CONFIRMED_SINGLE') return 'Candidato Único Confirmado';
  if (status === 'AMBIGUOUS_TIE') return 'Empate Físico / Isoestructural';
  if (status === 'MULTIPHASE_SUSPECTED') return 'Muestra Multifase Sospechada';
  return 'Sin Coincidencia Confiable';
});

const activeCellReadout = computed(() => {
  const c = activeCandidate.value;
  if (!c) return [];
  return [
    { label: 'a (Å)', val: c.refined_cell?.a ?? c.a, dec: 4 },
    { label: 'b (Å)', val: c.refined_cell?.b ?? c.b, dec: 4 },
    { label: 'c (Å)', val: c.refined_cell?.c ?? c.c, dec: 4 },
    { label: 'α (°)', val: c.refined_cell?.alpha ?? c.alpha ?? 90, dec: 2 },
    { label: 'β (°)', val: c.refined_cell?.beta ?? c.beta ?? 90, dec: 2 },
    { label: 'γ (°)', val: c.refined_cell?.gamma ?? c.gamma ?? 90, dec: 2 },
  ];
});
</script>

<template>
  <div class="h-full flex flex-col overflow-hidden relative">
    <div class="shrink-0 bg-[var(--bg-surface)] border-b border-[var(--border-subtle)] px-6 py-3.5 flex flex-wrap items-center justify-between gap-4">
      <div>
        <p class="sci-label">Paso 03 · Identificación de Fases y Refinamiento Rietveld</p>
        <div class="flex flex-wrap items-center gap-3 mt-0.5">
          <h1 class="text-[20px] font-semibold tracking-tight text-[var(--text-primary)]">
            Candidatos y Ajuste de Perfil
          </h1>
          <span class="sci-tag tabular-nums">{{ candidates.length }} fases únicas</span>
          <span v-if="lastComputeInfo" class="sci-tag sci-tag-accent tabular-nums">
            {{ formatBackendLabel(lastComputeInfo.backend) }} · {{ formatDuration(lastComputeInfo.elapsedMs) }}
          </span>
        </div>
      </div>

      <div class="flex flex-wrap items-center gap-2">
        <button @click="toggleSelectAll" class="sci-btn sci-btn-secondary">
          {{ allSelected ? 'Deseleccionar' : 'Marcar todos' }}
        </button>
        <button
          @click="runBatchRietveld()"
          :disabled="selectedIds.size === 0 || isRefining"
          class="sci-btn sci-btn-primary"
        >
          Refinar Rietveld ({{ selectedIds.size }})
        </button>
        <button
          @click="runMultiphaseRietveld"
          :disabled="selectedIds.size < 2 || isRefining"
          class="sci-btn sci-btn-secondary"
        >
          Multifase ({{ selectedIds.size }})
        </button>
        <button @click="router.push('/analysis')" class="sci-btn sci-btn-ghost">
          ← Picos
        </button>
      </div>
    </div>

    <div
      v-if="isRefining"
      class="shrink-0 px-6 py-2.5 bg-[var(--accent-tint)] border-b border-[var(--border-subtle)] flex items-center justify-between gap-4"
    >
      <div class="flex items-center gap-3 min-w-0">
        <span class="w-2 h-2 bg-[var(--accent)] animate-pulse shrink-0"></span>
        <span class="text-[12.5px] font-semibold text-[var(--text-primary)] truncate">{{ refiningLabel }}</span>
        <span class="text-[12px] font-mono text-[var(--text-secondary)] truncate hidden md:inline">{{ refiningDetail }}</span>
      </div>
      <span class="font-mono text-[11px] uppercase tracking-wider text-[var(--accent-text)] shrink-0">Procesando</span>
    </div>

    <div class="flex-1 overflow-y-auto p-5 space-y-4">
      <div v-if="errorMessage" class="sci-banner sci-banner-error">
        <span class="text-[13px]">{{ errorMessage }}</span>
        <button @click="errorMessage = ''" class="sci-btn sci-btn-ghost h-6 px-2 text-xs">Cerrar</button>
      </div>

      <div class="sci-panel p-3.5 grid grid-cols-1 xl:grid-cols-12 gap-4 items-end">
        <div class="xl:col-span-6 space-y-1.5">
          <p class="sci-label">Motor de Cómputo (CUDA / ROCm / WebGPU)</p>
          <div class="flex flex-wrap items-center gap-2">
            <div class="inline-flex border border-[var(--border-strong)] bg-[var(--bg-canvas)]">
              <button
                @click="engineMode = 'backend'"
                :class="[
                  'h-8 px-3 text-[12px] font-mono flex items-center gap-2 cursor-pointer transition-colors',
                  engineMode === 'backend'
                    ? 'bg-[var(--accent)] text-white font-medium'
                    : 'text-[var(--text-secondary)] hover:bg-[var(--bg-hover)]'
                ]"
              >
                <span
                  :class="[
                    'w-1.5 h-1.5 rounded-full',
                    engineMode === 'backend'
                      ? 'bg-white'
                      : backendDevice?.gpu_available
                        ? 'bg-[#198038]'
                        : 'bg-[#8d8d8d]'
                  ]"
                ></span>
                <span class="max-w-[230px] truncate">Servidor: {{ backendBadgeLabel }}</span>
              </button>

              <button
                @click="engineMode = 'webgpu'"
                :class="[
                  'h-8 px-3 text-[12px] font-mono flex items-center gap-2 border-l border-[var(--border-strong)] cursor-pointer transition-colors',
                  engineMode === 'webgpu'
                    ? 'bg-[var(--accent)] text-white font-medium'
                    : 'text-[var(--text-secondary)] hover:bg-[var(--bg-hover)]'
                ]"
              >
                <span
                  :class="[
                    'w-1.5 h-1.5 rounded-full',
                    engineMode === 'webgpu'
                      ? 'bg-white'
                      : webgpuStatus.available
                        ? 'bg-[#198038]'
                        : 'bg-[#b28600]'
                  ]"
                ></span>
                <span class="max-w-[220px] truncate">
                  {{ webgpuStatus.available ? webgpuStatus.label : 'WebGPU (Fallback CPU)' }}
                </span>
              </button>
            </div>

            <div
              v-if="engineMode === 'backend' && backendDevice?.gpu_available"
              class="inline-flex border border-[var(--border-subtle)] bg-[var(--bg-canvas)] text-[11px] font-mono"
            >
              <button
                @click="backendPref = 'auto'"
                :class="[
                  'h-8 px-2.5 cursor-pointer transition-colors',
                  backendPref === 'auto'
                    ? 'bg-[var(--bg-shell)] text-white font-medium'
                    : 'text-[var(--text-secondary)] hover:bg-[var(--bg-hover)]'
                ]"
              >
                {{ formatBackendLabel(backendDevice.backend) }}
              </button>
              <button
                @click="backendPref = 'cpu'"
                :class="[
                  'h-8 px-2.5 border-l border-[var(--border-subtle)] cursor-pointer transition-colors',
                  backendPref === 'cpu'
                    ? 'bg-[var(--bg-shell)] text-white font-medium'
                    : 'text-[var(--text-secondary)] hover:bg-[var(--bg-hover)]'
                ]"
              >
                CPU
              </button>
            </div>
          </div>
        </div>

        <div class="xl:col-span-6 grid grid-cols-1 sm:grid-cols-12 gap-2.5 items-end">
          <div class="sm:col-span-4">
            <label class="sci-label block mb-1">Requeridos (XRF/EDS)</label>
            <input v-model="requiredElementsText" placeholder="Ej. Si, O" class="sci-input font-mono" />
          </div>
          <div class="sm:col-span-4">
            <label class="sci-label block mb-1">Excluidos</label>
            <input v-model="excludedElementsText" placeholder="Ej. Al, P, Cr" class="sci-input font-mono" />
          </div>
          <div class="sm:col-span-4 flex items-center gap-1.5">
            <button
              @click="runBatchRietveld(rawPool.length ? rawPool : candidates)"
              :disabled="candidates.length === 0 || isRefining"
              class="sci-btn sci-btn-primary flex-1"
            >
              Aplicar
            </button>
            <button @click="clearElementFilters" class="sci-btn sci-btn-secondary">
              Limpiar
            </button>
          </div>
        </div>
      </div>

      <div v-if="decision" :class="['sci-banner', decisionBannerClass]">
        <div class="space-y-1.5 min-w-0 flex-1">
          <div class="flex flex-wrap items-center gap-2">
            <span :class="['sci-tag font-sans font-semibold', decisionBadgeClass]">
              {{ decisionBadgeText }}
            </span>
            <span v-if="decision.confidence != null" class="sci-tag tabular-nums">
              FOM {{ Number(decision.confidence).toFixed(1) }}%
            </span>
            <span v-if="decision.fom_margin != null" class="sci-tag tabular-nums">
              ΔFOM +{{ Number(decision.fom_margin).toFixed(1) }}
            </span>
          </div>
          <p class="text-[13px] font-medium text-[var(--text-primary)]">{{ decision.message }}</p>

          <div v-if="decision.distinguishing_elements?.length" class="pt-1 flex flex-wrap items-center gap-2">
            <span class="text-[11px] font-mono text-[var(--text-secondary)]">Desempatar por elemento:</span>
            <div
              v-for="el in decision.distinguishing_elements"
              :key="el"
              class="inline-flex items-center border border-[var(--border-subtle)] bg-[var(--bg-surface)] text-[11px] font-mono"
            >
              <span class="px-2 py-0.5 font-semibold text-[var(--text-primary)]">{{ el }}</span>
              <button
                @click="addElementFilter(el, 'require')"
                class="px-2 py-0.5 border-l border-[var(--border-subtle)] text-[var(--support-success)] hover:bg-[var(--support-success-bg)] cursor-pointer"
              >
                + Presente
              </button>
              <button
                @click="addElementFilter(el, 'exclude')"
                class="px-2 py-0.5 border-l border-[var(--border-subtle)] text-[var(--support-error)] hover:bg-[var(--support-error-bg)] cursor-pointer"
              >
                − Ausente
              </button>
            </div>
          </div>
        </div>

        <div v-if="decision.status === 'MULTIPHASE_SUSPECTED'" class="shrink-0">
          <button @click="searchResidualPhase" :disabled="isRefining" class="sci-btn sci-btn-primary">
            Buscar Fase Residual ({{ decision.residual_peaks?.length || 0 }} picos)
          </button>
        </div>
      </div>

      <div v-if="candidates.length === 0" class="sci-panel p-10 text-center max-w-lg mx-auto">
        <p class="text-[15px] font-semibold text-[var(--text-primary)]">Sin candidatos disponibles</p>
        <p class="text-[13px] text-[var(--text-secondary)] mt-1 mb-4">
          Ejecuta Search-Match desde la vista de difractograma o limpia los filtros elementales activos.
        </p>
        <button v-if="rawPool.length > 0" @click="clearElementFilters" class="sci-btn sci-btn-primary">
          Restaurar candidatos
        </button>
        <router-link v-else to="/analysis" class="sci-btn sci-btn-primary no-underline">
          Ir a Difractograma
        </router-link>
      </div>

      <div v-else class="grid grid-cols-1 xl:grid-cols-12 gap-4 items-start">
        <section class="xl:col-span-5 sci-panel overflow-hidden">
          <div class="sci-panel-header">
            <span class="sci-label">Tabla de Candidatos</span>
            <span class="font-mono text-[11px] text-[var(--text-muted)]">Clic para inspeccionar perfil</span>
          </div>

          <div class="max-h-[680px] overflow-y-auto overflow-x-auto">
            <table class="sci-table">
              <thead>
                <tr>
                  <th class="w-9 text-center">
                    <input
                      type="checkbox"
                      :checked="allSelected"
                      @change="toggleSelectAll"
                      class="accent-[var(--accent)] cursor-pointer"
                    />
                  </th>
                  <th class="w-10">#</th>
                  <th>Fase / COD</th>
                  <th class="w-20 text-right">FOM</th>
                  <th class="w-16 text-right">R'wp</th>
                  <th class="w-16 text-right">R²</th>
                </tr>
              </thead>
              <tbody>
                <tr
                  v-for="(c, idx) in candidates"
                  :key="c.id"
                  @click="loadCurveForCandidate(c)"
                  :class="[
                    'cursor-pointer',
                    activeCandidate?.id === c.id ? 'is-active' : '',
                    decision?.winner_id === c.id && decision?.status === 'CONFIRMED_SINGLE'
                      ? 'border-l-[3px] border-l-[var(--support-success)]'
                      : ''
                  ]"
                >
                  <td class="text-center" @click.stop>
                    <input
                      type="checkbox"
                      :checked="selectedIds.has(c.id)"
                      @change="(e) => toggleCandidate(c.id, e)"
                      class="accent-[var(--accent)] cursor-pointer"
                    />
                  </td>
                  <td class="font-mono tabular-nums text-[var(--text-muted)] text-[11.5px]">
                    {{ String(idx + 1).padStart(2, '0') }}
                  </td>
                  <td class="min-w-[180px]">
                    <div class="flex items-baseline gap-2">
                      <span class="font-mono font-semibold text-[13px] text-[var(--text-primary)]">
                        <FormulaText :formula="c.formula" />
                      </span>
                      <span class="text-[11.5px] text-[var(--text-secondary)] truncate max-w-[135px]">
                        {{ c.name || '' }}
                      </span>
                    </div>
                    <div class="flex flex-wrap items-center gap-1 mt-1">
                      <span class="sci-tag text-[10px]">{{ c.id }}</span>
                      <span v-if="c.space_group || c.spaceGroup" class="sci-tag text-[10px]">
                        {{ c.space_group || c.spaceGroup }}
                      </span>
                      <span v-if="(c.cluster_size || c.clusterSize || 1) > 1" class="sci-tag text-[10px]">
                        ×{{ c.cluster_size || c.clusterSize }}
                      </span>
                      <span v-if="c.has_structure_factors" class="sci-tag sci-tag-success text-[10px]">|F|²</span>
                      <span v-if="c.is_refined && c.compute_backend" class="sci-tag sci-tag-accent text-[10px]">
                        {{ formatBackendLabel(c.compute_backend) }}
                      </span>
                    </div>
                  </td>
                  <td class="font-mono tabular-nums text-right font-semibold">
                    <span
                      :class="[
                        (c.matchScore || 0) >= 80
                          ? 'text-[var(--support-success)]'
                          : (c.matchScore || 0) >= 60
                            ? 'text-[var(--support-warning)]'
                            : 'text-[var(--text-secondary)]'
                      ]"
                    >
                      {{ (c.matchScore || 0).toFixed(1) }}%
                    </span>
                  </td>
                  <td class="font-mono tabular-nums text-right text-[12px] text-[var(--text-secondary)]">
                    {{ c.is_refined && c.details?.r_wp_net != null ? `${Number(c.details.r_wp_net).toFixed(1)}` : '—' }}
                  </td>
                  <td class="font-mono tabular-nums text-right text-[12px] text-[var(--text-secondary)]">
                    {{ c.is_refined && c.details?.profile_r2 != null ? Number(c.details.profile_r2).toFixed(3) : '—' }}
                  </td>
                </tr>
              </tbody>
            </table>
          </div>
        </section>

        <section class="xl:col-span-7 sci-panel overflow-hidden">
          <div v-if="!activeCandidate" class="p-12 text-center text-[var(--text-muted)] text-sm">
            Selecciona un candidato de la tabla para inspeccionar su ajuste Rietveld.
          </div>

          <template v-else>
            <div class="sci-panel-header flex-wrap">
              <div class="min-w-0">
                <div class="flex flex-wrap items-center gap-2">
                  <span class="font-semibold text-[15px] text-[var(--text-primary)] truncate">
                    {{ activeCandidate.name || 'Fase Cristalina' }}
                  </span>
                  <span class="font-mono text-[13px] text-[var(--accent-text)] font-medium">
                    <FormulaText :formula="activeCandidate.formula" />
                  </span>
                  <span class="sci-tag">COD {{ activeCandidate.id }}</span>
                  <span v-if="activeCandidate.space_group || activeCandidate.spaceGroup" class="sci-tag">
                    {{ activeCandidate.space_group || activeCandidate.spaceGroup }}
                  </span>
                  <span v-if="activeCandidate.crystal_system" class="sci-tag">
                    {{ activeCandidate.crystal_system }}
                  </span>
                </div>
              </div>

              <button @click="isFullscreenOpen = true" class="sci-btn sci-btn-secondary h-7 px-2.5 text-xs">
                Ampliar gráfica
              </button>
            </div>

            <div class="p-4 space-y-4">
              <div v-if="loadingCurve" class="border border-[var(--border-subtle)] bg-[var(--bg-canvas)] h-[380px] flex items-center justify-center font-mono text-xs text-[var(--text-secondary)]">
                Generando perfil de comparación...
              </div>

              <XrdChart
                v-else-if="drxData"
                :two-theta="drxData.twoTheta"
                :intensity="drxData.intensity"
                :theoretical-data="theoreticalData"
                :title="`COD ${activeCandidate.id} — ${activeCandidate.formula || ''}`"
                :height="390"
                :show-residual="Boolean(activeCandidate.is_refined)"
              />

              <div v-if="activeCandidate.is_refined" class="border border-[var(--border-subtle)]">
                <div class="px-3 py-1.5 border-b border-[var(--border-subtle)] bg-[var(--bg-subtle)] flex items-center justify-between">
                  <span class="sci-label">Métricas Físicas de Ajuste</span>
                  <span class="font-mono text-[11px] text-[var(--text-muted)]">
                    {{ activeCandidate.compute_device || formatBackendLabel(activeCandidate.compute_backend) }}
                  </span>
                </div>
                <div class="grid grid-cols-3 sm:grid-cols-6 divide-x divide-y sm:divide-y-0 divide-[var(--border-subtle)]">
                  <div class="p-3">
                    <p class="text-[10px] uppercase tracking-wider text-[var(--text-muted)]">R'wp neto</p>
                    <p class="font-mono text-[15px] font-semibold text-[var(--support-success)] tabular-nums mt-0.5">
                      {{ Number(activeCandidate.details?.r_wp_net ?? 0).toFixed(1) }}%
                    </p>
                  </div>
                  <div class="p-3">
                    <p class="text-[10px] uppercase tracking-wider text-[var(--text-muted)]">R² Perfil</p>
                    <p class="font-mono text-[15px] font-semibold text-[var(--accent-text)] tabular-nums mt-0.5">
                      {{ Number(activeCandidate.details?.profile_r2 ?? 0).toFixed(3) }}
                    </p>
                  </div>
                  <div class="p-3">
                    <p class="text-[10px] uppercase tracking-wider text-[var(--text-muted)]">Cobertura</p>
                    <p class="font-mono text-[15px] font-semibold text-[var(--text-primary)] tabular-nums mt-0.5">
                      {{ ((activeCandidate.details?.exp_coverage || 0) * 100).toFixed(0) }}%
                    </p>
                  </div>
                  <div class="p-3">
                    <p class="text-[10px] uppercase tracking-wider text-[var(--text-muted)]">Fantasmas</p>
                    <p class="font-mono text-[15px] font-semibold text-[var(--text-primary)] tabular-nums mt-0.5">
                      {{ ((activeCandidate.details?.ghost_fraction || 0) * 100).toFixed(1) }}%
                    </p>
                  </div>
                  <div class="p-3">
                    <p class="text-[10px] uppercase tracking-wider text-[var(--text-muted)]">Zero-Shift</p>
                    <p class="font-mono text-[15px] font-semibold text-[var(--text-primary)] tabular-nums mt-0.5">
                      {{ Number(activeCandidate.details?.zero_shift ?? 0).toFixed(3) }}°
                    </p>
                  </div>
                  <div class="p-3">
                    <p class="text-[10px] uppercase tracking-wider text-[var(--text-muted)]">Textura r</p>
                    <p class="font-mono text-[15px] font-semibold text-[var(--text-primary)] tabular-nums mt-0.5">
                      {{ Number(activeCandidate.details?.r_pref ?? 1).toFixed(2) }}
                    </p>
                  </div>
                </div>
              </div>

              <div v-else class="sci-banner sci-banner-info">
                <p class="text-[12.5px] text-[var(--text-primary)]">
                  Perfil preliminar por picos Hanawalt. Ejecuta <b>Refinar Rietveld</b> para ajustar celda unitaria, Caglioti y factores de estructura |F|².
                </p>
              </div>

              <div class="border border-[var(--border-subtle)]">
                <div class="px-3 py-1.5 border-b border-[var(--border-subtle)] bg-[var(--bg-subtle)] flex items-center justify-between">
                  <span class="sci-label">
                    {{ activeCandidate.is_refined ? 'Celda Unitaria Refinada' : 'Celda Unitaria de Referencia (COD)' }}
                  </span>
                  <span class="font-mono text-[11px] text-[var(--text-muted)]">Å / °</span>
                </div>
                <div class="grid grid-cols-3 sm:grid-cols-6 divide-x divide-y sm:divide-y-0 divide-[var(--border-subtle)]">
                  <div v-for="cell in activeCellReadout" :key="cell.label" class="p-2.5">
                    <p class="text-[10px] font-mono text-[var(--text-muted)]">{{ cell.label }}</p>
                    <p class="font-mono text-[13px] font-medium text-[var(--text-primary)] tabular-nums mt-0.5">
                      {{ cell.val != null ? Number(cell.val).toFixed(cell.dec) : '—' }}
                    </p>
                  </div>
                </div>
              </div>
            </div>
          </template>
        </section>
      </div>
    </div>

    <div
      v-if="isFullscreenOpen && activeCandidate && drxData"
      class="fixed inset-0 z-50 bg-black/60 flex items-center justify-center p-6"
      @click.self="isFullscreenOpen = false"
    >
      <div class="sci-panel w-full max-w-[1400px] max-h-[92vh] flex flex-col overflow-hidden">
        <div class="sci-panel-header">
          <div class="flex items-center gap-3">
            <span class="font-semibold text-[15px]">{{ activeCandidate.name || activeCandidate.formula }}</span>
            <span class="font-mono text-xs text-[var(--accent-text)]">
              <FormulaText :formula="activeCandidate.formula" />
            </span>
            <span class="sci-tag">COD {{ activeCandidate.id }}</span>
          </div>
          <button @click="isFullscreenOpen = false" class="sci-btn sci-btn-secondary h-7 px-2.5 text-xs">
            Cerrar (Esc)
          </button>
        </div>
        <div class="p-4 overflow-y-auto">
          <XrdChart
            :two-theta="drxData.twoTheta"
            :intensity="drxData.intensity"
            :theoretical-data="theoreticalData"
            :title="`COD ${activeCandidate.id} — ${activeCandidate.formula || ''}`"
            :height="560"
            :show-residual="Boolean(activeCandidate.is_refined)"
          />
        </div>
      </div>
    </div>

    <div
      v-if="isMultiphaseModalOpen && multiphaseResult && drxData"
      class="fixed inset-0 z-50 bg-black/60 flex items-center justify-center p-6"
      @click.self="isMultiphaseModalOpen = false"
    >
      <div class="sci-panel w-full max-w-[1360px] max-h-[92vh] flex flex-col overflow-hidden">
        <div class="sci-panel-header">
          <div>
            <p class="sci-label">Análisis Cuantitativo de Fases (QPA)</p>
            <div class="flex flex-wrap items-center gap-3 mt-0.5">
              <span class="font-semibold text-[16px]">Refinamiento Rietveld Multifase</span>
              <span class="sci-tag sci-tag-success tabular-nums">R'wp {{ multiphaseResult.r_wp_net }}%</span>
              <span class="sci-tag sci-tag-accent tabular-nums">R² {{ multiphaseResult.profile_r2 }}</span>
              <span class="sci-tag tabular-nums">
                Cobertura {{ ((multiphaseResult.exp_coverage || 0) * 100).toFixed(0) }}%
              </span>
            </div>
          </div>
          <button @click="isMultiphaseModalOpen = false" class="sci-btn sci-btn-secondary h-7 px-2.5 text-xs">
            Cerrar
          </button>
        </div>

        <div class="p-5 overflow-y-auto space-y-5">
          <XrdChart
            :two-theta="drxData.twoTheta"
            :intensity="drxData.intensity"
            :theoretical-data="{ x: drxData.twoTheta, y: multiphaseResult.refined_y }"
            title="Ajuste Combinado Multifase"
            :height="420"
            :show-residual="true"
          />

          <div class="border border-[var(--border-subtle)] overflow-x-auto">
            <table class="sci-table">
              <thead>
                <tr>
                  <th class="w-24">COD ID</th>
                  <th>Fase / Fórmula</th>
                  <th class="w-32">Grupo Espacial</th>
                  <th class="w-56">Fracción Másica Aprox. (% wt)</th>
                  <th class="w-36 text-right">Área Difractada (%)</th>
                </tr>
              </thead>
              <tbody>
                <tr v-for="ph in multiphaseResult.phases" :key="ph.id">
                  <td class="font-mono tabular-nums text-[var(--accent-text)]">{{ ph.id }}</td>
                  <td>
                    <span class="font-medium text-[var(--text-primary)] mr-2">{{ ph.name || 'Fase' }}</span>
                    <span class="font-mono text-xs text-[var(--text-secondary)]">
                      <FormulaText :formula="ph.formula" />
                    </span>
                  </td>
                  <td class="font-mono text-xs text-[var(--text-secondary)]">{{ ph.space_group || '—' }}</td>
                  <td>
                    <div class="flex items-center gap-3">
                      <span class="font-mono tabular-nums font-semibold w-14">
                        {{ ph.approx_wt_pct != null ? `${ph.approx_wt_pct}%` : '—' }}
                      </span>
                      <div class="flex-1 h-1.5 bg-[var(--bg-subtle)]">
                        <div
                          class="h-full bg-[var(--support-success)]"
                          :style="{ width: `${Math.min(100, Number(ph.approx_wt_pct ?? ph.intensity_share_pct ?? 0))}%` }"
                        ></div>
                      </div>
                    </div>
                  </td>
                  <td class="font-mono tabular-nums text-right text-[var(--text-secondary)]">
                    {{ ph.intensity_share_pct }}%
                  </td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  </div>
</template>
