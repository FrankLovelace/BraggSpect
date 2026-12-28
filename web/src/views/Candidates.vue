<script setup lang="ts">
import { ref, onMounted, computed } from 'vue';
import { useRouter } from 'vue-router';
import axios from 'axios';
import XrdChart from '../components/XrDChart.vue';
import { detectWebGpu, runWebGpuRietveld, type WebGpuStatus } from '../utils/webgpuRietveld';

const ANODE_WL: Record<string, number> = {
  Cu: 1.5406,
  Co: 1.78897,
  Fe: 1.93604,
  Mo: 0.7093,
  Cr: 2.2897,
  Ag: 0.55941,
};

const router = useRouter();
const candidates = ref<any[]>([]);
const rawPool = ref<any[]>([]);
const drxData = ref<any>(null);
const selectedCandidate = ref<any>(null);
const theoreticalData = ref<any>(null);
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

const isModalOpen = ref(false);
const isMultiphaseModalOpen = ref(false);
const loading = ref(false);
const isRefining = ref(false);
const refiningLabel = ref('Poda de Rietveld');
const refiningDetail = ref('Refinando factores de estructura |F|² y simetría cristalina...');

const selectedIds = ref<Set<number>>(new Set());

const parseElementList = (raw: string): string[] =>
  raw
    .split(/[\s,;]+/)
    .map((s) => s.trim())
    .filter((s) => s.length > 0);

onMounted(async () => {
  const state = window.history.state;

  if (state && state.candidates) {
    const parsed = typeof state.candidates === 'string'
      ? JSON.parse(state.candidates)
      : state.candidates;
    parsed.sort((a: any, b: any) => (b.matchScore || 0) - (a.matchScore || 0));
    candidates.value = parsed;
    rawPool.value = parsed;
  }

  const savedData = localStorage.getItem('current_drx_data');
  if (savedData) {
    drxData.value = JSON.parse(savedData);
  }

  const [gpuInfo, devRes] = await Promise.all([
    detectWebGpu(),
    axios.get('http://localhost:8000/api/math/device').catch(() => null),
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
  if (backendPref.value === 'cpu') return 'CPU (Forzado)';
  if (dev.gpu_available) {
    const tag = String(dev.backend || 'gpu').toUpperCase();
    const vram = dev.vram_gb ? ` (${dev.vram_gb} GB)` : '';
    return `${tag} · ${dev.device_name}${vram}`;
  }
  return dev.device_name || 'CPU';
});

const formatBackendTag = (tag?: string): string => {
  const t = String(tag || '').toLowerCase();
  if (t === 'cuda') return 'CUDA';
  if (t === 'rocm') return 'ROCm';
  if (t === 'mps') return 'MPS';
  if (t === 'webgpu') return 'WebGPU';
  if (t === 'web-cpu') return 'Web-CPU';
  return 'CPU';
};

const allSelected = computed(() =>
  candidates.value.length > 0 && selectedIds.value.size === candidates.value.length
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
  runBatchRietveld(rawPool.value.length > 0 ? rawPool.value : candidates.value);
};

const clearElementFilters = () => {
  requiredElementsText.value = '';
  excludedElementsText.value = '';
  if (rawPool.value.length > 0) {
    candidates.value = [...rawPool.value];
    decision.value = null;
  }
};

const runBatchRietveld = async (overrideList?: any[]) => {
  const sourceList = overrideList
    ? overrideList
    : candidates.value.filter((c) => selectedIds.value.has(c.id));

  if (!drxData.value || sourceList.length === 0) return;

  isRefining.value = true;
  const anodeName = String(drxData.value.anode || 'Cu');
  const t0 = performance.now();

  try {
    if (engineMode.value === 'webgpu') {
      refiningLabel.value = webgpuStatus.value.available
        ? 'Rietveld WebGPU (Navegador)'
        : 'Rietveld Web (CPU Fallback)';
      refiningDetail.value = 'Extrayendo reflexiones CIF |F|² desde el servidor...';

      const reflRes = await axios.post('http://localhost:8000/api/math/cif-reflections', {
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
        anodeWl: ANODE_WL[anodeName] ?? 1.5406,
        candidates: extracted,
        onProgress: (done, total, currentName) => {
          refiningDetail.value = `Shader WGSL (${done + 1}/${total}): ${currentName}`;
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
      refiningDetail.value = 'Refinando factores de estructura |F|² y simetría cristalina...';

      const res = await axios.post('http://localhost:8000/api/math/rietveld-pruning', {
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
  } catch (e) {
    console.error('Rietveld Error:', e);
    alert('Error crítico en el motor de refinamiento.');
  } finally {
    isRefining.value = false;
  }
};

const runMultiphaseRietveld = async () => {
  if (!drxData.value || selectedIds.value.size < 2) return;
  const toRefine = candidates.value.filter((c) => selectedIds.value.has(c.id));

  isRefining.value = true;
  refiningLabel.value = `Rietveld Multifase (${toRefine.length} fases)`;

  try {
    const res = await axios.post('http://localhost:8000/api/math/rietveld-multiphase', {
      x: drxData.value.twoTheta,
      y: drxData.value.intensity,
      candidates: toRefine,
      anode: drxData.value.anode || 'Cu',
      use_cif: true,
    });
    multiphaseResult.value = res.data;
    isMultiphaseModalOpen.value = true;
  } catch (e) {
    console.error('Multiphase Error:', e);
    alert('Error ejecutando el refinamiento multifase.');
  } finally {
    isRefining.value = false;
  }
};

const searchResidualPhase = async () => {
  if (!drxData.value || !decision.value?.residual_peaks?.length || !candidates.value.length) return;
  const primary = candidates.value[0];
  if (!primary?.refined_y) return;

  isRefining.value = true;
  refiningLabel.value = 'Buscando fase residual en COD';

  try {
    const resSpec = await axios.post('http://localhost:8000/api/math/residual-peaks', {
      x: drxData.value.twoTheta,
      y: drxData.value.intensity,
      refined_y: primary.refined_y,
      anode: drxData.value.anode || 'Cu',
    });

    const dValues = (resSpec.data.residual_peaks || [])
      .map((p: any) => Number(p.d_spacing || 0))
      .filter((v: number) => v > 0);

    if (dValues.length === 0) {
      alert('No se detectaron picos residuales suficientes.');
      return;
    }

    const searchRes = await axios.post('http://localhost:7071/api/search/hanawalt', {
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
    }
  } catch (e) {
    console.error('Residual Search Error:', e);
    alert('No se pudo buscar la fase residual en la COD.');
  } finally {
    isRefining.value = false;
  }
};

const openComparison = async (c: any) => {
  if (!drxData.value) return;

  selectedCandidate.value = c;
  isModalOpen.value = true;
  loading.value = true;
  theoreticalData.value = null;

  if (c.is_refined && c.refined_y) {
    theoreticalData.value = { x: drxData.value.twoTheta, y: c.refined_y };
    loading.value = false;
    return;
  }

  try {
    const res = await axios.post('http://localhost:8000/api/math/simulate-peaks', {
      peaks: c.theoreticalPeaks || c.TheoreticalPeaks || [],
      anode: drxData.value.anode || 'Cu',
      tmin: drxData.value.twoTheta[0],
      tmax: drxData.value.twoTheta.at(-1),
    });
    theoreticalData.value = res.data;
  } catch (e) {
    console.error('Sim-Peaks Error:', e);
  } finally {
    loading.value = false;
  }
};

const decisionStyle = computed(() => {
  const status = decision.value?.status;
  if (status === 'CONFIRMED_SINGLE') return 'bg-emerald-950/60 border-emerald-500/60 text-emerald-100';
  if (status === 'AMBIGUOUS_TIE') return 'bg-amber-950/60 border-amber-500/60 text-amber-100';
  if (status === 'MULTIPHASE_SUSPECTED') return 'bg-indigo-950/60 border-indigo-500/60 text-indigo-100';
  return 'bg-red-950/60 border-red-500/60 text-red-100';
});

const decisionBadge = computed(() => {
  const status = decision.value?.status;
  if (status === 'CONFIRMED_SINGLE') return 'Candidato Único Confirmado';
  if (status === 'AMBIGUOUS_TIE') return 'Empate Físico / Isoestructural';
  if (status === 'MULTIPHASE_SUSPECTED') return 'Posible Muestra Multifase';
  return 'Sin Coincidencia Confiable';
});
</script>

<template>
  <div v-if="isRefining" class="fixed inset-0 bg-slate-950/90 z-[200] flex flex-col items-center justify-center backdrop-blur-md">
    <div class="relative w-32 h-32 mb-10">
      <div class="absolute inset-0 border-8 border-red-500/10 rounded-full"></div>
      <div class="absolute inset-0 border-8 border-t-red-600 rounded-full animate-spin"></div>
      <div class="absolute inset-0 flex items-center justify-center">
        <span class="text-red-500 font-bold font-mono text-lg animate-pulse">{{ engineMode === 'webgpu' ? 'GPU' : 'CIF' }}</span>
      </div>
    </div>
    <h2 class="text-3xl font-bold text-white mb-2 tracking-tight">{{ refiningLabel }}</h2>
    <p class="text-slate-400 font-mono text-sm">{{ refiningDetail }}</p>
  </div>

  <div class="p-8 h-full bg-slate-900 overflow-y-auto relative">
    <div class="flex flex-wrap justify-between items-center gap-4 mb-6 border-b border-slate-800 pb-6">
      <div>
        <h1 class="text-4xl font-black text-white tracking-tighter uppercase italic">Candidatos <span class="text-blue-500">Hanawalt</span></h1>
        <p class="text-slate-500 font-mono text-xs mt-1">Pool deduplicado: {{ candidates.length }} fases únicas</p>
      </div>

      <div class="flex flex-wrap items-center gap-3">
        <button @click="toggleSelectAll" class="px-4 py-2 rounded-lg bg-slate-800 text-slate-300 font-bold hover:bg-slate-700 transition">
          {{ allSelected ? 'Deseleccionar' : 'Marcar Todos' }}
        </button>
        <button
          @click="runBatchRietveld()"
          :disabled="selectedIds.size === 0"
          class="px-5 py-2.5 rounded-lg bg-red-600 text-white font-black uppercase tracking-wider shadow-lg shadow-red-900/40 hover:bg-red-500 disabled:opacity-30 transition-all"
        >
          Refinar Rietveld ({{ selectedIds.size }})
        </button>
        <button
          v-if="selectedIds.size >= 2"
          @click="runMultiphaseRietveld"
          class="px-5 py-2.5 rounded-lg bg-indigo-600 text-white font-black uppercase tracking-wider shadow-lg shadow-indigo-900/40 hover:bg-indigo-500 transition-all"
        >
          Multifase ({{ selectedIds.size }})
        </button>
        <button @click="router.back()" class="ml-2 p-2 text-slate-500 hover:text-white transition">
          <svg class="w-6 h-6" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M6 18L18 6M6 6l12 12"></path></svg>
        </button>
      </div>
    </div>

    <div class="mb-4 flex flex-wrap items-center justify-between gap-4 bg-slate-800/40 border border-slate-800 rounded-2xl p-4">
      <div class="flex flex-wrap items-center gap-3">
        <span class="text-[10px] font-black uppercase tracking-widest text-slate-400">Motor Rietveld</span>
        <div class="inline-flex rounded-xl bg-slate-950 p-1 border border-slate-700/80">
          <button
            @click="engineMode = 'backend'"
            :class="[
              'px-3 py-1.5 rounded-lg text-xs font-bold transition flex items-center gap-2',
              engineMode === 'backend' ? 'bg-blue-600 text-white shadow' : 'text-slate-400 hover:text-white'
            ]"
          >
            <span :class="['w-2 h-2 rounded-full', backendDevice?.gpu_available ? 'bg-emerald-400' : 'bg-slate-400']"></span>
            <span>Servidor: {{ backendBadgeLabel }}</span>
          </button>
          <button
            @click="engineMode = 'webgpu'"
            :class="[
              'px-3 py-1.5 rounded-lg text-xs font-bold transition flex items-center gap-2',
              engineMode === 'webgpu' ? 'bg-purple-600 text-white shadow' : 'text-slate-400 hover:text-white'
            ]"
          >
            <span :class="['w-2 h-2 rounded-full', webgpuStatus.available ? 'bg-emerald-400' : 'bg-amber-400']"></span>
            <span>{{ webgpuStatus.available ? webgpuStatus.label : 'WebGPU (Fallback CPU)' }}</span>
          </button>
        </div>

        <div v-if="engineMode === 'backend' && backendDevice?.gpu_available" class="inline-flex rounded-lg bg-slate-950 p-0.5 border border-slate-700/70">
          <button
            @click="backendPref = 'auto'"
            :class="['px-2.5 py-1 rounded text-[11px] font-mono font-bold transition', backendPref === 'auto' ? 'bg-emerald-600 text-white' : 'text-slate-400 hover:text-white']"
          >
            GPU ({{ String(backendDevice.backend || 'gpu').toUpperCase() }})
          </button>
          <button
            @click="backendPref = 'cpu'"
            :class="['px-2.5 py-1 rounded text-[11px] font-mono font-bold transition', backendPref === 'cpu' ? 'bg-slate-700 text-white' : 'text-slate-400 hover:text-white']"
          >
            CPU
          </button>
        </div>
      </div>

      <div v-if="lastComputeInfo" class="text-[11px] font-mono text-slate-300 bg-slate-950/70 border border-slate-700/70 px-3 py-1.5 rounded-lg">
        Último cálculo: <b class="text-emerald-400">{{ formatBackendTag(lastComputeInfo.backend) }}</b> · {{ lastComputeInfo.device }} · {{ lastComputeInfo.elapsedMs >= 1000 ? `${(lastComputeInfo.elapsedMs / 1000).toFixed(2)} s` : `${lastComputeInfo.elapsedMs} ms` }}
      </div>
    </div>

    <div class="mb-6 grid grid-cols-1 md:grid-cols-3 gap-4 bg-slate-800/40 border border-slate-800 rounded-2xl p-4">
      <div>
        <label class="block text-[10px] font-black uppercase tracking-widest text-slate-400 mb-1">Elementos Requeridos (XRF/EDS)</label>
        <input
          v-model="requiredElementsText"
          placeholder="Ej. Si, O"
          class="w-full bg-slate-900 border border-slate-700 rounded-lg px-3 py-2 text-sm text-white font-mono focus:outline-none focus:border-blue-500"
        />
      </div>
      <div>
        <label class="block text-[10px] font-black uppercase tracking-widest text-slate-400 mb-1">Elementos Excluidos</label>
        <input
          v-model="excludedElementsText"
          placeholder="Ej. Al, P, Co, Cr"
          class="w-full bg-slate-900 border border-slate-700 rounded-lg px-3 py-2 text-sm text-white font-mono focus:outline-none focus:border-red-500"
        />
      </div>
      <div class="flex items-end gap-2">
        <button
          @click="runBatchRietveld(rawPool.length ? rawPool : candidates)"
          :disabled="candidates.length === 0"
          class="flex-1 px-4 py-2 rounded-lg bg-blue-600 hover:bg-blue-500 text-white text-sm font-bold transition disabled:opacity-40"
        >
          Aplicar Filtro + Refinar
        </button>
        <button
          @click="clearElementFilters"
          class="px-3 py-2 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-300 text-sm font-bold transition"
        >
          Limpiar
        </button>
      </div>
    </div>

    <div v-if="decision" :class="['mb-8 p-5 rounded-2xl border-2', decisionStyle]">
      <div class="flex flex-wrap justify-between items-start gap-4">
        <div>
          <span class="text-[10px] font-black uppercase tracking-widest px-2.5 py-1 rounded-full bg-black/30 border border-white/15">
            {{ decisionBadge }}
          </span>
          <p class="mt-3 text-base font-bold">{{ decision.message }}</p>
        </div>

        <div v-if="decision.status === 'MULTIPHASE_SUSPECTED'" class="flex items-center gap-2">
          <button
            @click="searchResidualPhase"
            class="px-4 py-2 rounded-xl bg-indigo-500 hover:bg-indigo-400 text-white font-bold text-sm transition shadow-lg"
          >
            Buscar Fase Residual ({{ decision.residual_peaks?.length || 0 }} picos)
          </button>
        </div>
      </div>

      <div v-if="decision.distinguishing_elements?.length" class="mt-4 flex flex-wrap items-center gap-2">
        <span class="text-xs font-mono opacity-80">Desempatar por elemento:</span>
        <div v-for="el in decision.distinguishing_elements" :key="el" class="inline-flex items-center gap-1 bg-black/30 rounded-lg px-2 py-1 border border-white/10">
          <span class="font-mono font-bold text-xs px-1">{{ el }}</span>
          <button @click="addElementFilter(el, 'require')" class="text-[10px] px-1.5 py-0.5 rounded bg-emerald-600/80 hover:bg-emerald-500 text-white font-bold">
            + Presente
          </button>
          <button @click="addElementFilter(el, 'exclude')" class="text-[10px] px-1.5 py-0.5 rounded bg-red-600/80 hover:bg-red-500 text-white font-bold">
            - Ausente
          </button>
        </div>
      </div>
    </div>

    <div class="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6">
      <div
        v-for="c in candidates"
        :key="c.id"
        @click="openComparison(c)"
        :class="[
          'group p-5 rounded-2xl border-2 transition-all duration-300 relative overflow-hidden cursor-pointer',
          decision?.winner_id === c.id && decision?.status === 'CONFIRMED_SINGLE'
            ? 'bg-emerald-600/10 border-emerald-500 shadow-2xl shadow-emerald-900/30'
            : selectedIds.has(c.id)
              ? 'bg-blue-600/10 border-blue-500 shadow-2xl shadow-blue-900/20'
              : 'bg-slate-800/40 border-slate-800 hover:border-slate-600'
        ]"
      >
        <div class="absolute top-4 left-4 z-10" @click.stop>
          <input
            type="checkbox"
            :checked="selectedIds.has(c.id)"
            @change="(e) => toggleCandidate(c.id, e)"
            class="w-5 h-5 rounded border-slate-700 bg-slate-900 text-blue-500 focus:ring-0 cursor-pointer"
          />
        </div>

        <div class="absolute top-4 right-4 text-right">
          <p class="text-[10px] text-slate-500 font-black uppercase">{{ c.is_refined ? 'Confianza (FOM)' : 'Match Search' }}</p>
          <p :class="['text-2xl font-black italic leading-none', (c.matchScore || 0) >= 80 ? 'text-green-400' : ((c.matchScore || 0) >= 55 ? 'text-yellow-400' : 'text-orange-600')]">
            {{ (c.matchScore || 0).toFixed(1) }}%
          </p>
        </div>

        <div class="mt-6 ml-2">
          <div class="flex flex-wrap items-center gap-1.5">
            <span class="text-[10px] font-mono text-blue-400 bg-blue-500/10 px-2 py-0.5 rounded">COD: {{ c.id }}</span>
            <span v-if="c.space_group || c.spaceGroup" class="text-[10px] font-mono text-purple-300 bg-purple-500/15 px-2 py-0.5 rounded">
              {{ c.space_group || c.spaceGroup }}
            </span>
            <span v-if="(c.cluster_size || c.clusterSize || 1) > 1" class="text-[10px] font-mono text-slate-300 bg-slate-700/70 px-2 py-0.5 rounded">
              {{ c.cluster_size || c.clusterSize }} variantes
            </span>
            <span v-if="c.has_structure_factors" class="text-[10px] font-mono text-emerald-300 bg-emerald-500/15 px-2 py-0.5 rounded">
              CIF |F|²
            </span>
            <span v-if="c.is_refined && c.compute_backend" class="text-[10px] font-mono text-cyan-300 bg-cyan-500/15 px-2 py-0.5 rounded">
              {{ formatBackendTag(c.compute_backend) }}
            </span>
          </div>

          <h3 class="text-xl font-bold text-white mt-2 leading-tight truncate pr-16">{{ c.name || 'Fase Desconocida' }}</h3>
          <p class="text-xs text-slate-400 font-mono italic mb-4">{{ c.formula }}</p>

          <div class="flex gap-4 text-[11px] font-mono text-slate-500 border-t border-slate-700/50 pt-4">
            <span>a: <b class="text-slate-300">{{ (c.refined_cell?.a ?? c.a)?.toFixed(2) }}</b></span>
            <span>b: <b class="text-slate-300">{{ (c.refined_cell?.b ?? c.b)?.toFixed(2) }}</b></span>
            <span>c: <b class="text-slate-300">{{ (c.refined_cell?.c ?? c.c)?.toFixed(2) }}</b></span>
          </div>

          <div v-if="c.is_refined" class="mt-4 grid grid-cols-3 gap-2 p-3 bg-slate-950/50 rounded-xl border border-blue-500/20">
            <div class="flex flex-col">
              <span class="text-[9px] text-slate-500 uppercase">R'wp</span>
              <span class="text-xs font-bold text-emerald-400">{{ c.details?.r_wp_net?.toFixed(1) }}%</span>
            </div>
            <div class="flex flex-col">
              <span class="text-[9px] text-slate-500 uppercase">R² Perfil</span>
              <span class="text-xs font-bold text-blue-400">{{ c.details?.profile_r2?.toFixed(3) }}</span>
            </div>
            <div class="flex flex-col">
              <span class="text-[9px] text-slate-500 uppercase">Cobertura</span>
              <span class="text-xs font-bold text-amber-300">{{ ((c.details?.exp_coverage || 0) * 100).toFixed(0) }}%</span>
            </div>
          </div>
        </div>
      </div>
    </div>

    <div v-if="isModalOpen && selectedCandidate" class="fixed inset-0 z-[210] flex items-center justify-center p-6 bg-slate-950/90 backdrop-blur-sm">
      <div class="bg-slate-900 border border-slate-700 w-full max-w-6xl max-h-[95vh] rounded-3xl shadow-2xl flex flex-col overflow-hidden">
        <div class="p-6 border-b border-slate-800 flex justify-between items-center bg-slate-800/20">
          <div>
            <div class="flex items-center gap-3">
              <h2 class="text-3xl font-black text-white tracking-tighter">{{ selectedCandidate?.name }}</h2>
              <span v-if="selectedCandidate?.has_structure_factors" class="text-[10px] bg-emerald-500/20 text-emerald-300 px-2 py-1 rounded-full font-bold border border-emerald-500/30 uppercase tracking-widest">
                Rietveld CIF |F|²
              </span>
            </div>
            <p class="text-sm text-slate-400 font-mono mt-1">
              {{ selectedCandidate?.formula }} | COD ID: {{ selectedCandidate?.id }}
              <span v-if="selectedCandidate?.space_group"> | {{ selectedCandidate.space_group }} ({{ selectedCandidate.crystal_system }})</span>
            </p>
          </div>
          <button @click="isModalOpen = false" class="text-slate-500 hover:text-white transition p-2">
            <svg class="w-8 h-8" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M6 18L18 6M6 6l12 12"></path></svg>
          </button>
        </div>

        <div class="p-8 overflow-y-auto">
          <div class="bg-slate-950 p-6 rounded-2xl border border-slate-800 shadow-inner relative">
            <div v-if="loading" class="absolute inset-0 flex flex-col items-center justify-center bg-slate-950/60 z-10 rounded-2xl">
              <div class="w-10 h-10 border-4 border-blue-500/20 border-t-blue-500 rounded-full animate-spin mb-4"></div>
              <span class="text-blue-400 font-bold font-mono text-xs uppercase tracking-widest">Generando Perfil...</span>
            </div>

            <XrdChart
              v-if="drxData && !loading"
              :two-theta="drxData.twoTheta"
              :intensity="drxData.intensity"
              :theoretical-data="theoreticalData"
            />
          </div>

          <div class="grid grid-cols-1 md:grid-cols-3 gap-8 mt-8">
            <div class="bg-slate-800/30 p-5 rounded-2xl border border-slate-700/50">
              <h4 class="text-[10px] font-black text-slate-500 uppercase tracking-widest mb-4">Celda Refinada (Å / °)</h4>
              <div class="grid grid-cols-3 gap-4">
                <div
                  v-for="(v, k) in {
                    a: selectedCandidate.refined_cell?.a ?? selectedCandidate.a,
                    b: selectedCandidate.refined_cell?.b ?? selectedCandidate.b,
                    c: selectedCandidate.refined_cell?.c ?? selectedCandidate.c,
                    α: selectedCandidate.refined_cell?.alpha ?? selectedCandidate.alpha,
                    β: selectedCandidate.refined_cell?.beta ?? selectedCandidate.beta,
                    γ: selectedCandidate.refined_cell?.gamma ?? selectedCandidate.gamma
                  }"
                  :key="k"
                >
                  <p class="text-[10px] text-slate-500 uppercase">{{ k }}</p>
                  <p class="text-lg font-mono text-white">{{ v ? Number(v).toFixed(3) : '90.000' }}</p>
                </div>
              </div>
            </div>

            <div class="bg-slate-800/30 p-5 rounded-2xl border border-slate-700/50 col-span-2">
              <h4 class="text-[10px] font-black text-slate-500 uppercase tracking-widest mb-4">Métricas de Calidad del Ajuste</h4>
              <div v-if="selectedCandidate.is_refined" class="grid grid-cols-3 md:grid-cols-6 gap-4">
                <div>
                  <p class="text-[9px] text-slate-500 uppercase">R'wp (neto)</p>
                  <p class="text-xl font-bold text-emerald-400">{{ selectedCandidate.details?.r_wp_net?.toFixed(1) }}%</p>
                </div>
                <div>
                  <p class="text-[9px] text-slate-500 uppercase">R² Perfil</p>
                  <p class="text-xl font-bold text-blue-400">{{ selectedCandidate.details?.profile_r2?.toFixed(3) }}</p>
                </div>
                <div>
                  <p class="text-[9px] text-slate-500 uppercase">Cobertura</p>
                  <p class="text-xl font-bold text-amber-300">{{ ((selectedCandidate.details?.exp_coverage || 0) * 100).toFixed(0) }}%</p>
                </div>
                <div>
                  <p class="text-[9px] text-slate-500 uppercase">Fantasmas</p>
                  <p class="text-xl font-bold text-orange-400">{{ ((selectedCandidate.details?.ghost_fraction || 0) * 100).toFixed(1) }}%</p>
                </div>
                <div>
                  <p class="text-[9px] text-slate-500 uppercase">Zero-Shift</p>
                  <p class="text-xl font-bold text-white">{{ selectedCandidate.details?.zero_shift?.toFixed(3) }}°</p>
                </div>
                <div>
                  <p class="text-[9px] text-slate-500 uppercase">Textura (r)</p>
                  <p class="text-xl font-bold text-purple-300">{{ selectedCandidate.details?.r_pref?.toFixed(2) }}</p>
                </div>
              </div>
              <p v-else class="text-slate-600 italic text-sm py-4">Inicie el refinamiento Rietveld para ver las métricas físicas detalladas.</p>
            </div>
          </div>
        </div>
      </div>
    </div>

    <div v-if="isMultiphaseModalOpen && multiphaseResult" class="fixed inset-0 z-[220] flex items-center justify-center p-6 bg-slate-950/90 backdrop-blur-sm">
      <div class="bg-slate-900 border border-indigo-700/60 w-full max-w-6xl max-h-[95vh] rounded-3xl shadow-2xl flex flex-col overflow-hidden">
        <div class="p-6 border-b border-slate-800 flex justify-between items-center bg-indigo-950/30">
          <div>
            <h2 class="text-3xl font-black text-white tracking-tighter">Refinamiento Rietveld Multifase</h2>
            <p class="text-sm text-indigo-300 font-mono mt-1">
              R'wp: {{ multiphaseResult.r_wp_net }}% | R²: {{ multiphaseResult.profile_r2 }} | Cobertura: {{ ((multiphaseResult.exp_coverage || 0) * 100).toFixed(0) }}%
            </p>
          </div>
          <button @click="isMultiphaseModalOpen = false" class="text-slate-400 hover:text-white transition p-2">
            <svg class="w-8 h-8" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M6 18L18 6M6 6l12 12"></path></svg>
          </button>
        </div>

        <div class="p-8 overflow-y-auto space-y-6">
          <div class="bg-slate-950 p-6 rounded-2xl border border-slate-800">
            <XrdChart
              v-if="drxData"
              :two-theta="drxData.twoTheta"
              :intensity="drxData.intensity"
              :theoretical-data="{ x: drxData.twoTheta, y: multiphaseResult.refined_y }"
            />
          </div>

          <div class="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
            <div v-for="ph in multiphaseResult.phases" :key="ph.id" class="bg-slate-800/50 border border-slate-700 rounded-2xl p-4">
              <div class="flex justify-between items-start">
                <div>
                  <span class="text-[10px] font-mono text-indigo-300">COD {{ ph.id }} | {{ ph.space_group }}</span>
                  <h4 class="text-lg font-bold text-white">{{ ph.name || ph.formula }}</h4>
                  <p class="text-xs font-mono text-slate-400">{{ ph.formula }}</p>
                </div>
                <div class="text-right">
                  <p class="text-[10px] uppercase text-slate-400">Peso aprox.</p>
                  <p class="text-2xl font-black text-emerald-400">{{ ph.approx_wt_pct != null ? `${ph.approx_wt_pct}%` : `${ph.intensity_share_pct}%` }}</p>
                </div>
              </div>
              <p class="mt-3 text-xs font-mono text-slate-400">Área difractada: {{ ph.intensity_share_pct }}%</p>
            </div>
          </div>
        </div>
      </div>
    </div>
  </div>
</template>
