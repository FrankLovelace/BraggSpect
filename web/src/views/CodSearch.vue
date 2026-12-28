<script setup lang="ts">
import { ref } from 'vue';
import axios from 'axios';
import XrdChart from '../components/XrDChart.vue';
import FormulaText from '../components/FormulaText.vue';
import { CS_API_BASE, PY_API_BASE } from '../utils/api';
import { ANODE_SPECS } from '../utils/formatters';

interface SimulatedReflection {
  tth: number;
  weight: number;
}

const query = ref('');
const anode = ref('Cu');
const results = ref<any[]>([]);
const selected = ref<any>(null);
const searching = ref(false);
const loadingPattern = ref(false);
const errorMessage = ref('');
const simX = ref<number[]>([]);
const simY = ref<number[]>([]);
const reflections = ref<SimulatedReflection[]>([]);
const selectedMeta = ref<{ spaceGroup: string; crystalSystem: string; hasSf: boolean } | null>(null);

const synthesizePattern = (tthArr: number[], weightsArr: number[], tMin = 5, tMax = 90) => {
  const nPts = 1700;
  const step = (tMax - tMin) / (nPts - 1);
  const xs = new Array<number>(nPts);
  const ys = new Array<number>(nPts).fill(0);
  const fwhm = 0.14;
  const sig = fwhm * 0.4246609;
  const hf = fwhm * 0.5;
  const inv2Sig2 = 1 / (2 * sig * sig);
  const invHf2 = 1 / (hf * hf);

  for (let i = 0; i < nPts; i++) {
    const xv = tMin + i * step;
    xs[i] = Number(xv.toFixed(3));
    let acc = 0;
    for (let j = 0; j < tthArr.length; j++) {
      const dx = xv - (tthArr[j] ?? 0);
      if (Math.abs(dx) < 2.0) {
        const dx2 = dx * dx;
        const g = Math.exp(-dx2 * inv2Sig2);
        const l = 1 / (1 + dx2 * invHf2);
        acc += (weightsArr[j] ?? 0) * (0.35 * l + 0.65 * g);
      }
    }
    ys[i] = acc;
  }
  const peak = ys.reduce((m, v) => Math.max(m, v), 0);
  if (peak > 0) {
    for (let i = 0; i < nPts; i++) {
      ys[i] = Number(((ys[i]! / peak) * 100).toFixed(3));
    }
  }
  return { xs, ys };
};

const search = async () => {
  const term = query.value.trim();
  if (!term) return;
  searching.value = true;
  errorMessage.value = '';
  try {
    const res = await axios.get(`${CS_API_BASE}/api/search/${encodeURIComponent(term)}`);
    results.value = Array.isArray(res.data) ? res.data : [];
    if (results.value.length > 0) {
      await selectEntry(results.value[0]);
    } else {
      selected.value = null;
      simX.value = [];
      simY.value = [];
      reflections.value = [];
    }
  } catch (err: unknown) {
    const msg = axios.isAxiosError(err) ? err.message : 'Error consultando el catálogo COD';
    errorMessage.value = `No se pudo consultar COD (:7071): ${msg}`;
  } finally {
    searching.value = false;
  }
};

const selectEntry = async (entry: any) => {
  selected.value = entry;
  loadingPattern.value = true;
  simX.value = [];
  simY.value = [];
  reflections.value = [];
  selectedMeta.value = null;

  try {
    const gridX = Array.from({ length: 171 }, (_, i) => 5 + i * 0.5);
    const gridY = gridX.map(() => 10);
    const res = await axios.post(`${PY_API_BASE}/api/math/cif-reflections`, {
      x: gridX,
      y: gridY,
      candidates: [entry],
      anode: anode.value,
      use_cif: true,
    });
    const prof = res.data?.candidates?.[0];
    if (prof && Array.isArray(prof.tth) && Array.isArray(prof.weights)) {
      const { xs, ys } = synthesizePattern(prof.tth, prof.weights, 5, 90);
      simX.value = xs;
      simY.value = ys;
      const paired: SimulatedReflection[] = prof.tth
        .map((t: number, idx: number) => ({ tth: Number(t), weight: Number(prof.weights[idx] ?? 0) * 100 }))
        .sort((a: SimulatedReflection, b: SimulatedReflection) => b.weight - a.weight)
        .slice(0, 12);
      reflections.value = paired;
      selectedMeta.value = {
        spaceGroup: String(prof.space_group || entry.spaceGroup || ''),
        crystalSystem: String(prof.crystal_system || ''),
        hasSf: Boolean(prof.has_structure_factors),
      };
    }
  } catch {
    selectedMeta.value = {
      spaceGroup: String(entry.spaceGroup || ''),
      crystalSystem: '',
      hasSf: false,
    };
  } finally {
    loadingPattern.value = false;
  }
};
</script>

<template>
  <div class="h-full flex flex-col overflow-hidden">
    <div class="shrink-0 bg-[var(--bg-surface)] border-b border-[var(--border-subtle)] px-6 py-3.5 flex flex-wrap items-center justify-between gap-4">
      <div>
        <p class="sci-label">Base Cristalográfica · COD</p>
        <h1 class="text-[20px] font-semibold tracking-tight text-[var(--text-primary)] mt-0.5">
          Catálogo de Estructuras Cristalinas
        </h1>
      </div>

      <div class="flex flex-wrap items-center gap-2">
        <select v-model="anode" @change="selected && selectEntry(selected)" class="sci-input w-28 font-mono">
          <option v-for="a in ANODE_SPECS" :key="a.symbol" :value="a.symbol">{{ a.symbol }} Kα1</option>
        </select>
        <input
          v-model="query"
          @keyup.enter="search"
          placeholder="Fórmula química (ej. SiO2, Al2O3, Fe3O4)..."
          class="sci-input w-72 font-mono"
        />
        <button @click="search" :disabled="searching || !query.trim()" class="sci-btn sci-btn-primary">
          {{ searching ? 'Consultando...' : 'Buscar en COD' }}
        </button>
      </div>
    </div>

    <div v-if="errorMessage" class="shrink-0 px-6 pt-4">
      <div class="sci-banner sci-banner-error">
        <span class="text-[13px]">{{ errorMessage }}</span>
        <button @click="errorMessage = ''" class="sci-btn sci-btn-ghost h-6 px-2 text-xs">Cerrar</button>
      </div>
    </div>

    <div class="flex-1 min-h-0 grid grid-cols-1 lg:grid-cols-12 overflow-hidden">
      <div class="lg:col-span-4 border-r border-[var(--border-subtle)] bg-[var(--bg-surface)] flex flex-col min-h-0">
        <div class="sci-panel-header shrink-0">
          <span class="sci-label">Resultados</span>
          <span class="sci-tag tabular-nums">{{ results.length }} entradas</span>
        </div>

        <div class="flex-1 overflow-y-auto">
          <table class="sci-table">
            <thead>
              <tr>
                <th class="w-24">COD ID</th>
                <th>Fórmula / Mineral</th>
                <th class="w-24">Grupo</th>
              </tr>
            </thead>
            <tbody>
              <tr
                v-for="res in results"
                :key="res.id"
                @click="selectEntry(res)"
                :class="['cursor-pointer', selected?.id === res.id ? 'is-active' : '']"
              >
                <td class="font-mono tabular-nums text-[var(--accent-text)] font-medium">{{ res.id }}</td>
                <td>
                  <div class="font-mono font-medium text-[var(--text-primary)]">
                    <FormulaText :formula="res.formula" />
                  </div>
                  <div class="text-[11px] text-[var(--text-muted)] truncate max-w-[180px]">
                    {{ res.name || 'Sin nombre común' }}
                  </div>
                </td>
                <td class="font-mono text-[11px] text-[var(--text-secondary)]">
                  {{ res.spaceGroup || '—' }}
                </td>
              </tr>
              <tr v-if="results.length === 0">
                <td colspan="3" class="text-center py-10 text-[var(--text-muted)] text-xs">
                  Introduce una fórmula química para consultar la Crystallography Open Database.
                </td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>

      <div class="lg:col-span-8 overflow-y-auto p-6">
        <div v-if="!selected" class="sci-panel p-12 text-center max-w-lg mx-auto mt-10">
          <p class="text-[15px] font-semibold text-[var(--text-primary)]">Inspector Cristalográfico</p>
          <p class="text-[13px] text-[var(--text-secondary)] mt-1">
            Selecciona una estructura de la tabla izquierda para calcular su difractograma teórico |F<sub>hkl</sub>|² y consultar parámetros de celda.
          </p>
        </div>

        <div v-else class="space-y-5">
          <div class="sci-panel p-4 flex flex-wrap items-start justify-between gap-4">
            <div>
              <div class="flex flex-wrap items-center gap-2 mb-1">
                <span class="sci-tag sci-tag-accent">COD {{ selected.id }}</span>
                <span v-if="selectedMeta?.spaceGroup || selected.spaceGroup" class="sci-tag">
                  {{ selectedMeta?.spaceGroup || selected.spaceGroup }}
                </span>
                <span v-if="selectedMeta?.crystalSystem" class="sci-tag">
                  {{ selectedMeta.crystalSystem }}
                </span>
                <span v-if="selectedMeta?.hasSf" class="sci-tag sci-tag-success">CIF |F|²</span>
              </div>
              <h2 class="text-[18px] font-semibold text-[var(--text-primary)]">
                {{ selected.name || 'Estructura cristalina' }}
              </h2>
              <p class="font-mono text-[14px] text-[var(--text-secondary)] mt-0.5">
                <FormulaText :formula="selected.formula" />
              </p>
            </div>
          </div>

          <div class="sci-panel">
            <div class="sci-panel-header">
              <span class="sci-label">Parámetros de Celda Unitaria</span>
              <span class="font-mono text-[11px] text-[var(--text-muted)]">Longitudes (Å) · Ángulos (°)</span>
            </div>
            <div class="grid grid-cols-3 sm:grid-cols-6 divide-x divide-[var(--border-subtle)]">
              <div
                v-for="item in [
                  { k: 'a (Å)', v: selected.a, d: 4 },
                  { k: 'b (Å)', v: selected.b, d: 4 },
                  { k: 'c (Å)', v: selected.c, d: 4 },
                  { k: 'α (°)', v: selected.alpha, d: 2 },
                  { k: 'β (°)', v: selected.beta, d: 2 },
                  { k: 'γ (°)', v: selected.gamma, d: 2 },
                ]"
                :key="item.k"
                class="p-3"
              >
                <p class="text-[10px] font-mono uppercase text-[var(--text-muted)]">{{ item.k }}</p>
                <p class="font-mono text-[14px] font-semibold text-[var(--text-primary)] tabular-nums mt-0.5">
                  {{ item.v != null ? Number(item.v).toFixed(item.d) : '—' }}
                </p>
              </div>
            </div>
          </div>

          <div v-if="loadingPattern" class="sci-panel p-10 text-center font-mono text-xs text-[var(--text-secondary)]">
            Calculando reflexiones |F_hkl|² desde CIF (COD / caché)...
          </div>

          <XrdChart
            v-else-if="simX.length > 0"
            :two-theta="simX"
            :intensity="simY"
            :title="`Difractograma Simulado (${anode} Kα1) — COD ${selected.id}`"
            :height="360"
            :show-residual="false"
          />

          <section v-if="reflections.length > 0" class="sci-panel">
            <div class="sci-panel-header">
              <span class="sci-label">Reflexiones Principales Calculadas</span>
              <span class="sci-tag tabular-nums">Top {{ reflections.length }}</span>
            </div>
            <div class="overflow-x-auto">
              <table class="sci-table">
                <thead>
                  <tr>
                    <th class="w-16">#</th>
                    <th>2θ (°)</th>
                    <th>Intensidad Relativa (%)</th>
                  </tr>
                </thead>
                <tbody>
                  <tr v-for="(r, idx) in reflections" :key="idx">
                    <td class="font-mono tabular-nums text-[var(--text-muted)]">{{ String(idx + 1).padStart(2, '0') }}</td>
                    <td class="font-mono tabular-nums font-medium">{{ r.tth.toFixed(3) }}°</td>
                    <td>
                      <div class="flex items-center gap-3 max-w-sm">
                        <span class="font-mono tabular-nums w-12">{{ r.weight.toFixed(1) }}%</span>
                        <div class="flex-1 h-1.5 bg-[var(--bg-subtle)]">
                          <div class="h-full bg-[var(--accent)]" :style="{ width: `${Math.min(100, r.weight)}%` }"></div>
                        </div>
                      </div>
                    </td>
                  </tr>
                </tbody>
              </table>
            </div>
          </section>
        </div>
      </div>
    </div>
  </div>
</template>
