<script setup lang="ts">
import { computed, onMounted, ref } from 'vue';
import { useRouter } from 'vue-router';
import axios from 'axios';
import XrdChart from '../components/XrDChart.vue';
import { CS_API_BASE } from '../utils/api';
import { ANODE_WL_MAP } from '../utils/formatters';
import { setActiveSample } from '../utils/workbenchState';

interface ExtractedPeak {
  two_theta: number;
  d_spacing: number;
  intensity: number;
  rel_intensity?: number;
}

const router = useRouter();
const drxData = ref<any>(null);
const showPeakMarkers = ref(true);
const loading = ref(false);
const loadingStep = ref('');
const errorMessage = ref('');

onMounted(() => {
  const stateData = history.state?.drxData;
  if (stateData) {
    drxData.value = typeof stateData === 'string' ? JSON.parse(stateData) : stateData;
    localStorage.setItem('current_drx_data', JSON.stringify(drxData.value));
    setActiveSample(drxData.value);
    return;
  }
  const saved = localStorage.getItem('current_drx_data');
  if (saved) {
    drxData.value = JSON.parse(saved);
    setActiveSample(drxData.value);
  }
});

const peaks = computed<ExtractedPeak[]>(() => {
  const raw = drxData.value?.topPeaks;
  return Array.isArray(raw) ? raw : [];
});

const maxPeakIntensity = computed(() =>
  peaks.value.reduce((m, p) => Math.max(m, Number(p.intensity || 0)), 1),
);

const scanRangeLabel = computed(() => {
  const tth = drxData.value?.twoTheta;
  if (!Array.isArray(tth) || tth.length === 0) return '—';
  return `${Number(tth[0]).toFixed(2)}° – ${Number(tth[tth.length - 1]).toFixed(2)}°`;
});

const anodeWl = computed(() => ANODE_WL_MAP[String(drxData.value?.anode || 'Cu')] ?? 1.5406);

const searchInCOD = async () => {
  if (!drxData.value) return;
  loading.value = true;
  errorMessage.value = '';
  loadingStep.value = 'Consultando índice Hanawalt (515k fases COD) y ejecutando scoring bidireccional...';

  const dValuesList = peaks.value
    .map((p: any) => Number(p.d_spacing || p.dSpacing || p.DSpacing || 0))
    .filter((v: number) => v > 0);

  const payload = {
    dValues: dValuesList,
    x: Array.from(drxData.value.twoTheta || []),
    y: Array.from(drxData.value.intensity || []),
    anode: String(drxData.value.anode || 'Cu'),
  };

  try {
    const response = await axios.post(`${CS_API_BASE}/api/search/hanawalt`, payload);
    localStorage.setItem('current_drx_data', JSON.stringify(drxData.value));
    localStorage.setItem('current_candidates_pool', JSON.stringify(response.data || []));

    await router.push({
      path: '/candidates',
      state: {
        candidates: JSON.stringify(response.data),
      },
    });
  } catch (err: unknown) {
    const msg = axios.isAxiosError(err)
      ? String(err.response?.data?.error || err.response?.data || err.message)
      : 'El servidor rechazó la búsqueda o el servicio Python no responde.';
    errorMessage.value = `Error en Search-Match COD: ${msg}`;
  } finally {
    loading.value = false;
  }
};
</script>

<template>
  <div class="h-full flex flex-col overflow-hidden">
    <div class="shrink-0 bg-[var(--bg-surface)] border-b border-[var(--border-subtle)] px-6 py-3.5 flex flex-wrap items-center justify-between gap-4">
      <div class="min-w-0">
        <p class="sci-label">Paso 02 · Difractograma y Extracción de Picos</p>
        <div class="flex flex-wrap items-baseline gap-3 mt-0.5">
          <h1 class="text-[20px] font-semibold tracking-tight text-[var(--text-primary)] truncate">
            {{ drxData?.sampleName || 'Difractograma sin cargar' }}
          </h1>
          <div v-if="drxData" class="flex flex-wrap items-center gap-2 font-mono text-[11.5px] text-[var(--text-secondary)]">
            <span class="sci-tag sci-tag-accent">{{ drxData.anode || 'Cu' }} Kα1 ({{ anodeWl.toFixed(4) }} Å)</span>
            <span class="sci-tag tabular-nums">{{ scanRangeLabel }}</span>
            <span class="sci-tag tabular-nums">{{ (drxData.twoTheta?.length || 0).toLocaleString('es-MX') }} pts</span>
            <span class="sci-tag tabular-nums">{{ peaks.length }} picos</span>
          </div>
        </div>
      </div>

      <div class="flex flex-wrap items-center gap-2">
        <router-link to="/" class="sci-btn sci-btn-secondary no-underline">
          Nueva muestra
        </router-link>
        <button
          v-if="drxData && peaks.length > 0"
          @click="showPeakMarkers = !showPeakMarkers"
          class="sci-btn sci-btn-secondary"
        >
          {{ showPeakMarkers ? 'Ocultar marcadores d' : 'Mostrar marcadores d' }}
        </button>
        <button
          v-if="drxData && peaks.length > 0"
          @click="searchInCOD"
          :disabled="loading"
          class="sci-btn sci-btn-primary"
        >
          <span>{{ loading ? 'Buscando en COD...' : 'Buscar Fases en COD (Search-Match)' }}</span>
          <span class="font-mono text-xs">→</span>
        </button>
      </div>
    </div>

    <div v-if="loading" class="shrink-0 px-6 py-2.5 bg-[var(--accent-tint)] border-b border-[var(--border-subtle)] flex items-center justify-between text-xs font-mono text-[var(--accent-text)]">
      <span>{{ loadingStep }}</span>
      <span class="animate-pulse">EN PROCESO</span>
    </div>

    <div class="flex-1 overflow-y-auto p-6">
      <div v-if="!drxData" class="sci-panel p-10 text-center max-w-xl mx-auto mt-10">
        <p class="text-[15px] font-semibold text-[var(--text-primary)]">No hay difractograma cargado</p>
        <p class="text-[13px] text-[var(--text-secondary)] mt-1 mb-4">
          Importa un archivo CSV/TXT en el paso de adquisición para visualizar el patrón y extraer picos Bragg.
        </p>
        <router-link to="/" class="sci-btn sci-btn-primary no-underline">Ir a Adquisición</router-link>
      </div>

      <div v-else class="space-y-5 max-w-[1600px]">
        <div v-if="errorMessage" class="sci-banner sci-banner-error">
          <div class="text-[13px]">
            <span class="font-semibold text-[var(--support-error)] mr-2">Error de búsqueda</span>
            <span>{{ errorMessage }}</span>
          </div>
          <button @click="errorMessage = ''" class="sci-btn sci-btn-ghost h-6 px-2 text-xs">Cerrar</button>
        </div>

        <XrdChart
          :two-theta="drxData.twoTheta"
          :intensity="drxData.intensity"
          :peaks="showPeakMarkers ? peaks : []"
          :title="`Patrón Experimental — ${drxData.sampleName || 'Muestra'}`"
          :height="410"
          :show-residual="false"
        />

        <section class="sci-panel">
          <div class="sci-panel-header">
            <div class="flex items-center gap-3">
              <span class="sci-label">Picos Principales Extraídos (Hanawalt / Ley de Bragg)</span>
              <span class="sci-tag tabular-nums">{{ peaks.length }} reflexiones</span>
            </div>
            <span class="font-mono text-[11px] text-[var(--text-muted)]">2d sin θ = λ ({{ anodeWl.toFixed(4) }} Å)</span>
          </div>

          <div class="overflow-x-auto">
            <table class="sci-table">
              <thead>
                <tr>
                  <th class="w-16">Orden</th>
                  <th class="w-36">Ángulo 2θ (°)</th>
                  <th class="w-40">Espaciado d (Å)</th>
                  <th class="w-56">Intensidad Relativa (%)</th>
                  <th class="w-40 text-right">Intensidad Neta (u.a.)</th>
                </tr>
              </thead>
              <tbody>
                <tr v-for="(peak, index) in peaks" :key="index">
                  <td class="font-mono tabular-nums text-[var(--text-muted)]">
                    {{ String(index + 1).padStart(2, '0') }}
                  </td>
                  <td class="font-mono tabular-nums font-medium">
                    {{ Number(peak.two_theta).toFixed(3) }}°
                  </td>
                  <td class="font-mono tabular-nums font-semibold text-[var(--accent-text)]">
                    {{ Number(peak.d_spacing).toFixed(4) }} Å
                  </td>
                  <td>
                    <div class="flex items-center gap-3">
                      <span class="font-mono tabular-nums text-[12px] w-12">
                        {{ ((Number(peak.intensity) / maxPeakIntensity) * 100).toFixed(1) }}%
                      </span>
                      <div class="flex-1 h-1.5 bg-[var(--bg-subtle)]">
                        <div
                          class="h-full bg-[var(--accent)]"
                          :style="{ width: `${Math.min(100, (Number(peak.intensity) / maxPeakIntensity) * 100)}%` }"
                        ></div>
                      </div>
                    </div>
                  </td>
                  <td class="font-mono tabular-nums text-right text-[var(--text-secondary)]">
                    {{ Number(peak.intensity).toFixed(1) }}
                  </td>
                </tr>
                <tr v-if="peaks.length === 0">
                  <td colspan="5" class="text-center py-6 text-[var(--text-muted)]">
                    No se detectaron picos significativos sobre el umbral de ruido SNIP.
                  </td>
                </tr>
              </tbody>
            </table>
          </div>
        </section>
      </div>
    </div>
  </div>
</template>
