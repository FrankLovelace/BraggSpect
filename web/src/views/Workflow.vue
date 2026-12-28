<script setup lang="ts">
import { computed, onMounted, ref } from 'vue';
import { useRouter } from 'vue-router';
import axios from 'axios';
import { CS_API_BASE } from '../utils/api';
import { ANODE_SPECS } from '../utils/formatters';
import { setActiveSample, workbenchState } from '../utils/workbenchState';

interface FilePreviewMeta {
  name: string;
  sizeKb: string;
  rows: number;
  tthMin: number | null;
  tthMax: number | null;
}

const router = useRouter();
const file = ref<File | null>(null);
const preview = ref<FilePreviewMeta | null>(null);
const isDragging = ref(false);
const kAlpha2Stripped = ref(false);
const selectedAnode = ref('Cu');
const isProcessing = ref(false);
const errorMessage = ref('');
const hasSavedSession = ref(false);

const selectedAnodeSpec = computed(
  () => ANODE_SPECS.find((a) => a.symbol === selectedAnode.value) ?? ANODE_SPECS[0]!,
);

onMounted(() => {
  hasSavedSession.value = Boolean(localStorage.getItem('current_drx_data'));
});

const inspectFile = async (selected: File) => {
  file.value = selected;
  errorMessage.value = '';
  try {
    const text = await selected.text();
    const lines = text.split(/\r?\n/);
    let rows = 0;
    let minX = Number.POSITIVE_INFINITY;
    let maxX = Number.NEGATIVE_INFINITY;
    for (const raw of lines) {
      const trimmed = raw.trim();
      if (!trimmed) continue;
      const parts = trimmed.replace(/;/g, ',').split(/[,\s\t]+/);
      if (parts.length < 2) continue;
      const xVal = Number(parts[0]);
      const yVal = Number(parts[1]);
      if (Number.isFinite(xVal) && Number.isFinite(yVal)) {
        rows += 1;
        if (xVal < minX) minX = xVal;
        if (xVal > maxX) maxX = xVal;
      }
    }
    preview.value = {
      name: selected.name,
      sizeKb: `${(selected.size / 1024).toFixed(1)} KB`,
      rows,
      tthMin: Number.isFinite(minX) ? minX : null,
      tthMax: Number.isFinite(maxX) ? maxX : null,
    };
  } catch {
    preview.value = {
      name: selected.name,
      sizeKb: `${(selected.size / 1024).toFixed(1)} KB`,
      rows: 0,
      tthMin: null,
      tthMax: null,
    };
  }
};

const handleFileUpload = (event: Event) => {
  const target = event.target as HTMLInputElement;
  const chosen = target.files?.[0];
  if (chosen) void inspectFile(chosen);
};

const handleDrop = (event: DragEvent) => {
  isDragging.value = false;
  const chosen = event.dataTransfer?.files?.[0];
  if (chosen) void inspectFile(chosen);
};

const startAnalysis = async () => {
  if (!file.value) return;
  isProcessing.value = true;
  errorMessage.value = '';

  const formData = new FormData();
  formData.append('file', file.value);
  formData.append('anode', selectedAnode.value);
  formData.append('isStripped', kAlpha2Stripped.value.toString());

  try {
    const response = await axios.post(`${CS_API_BASE}/api/upload`, formData, {
      headers: { 'Content-Type': 'multipart/form-data' },
    });

    const drxData = {
      ...response.data,
      sampleName: response.data?.sampleName || file.value.name,
      anode: response.data?.anode || selectedAnode.value,
    };

    localStorage.setItem('current_drx_data', JSON.stringify(drxData));
    setActiveSample(drxData);

    await router.push({
      path: '/analysis',
      state: { drxData: JSON.stringify(drxData) },
    });
  } catch (err: unknown) {
    const msg = axios.isAxiosError(err)
      ? String(err.response?.data?.error || err.response?.data || err.message)
      : 'No se pudo conectar con los servicios de procesamiento (C# :7071 / Python :8000).';
    errorMessage.value = `Error al procesar el difractograma: ${msg}`;
  } finally {
    isProcessing.value = false;
  }
};
</script>

<template>
  <div class="h-full flex flex-col overflow-hidden">
    <div class="shrink-0 bg-[var(--bg-surface)] border-b border-[var(--border-subtle)] px-6 py-4 flex flex-wrap items-center justify-between gap-4">
      <div>
        <p class="sci-label">Paso 01 · Adquisición</p>
        <h1 class="text-[20px] font-semibold tracking-tight text-[var(--text-primary)] mt-0.5">
          Importar Difractograma Experimental
        </h1>
      </div>

      <div v-if="hasSavedSession" class="flex items-center gap-2">
        <router-link to="/analysis" class="sci-btn sci-btn-secondary no-underline">
          Reanudar sesión activa
        </router-link>
      </div>
    </div>

    <div class="flex-1 overflow-y-auto p-6">
      <div class="max-w-[1320px] space-y-5">
        <div v-if="errorMessage" class="sci-banner sci-banner-error">
          <div class="text-[13px] text-[var(--text-primary)]">
            <span class="font-semibold text-[var(--support-error)] mr-2">Fallo de adquisición</span>
            <span>{{ errorMessage }}</span>
          </div>
          <button @click="errorMessage = ''" class="sci-btn sci-btn-ghost h-6 px-2 text-xs">Cerrar</button>
        </div>

        <div class="grid grid-cols-1 xl:grid-cols-12 gap-5 items-start">
          <section class="xl:col-span-7 sci-panel">
            <div class="sci-panel-header">
              <span class="sci-label">Archivo de Escaneo 2θ–Intensidad</span>
              <span class="font-mono text-[11px] text-[var(--text-muted)]">CSV · TXT · XY</span>
            </div>

            <div class="p-5 space-y-4">
              <div
                @dragover.prevent="isDragging = true"
                @dragleave.prevent="isDragging = false"
                @drop.prevent="handleDrop"
                :class="[
                  'border border-dashed p-8 transition-colors text-center',
                  isDragging
                    ? 'border-[var(--accent)] bg-[var(--accent-tint)]'
                    : 'border-[var(--border-strong)] bg-[var(--bg-canvas)] hover:border-[var(--accent)]'
                ]"
              >
                <input
                  id="file-upload"
                  type="file"
                  accept=".csv,.txt,.xy"
                  class="hidden"
                  @change="handleFileUpload"
                />
                <label for="file-upload" class="cursor-pointer flex flex-col items-center gap-2.5">
                  <svg class="w-8 h-8 text-[var(--text-secondary)]" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5">
                    <path d="M14 2H6a2 2 0 00-2 2v16a2 2 0 002 2h12a2 2 0 002-2V8z" />
                    <polyline points="14 2 14 8 20 8" />
                    <line x1="12" y1="18" x2="12" y2="12" />
                    <polyline points="9 15 12 12 15 15" />
                  </svg>
                  <div class="text-[13px] font-medium text-[var(--text-primary)]">
                    {{ file ? file.name : 'Arrastra un archivo de difracción o haz clic para seleccionar' }}
                  </div>
                  <p class="text-[12px] text-[var(--text-muted)]">
                    Columnas esperadas: ángulo 2θ (°) e intensidad (cuentas o u.a.), separados por coma, punto y coma o tabulador.
                  </p>
                </label>
              </div>

              <div v-if="preview" class="border border-[var(--border-subtle)] bg-[var(--bg-surface)]">
                <div class="px-3 py-2 border-b border-[var(--border-subtle)] bg-[var(--bg-subtle)] flex items-center justify-between">
                  <span class="sci-label">Verificación de Archivo</span>
                  <span class="sci-tag sci-tag-success">Lectura local válida</span>
                </div>
                <div class="grid grid-cols-2 sm:grid-cols-4 divide-y sm:divide-y-0 sm:divide-x divide-[var(--border-subtle)]">
                  <div class="p-3">
                    <p class="text-[10px] uppercase tracking-wider text-[var(--text-muted)]">Archivo</p>
                    <p class="font-mono text-[12px] text-[var(--text-primary)] truncate mt-0.5" :title="preview.name">{{ preview.name }}</p>
                  </div>
                  <div class="p-3">
                    <p class="text-[10px] uppercase tracking-wider text-[var(--text-muted)]">Tamaño</p>
                    <p class="font-mono text-[12px] text-[var(--text-primary)] tabular-nums mt-0.5">{{ preview.sizeKb }}</p>
                  </div>
                  <div class="p-3">
                    <p class="text-[10px] uppercase tracking-wider text-[var(--text-muted)]">Puntos 2θ</p>
                    <p class="font-mono text-[12px] text-[var(--text-primary)] tabular-nums mt-0.5">{{ preview.rows.toLocaleString('es-MX') }}</p>
                  </div>
                  <div class="p-3">
                    <p class="text-[10px] uppercase tracking-wider text-[var(--text-muted)]">Rango 2θ</p>
                    <p class="font-mono text-[12px] text-[var(--text-primary)] tabular-nums mt-0.5">
                      {{ preview.tthMin !== null && preview.tthMax !== null ? `${preview.tthMin.toFixed(2)}° – ${preview.tthMax.toFixed(2)}°` : '—' }}
                    </p>
                  </div>
                </div>
              </div>
            </div>
          </section>

          <section class="xl:col-span-5 sci-panel">
            <div class="sci-panel-header">
              <span class="sci-label">Parámetros Instrumentales</span>
              <span class="font-mono text-[11px] text-[var(--accent-text)] tabular-nums">
                λ = {{ selectedAnodeSpec.ka1.toFixed(5) }} Å
              </span>
            </div>

            <div class="p-5 space-y-5">
              <div>
                <p class="sci-label mb-2.5">Fuente de Radiación (Ánodo Kα1 / Kα2)</p>
                <div class="grid grid-cols-3 gap-2">
                  <button
                    v-for="anode in ANODE_SPECS"
                    :key="anode.symbol"
                    @click="selectedAnode = anode.symbol"
                    :class="[
                      'p-2.5 text-left border transition-colors cursor-pointer',
                      selectedAnode === anode.symbol
                        ? 'border-[var(--accent)] bg-[var(--accent-tint)]'
                        : 'border-[var(--border-subtle)] bg-[var(--bg-canvas)] hover:bg-[var(--bg-hover)]'
                    ]"
                  >
                    <div class="flex items-baseline justify-between">
                      <span class="font-mono font-semibold text-[14px] text-[var(--text-primary)]">{{ anode.symbol }}</span>
                      <span class="text-[10px] text-[var(--text-muted)]">{{ anode.name }}</span>
                    </div>
                    <p class="font-mono text-[11px] text-[var(--text-secondary)] tabular-nums mt-1">
                      {{ anode.ka1.toFixed(4) }} Å
                    </p>
                  </button>
                </div>
              </div>

              <div class="border-t border-[var(--border-subtle)] pt-4">
                <p class="sci-label mb-2.5">Corrección de Doblete Kα2</p>
                <div class="space-y-2">
                  <label
                    :class="[
                      'flex items-start gap-3 p-3 border cursor-pointer transition-colors',
                      !kAlpha2Stripped
                        ? 'border-[var(--accent)] bg-[var(--accent-tint)]'
                        : 'border-[var(--border-subtle)] bg-[var(--bg-canvas)]'
                    ]"
                  >
                    <input type="radio" :value="false" v-model="kAlpha2Stripped" class="mt-0.5 accent-[var(--accent)]" />
                    <div>
                      <p class="text-[13px] font-medium text-[var(--text-primary)]">Aplicar sustracción Rachinger Kα2</p>
                      <p class="text-[11.5px] text-[var(--text-secondary)] mt-0.5">
                        Recomendado para tubos estándar sin monocromador primario (relación Kα2/Kα1 = 0.50).
                      </p>
                    </div>
                  </label>

                  <label
                    :class="[
                      'flex items-start gap-3 p-3 border cursor-pointer transition-colors',
                      kAlpha2Stripped
                        ? 'border-[var(--accent)] bg-[var(--accent-tint)]'
                        : 'border-[var(--border-subtle)] bg-[var(--bg-canvas)]'
                    ]"
                  >
                    <input type="radio" :value="true" v-model="kAlpha2Stripped" class="mt-0.5 accent-[var(--accent)]" />
                    <div>
                      <p class="text-[13px] font-medium text-[var(--text-primary)]">Espectro ya monocromado / Kα1 puro</p>
                      <p class="text-[11.5px] text-[var(--text-secondary)] mt-0.5">
                        Omite el stripping de Rachinger y pasa directo a fondo SNIP y extracción sub-píxel de picos.
                      </p>
                    </div>
                  </label>
                </div>
              </div>

              <div class="border-t border-[var(--border-subtle)] pt-4 flex flex-col gap-2.5">
                <button
                  @click="startAnalysis"
                  :disabled="!file || isProcessing"
                  class="sci-btn sci-btn-primary sci-btn-lg w-full justify-between"
                >
                  <span>{{ isProcessing ? 'Procesando espectro (SNIP + Rachinger + Picos)...' : 'Procesar Difractograma' }}</span>
                  <span class="font-mono text-xs">→</span>
                </button>
                <p class="text-[11px] font-mono text-[var(--text-muted)] flex justify-between">
                  <span>Pipeline: C# :7071 → Python :8000</span>
                  <span>{{ workbenchState.backendOnline ? 'Backend listo' : 'Verificar servicio' }}</span>
                </p>
              </div>
            </div>
          </section>
        </div>
      </div>
    </div>
  </div>
</template>
