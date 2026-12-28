<script setup lang="ts">
import { computed, onMounted } from 'vue';
import { useRoute } from 'vue-router';
import { useTheme } from './utils/theme';
import { formatBackendLabel } from './utils/formatters';
import { initWorkbenchTelemetry, workbenchState } from './utils/workbenchState';

const route = useRoute();
const { theme, toggleTheme } = useTheme();

onMounted(() => {
  void initWorkbenchTelemetry();
});

const activeStep = computed(() => {
  if (route.path === '/') return 1;
  if (route.path === '/analysis') return 2;
  if (route.path === '/candidates') return 3;
  return 0;
});

const computeSummary = computed(() => {
  if (!workbenchState.backendOnline) return 'Motor desconectado';
  const dev = workbenchState.backendDevice;
  if (!dev) return 'Motor activo';
  if (dev.gpu_available) {
    const tag = formatBackendLabel(dev.backend);
    return `${tag} · ${dev.device_name}`;
  }
  return dev.device_name || 'CPU';
});

const formattedPeaksCount = computed(() => {
  if (workbenchState.peaksIndexed == null) return '—';
  if (workbenchState.peaksIndexed >= 1_000_000) {
    return `${(workbenchState.peaksIndexed / 1_000_000).toFixed(2)}M picos`;
  }
  return workbenchState.peaksIndexed.toLocaleString('es-MX');
});
</script>

<template>
  <div class="flex flex-col h-screen w-screen overflow-hidden bg-[var(--bg-canvas)] text-[var(--text-primary)]">
    <header class="h-12 shrink-0 flex items-center justify-between px-4 bg-[var(--bg-shell)] text-[var(--text-on-shell)] border-b border-[var(--border-shell)] select-none">
      <div class="flex items-center gap-3 min-w-0">
        <router-link to="/" class="flex items-center gap-2.5 text-[var(--text-on-shell)] no-underline">
          <span class="w-6 h-6 flex items-center justify-center bg-[#0f62fe] text-white shrink-0">
            <svg class="w-4 h-4" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
              <polyline points="2 18 7 18 9 7 11 18 14 18 16 11 18 18 22 18" />
            </svg>
          </span>
          <span class="font-semibold text-[14px] tracking-tight">BraggSpect</span>
        </router-link>
        <span class="text-[var(--border-strong)] text-xs hidden sm:inline">/</span>
        <span class="text-xs text-[var(--text-on-shell-muted)] font-mono hidden md:inline truncate">
          Estación XRD &amp; Rietveld
        </span>
      </div>

      <nav class="hidden lg:flex items-center gap-1 text-xs font-mono">
        <router-link
          to="/"
          :class="[
            'px-3 h-12 flex items-center gap-2 border-b-2 transition-colors',
            activeStep === 1
              ? 'border-[#4589ff] text-white bg-[var(--bg-shell-hover)]'
              : 'border-transparent text-[var(--text-on-shell-muted)] hover:text-white hover:bg-[var(--bg-shell-hover)]'
          ]"
        >
          <span class="opacity-60">01</span>
          <span>Adquisición</span>
        </router-link>
        <span class="text-[#525252]">›</span>
        <router-link
          to="/analysis"
          :class="[
            'px-3 h-12 flex items-center gap-2 border-b-2 transition-colors',
            activeStep === 2
              ? 'border-[#4589ff] text-white bg-[var(--bg-shell-hover)]'
              : 'border-transparent text-[var(--text-on-shell-muted)] hover:text-white hover:bg-[var(--bg-shell-hover)]'
          ]"
        >
          <span class="opacity-60">02</span>
          <span>Difractograma</span>
        </router-link>
        <span class="text-[#525252]">›</span>
        <router-link
          to="/candidates"
          :class="[
            'px-3 h-12 flex items-center gap-2 border-b-2 transition-colors',
            activeStep === 3
              ? 'border-[#4589ff] text-white bg-[var(--bg-shell-hover)]'
              : 'border-transparent text-[var(--text-on-shell-muted)] hover:text-white hover:bg-[var(--bg-shell-hover)]'
          ]"
        >
          <span class="opacity-60">03</span>
          <span>Rietveld</span>
        </router-link>
      </nav>

      <div class="flex items-center gap-3 text-xs">
        <div
          v-if="workbenchState.sample"
          class="hidden xl:flex items-center gap-2 px-2.5 py-1 bg-[#262626] border border-[#393939] font-mono text-[11px] text-[#e0e0e0]"
        >
          <span class="max-w-[160px] truncate">{{ workbenchState.sample.sampleName }}</span>
          <span class="text-[#6f6f6f]">|</span>
          <span class="text-[#78a9ff]">{{ workbenchState.sample.anode }} Kα1</span>
        </div>

        <div class="hidden sm:flex items-center gap-2 px-2.5 py-1 bg-[#262626] border border-[#393939] font-mono text-[11px] text-[#d4d4d4]">
          <span
            :class="[
              'w-2 h-2 rounded-full shrink-0',
              !workbenchState.backendOnline
                ? 'bg-[#da1e28]'
                : workbenchState.backendDevice?.gpu_available
                  ? 'bg-[#42be65]'
                  : 'bg-[#f1c21b]'
            ]"
          ></span>
          <span class="max-w-[210px] truncate">{{ computeSummary }}</span>
        </div>

        <button
          @click="toggleTheme"
          class="h-8 px-2.5 flex items-center gap-1.5 bg-transparent hover:bg-[var(--bg-shell-hover)] border border-[#393939] text-[11px] font-mono text-[#e0e0e0] transition-colors cursor-pointer"
          :title="theme === 'light' ? 'Cambiar a laboratorio oscuro' : 'Cambiar a laboratorio claro'"
        >
          <svg v-if="theme === 'light'" class="w-3.5 h-3.5" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
            <path d="M21 12.79A9 9 0 1111.21 3 7 7 0 0021 12.79z" />
          </svg>
          <svg v-else class="w-3.5 h-3.5" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
            <circle cx="12" cy="12" r="5" />
            <line x1="12" y1="1" x2="12" y2="3" />
            <line x1="12" y1="21" x2="12" y2="23" />
            <line x1="4.22" y1="4.22" x2="5.64" y2="5.64" />
            <line x1="18.36" y1="18.36" x2="19.78" y2="19.78" />
            <line x1="1" y1="12" x2="3" y2="12" />
            <line x1="21" y1="12" x2="23" y2="12" />
            <line x1="4.22" y1="19.78" x2="5.64" y2="18.36" />
            <line x1="18.36" y1="5.64" x2="19.78" y2="4.22" />
          </svg>
          <span class="hidden sm:inline">{{ theme === 'light' ? 'Oscuro' : 'Claro' }}</span>
        </button>
      </div>
    </header>

    <div class="flex flex-1 min-h-0 overflow-hidden">
      <aside class="w-14 lg:w-56 shrink-0 bg-[var(--bg-rail)] border-r border-[var(--border-subtle)] flex flex-col justify-between select-none">
        <div class="py-3 flex flex-col gap-5">
          <div>
            <p class="hidden lg:block px-4 mb-1.5 text-[10px] font-semibold uppercase tracking-[0.08em] text-[var(--text-muted)]">
              Flujo Analítico
            </p>
            <nav class="flex flex-col">
              <router-link
                to="/"
                class="h-10 px-4 flex items-center gap-3 text-[13px] font-medium text-[var(--text-secondary)] hover:bg-[var(--bg-hover)] hover:text-[var(--text-primary)] border-l-[3px] border-transparent transition-colors"
                exact-active-class="!border-l-[var(--accent)] !bg-[var(--accent-tint)] !text-[var(--text-primary)] font-semibold"
              >
                <svg class="w-4 h-4 shrink-0" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8">
                  <path d="M21 15v4a2 2 0 01-2 2H5a2 2 0 01-2-2v-4" />
                  <polyline points="17 8 12 3 7 8" />
                  <line x1="12" y1="3" x2="12" y2="15" />
                </svg>
                <span class="hidden lg:inline truncate">Adquisición</span>
              </router-link>

              <router-link
                to="/analysis"
                class="h-10 px-4 flex items-center gap-3 text-[13px] font-medium text-[var(--text-secondary)] hover:bg-[var(--bg-hover)] hover:text-[var(--text-primary)] border-l-[3px] border-transparent transition-colors"
                active-class="!border-l-[var(--accent)] !bg-[var(--accent-tint)] !text-[var(--text-primary)] font-semibold"
              >
                <svg class="w-4 h-4 shrink-0" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8">
                  <polyline points="2 19 6 19 8 9 11 19 14 19 16 5 18 19 22 19" />
                </svg>
                <span class="hidden lg:inline truncate">Difractograma</span>
              </router-link>

              <router-link
                to="/candidates"
                class="h-10 px-4 flex items-center gap-3 text-[13px] font-medium text-[var(--text-secondary)] hover:bg-[var(--bg-hover)] hover:text-[var(--text-primary)] border-l-[3px] border-transparent transition-colors"
                active-class="!border-l-[var(--accent)] !bg-[var(--accent-tint)] !text-[var(--text-primary)] font-semibold"
              >
                <svg class="w-4 h-4 shrink-0" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8">
                  <rect x="3" y="3" width="7" height="7" />
                  <rect x="14" y="3" width="7" height="7" />
                  <rect x="14" y="14" width="7" height="7" />
                  <rect x="3" y="14" width="7" height="7" />
                </svg>
                <span class="hidden lg:inline truncate">Candidatos y Rietveld</span>
              </router-link>
            </nav>
          </div>

          <div>
            <p class="hidden lg:block px-4 mb-1.5 text-[10px] font-semibold uppercase tracking-[0.08em] text-[var(--text-muted)]">
              Base Cristalográfica
            </p>
            <nav class="flex flex-col">
              <router-link
                to="/search"
                class="h-10 px-4 flex items-center gap-3 text-[13px] font-medium text-[var(--text-secondary)] hover:bg-[var(--bg-hover)] hover:text-[var(--text-primary)] border-l-[3px] border-transparent transition-colors"
                active-class="!border-l-[var(--accent)] !bg-[var(--accent-tint)] !text-[var(--text-primary)] font-semibold"
              >
                <svg class="w-4 h-4 shrink-0" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8">
                  <circle cx="11" cy="11" r="7" />
                  <line x1="21" y1="21" x2="16.65" y2="16.65" />
                </svg>
                <span class="hidden lg:inline truncate">Catálogo COD</span>
              </router-link>
            </nav>
          </div>
        </div>

        <div class="hidden lg:block border-t border-[var(--border-subtle)] p-3.5 bg-[var(--bg-canvas)] text-[11px] font-mono space-y-1.5">
          <div class="flex items-center justify-between text-[var(--text-secondary)]">
            <span>Índice COD</span>
            <span class="text-[var(--text-primary)] tabular-nums">{{ formattedPeaksCount }}</span>
          </div>
          <div class="flex items-center justify-between text-[var(--text-secondary)]">
            <span>WebGPU</span>
            <span class="inline-flex items-center gap-1.5 text-[var(--text-primary)]">
              <span :class="['w-1.5 h-1.5 rounded-full', workbenchState.webgpu.available ? 'bg-[#198038]' : 'bg-[#8d8d8d]']"></span>
              {{ workbenchState.webgpu.available ? 'Activo' : 'CPU' }}
            </span>
          </div>
        </div>
      </aside>

      <main class="flex-1 min-w-0 overflow-hidden relative">
        <router-view></router-view>
      </main>
    </div>
  </div>
</template>
