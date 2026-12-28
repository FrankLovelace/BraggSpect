import { reactive } from 'vue';
import axios from 'axios';
import { PY_API_BASE } from './api';
import { detectWebGpu, type WebGpuStatus } from './webgpuRietveld';

export interface BackendDeviceInfo {
  backend: string;
  device_name: string;
  vram_gb: number | null;
  available_backends: string[];
  gpu_available: boolean;
  torch_version?: string | null;
  cuda_version?: string | null;
  hip_version?: string | null;
}

export interface ActiveSampleSummary {
  sampleName: string;
  anode: string;
  points: number;
  tthMin: number;
  tthMax: number;
  peakCount: number;
}

export const workbenchState = reactive<{
  backendOnline: boolean;
  peaksIndexed: number | null;
  backendDevice: BackendDeviceInfo | null;
  webgpu: WebGpuStatus;
  sample: ActiveSampleSummary | null;
  initialized: boolean;
}>({
  backendOnline: false,
  peaksIndexed: null,
  backendDevice: null,
  webgpu: {
    available: false,
    label: 'Detectando WebGPU...',
    vendor: '',
    architecture: '',
  },
  sample: null,
  initialized: false,
});

export function syncActiveSampleFromStorage(): void {
  if (typeof window === 'undefined') return;
  try {
    const raw = window.localStorage.getItem('current_drx_data');
    if (!raw) return;
    const data = JSON.parse(raw);
    const tth = Array.isArray(data?.twoTheta) ? data.twoTheta : [];
    if (tth.length === 0) return;
    workbenchState.sample = {
      sampleName: String(data.sampleName || 'Muestra activa'),
      anode: String(data.anode || 'Cu'),
      points: tth.length,
      tthMin: Number(tth[0] ?? 0),
      tthMax: Number(tth[tth.length - 1] ?? 0),
      peakCount: Array.isArray(data.topPeaks) ? data.topPeaks.length : 0,
    };
  } catch {
    workbenchState.sample = null;
  }
}

export function setActiveSample(data: {
  sampleName?: string;
  anode?: string;
  twoTheta?: number[];
  topPeaks?: unknown[];
}): void {
  const tth = Array.isArray(data.twoTheta) ? data.twoTheta : [];
  workbenchState.sample = {
    sampleName: String(data.sampleName || 'Difractograma'),
    anode: String(data.anode || 'Cu'),
    points: tth.length,
    tthMin: Number(tth[0] ?? 0),
    tthMax: Number(tth[tth.length - 1] ?? 0),
    peakCount: Array.isArray(data.topPeaks) ? data.topPeaks.length : 0,
  };
}

export async function initWorkbenchTelemetry(): Promise<void> {
  syncActiveSampleFromStorage();
  if (workbenchState.initialized) return;
  workbenchState.initialized = true;

  const [gpuInfo, devRes, healthRes] = await Promise.all([
    detectWebGpu(),
    axios.get(`${PY_API_BASE}/api/math/device`).catch(() => null),
    axios.get(`${PY_API_BASE}/health`).catch(() => null),
  ]);

  workbenchState.webgpu = gpuInfo;
  if (devRes?.data) {
    workbenchState.backendDevice = devRes.data as BackendDeviceInfo;
    workbenchState.backendOnline = true;
  }
  if (healthRes?.data) {
    workbenchState.backendOnline = true;
    if (typeof healthRes.data.peaks_indexed === 'number') {
      workbenchState.peaksIndexed = healthRes.data.peaks_indexed;
    }
  }
}
