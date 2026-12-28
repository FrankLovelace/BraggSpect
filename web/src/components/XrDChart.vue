<script setup lang="ts">
import { computed, onMounted, onUnmounted, ref, watch } from 'vue';
import * as echarts from 'echarts';
import { useTheme } from '../utils/theme';

export interface ChartPeakMarker {
  two_theta: number;
  d_spacing: number;
  intensity?: number;
}

const props = withDefaults(
  defineProps<{
    twoTheta: number[];
    intensity: number[];
    title?: string;
    theoreticalData?: { x: number[]; y: number[] } | null;
    peaks?: ChartPeakMarker[];
    height?: number;
    showResidual?: boolean;
  }>(),
  {
    height: 440,
    showResidual: true,
  },
);

const { theme } = useTheme();
const chartRef = ref<HTMLElement | null>(null);
const scaleMode = ref<'linear' | 'sqrt' | 'log'>('linear');
const residualVisible = ref(true);

let chart: echarts.ECharts | null = null;
let resizeObserver: ResizeObserver | null = null;

const canShowResidual = computed(() => {
  if (!props.showResidual || !props.theoreticalData) return false;
  const tx = props.theoreticalData.x;
  const ty = props.theoreticalData.y;
  return Array.isArray(tx) && Array.isArray(ty) && tx.length > 0 && tx.length === props.twoTheta.length;
});

const effectiveResidual = computed(() => canShowResidual.value && residualVisible.value);

const transformValue = (val: number): number => {
  const clamped = Math.max(0, Number.isFinite(val) ? val : 0);
  if (scaleMode.value === 'sqrt') return Math.sqrt(clamped);
  if (scaleMode.value === 'log') return Math.log10(clamped + 1);
  return clamped;
};

const yAxisLabel = computed(() => {
  if (scaleMode.value === 'sqrt') return '√Intensidad (u.a.^½)';
  if (scaleMode.value === 'log') return 'log₁₀(I + 1)';
  return 'Intensidad (cuentas)';
});

const readCssVar = (name: string, fallback: string): string => {
  if (typeof window === 'undefined') return fallback;
  const val = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  return val || fallback;
};

const buildOption = (): echarts.EChartsOption => {
  const traceExp = readCssVar('--trace-exp', '#0f62fe');
  const traceCalc = readCssVar('--trace-calc', '#da1e28');
  const traceDiff = readCssVar('--trace-diff', '#007d79');
  const tracePeak = readCssVar('--trace-peak', '#b28600');
  const gridColor = readCssVar('--chart-grid', '#e0e0e0');
  const axisColor = readCssVar('--chart-axis', '#525252');
  const tooltipBg = readCssVar('--chart-tooltip-bg', '#161616');
  const tooltipText = readCssVar('--chart-tooltip-text', '#f4f4f4');

  const expPoints = props.twoTheta.map((x, i) => [x, transformValue(props.intensity[i] ?? 0)]);
  const calcPoints = props.theoreticalData
    ? props.theoreticalData.x.map((x, i) => [x, transformValue(props.theoreticalData?.y[i] ?? 0)])
    : [];

  const diffPoints = effectiveResidual.value && props.theoreticalData
    ? props.twoTheta.map((x, i) => [
        x,
        transformValue(props.intensity[i] ?? 0) - transformValue(props.theoreticalData?.y[i] ?? 0),
      ])
    : [];

  const peakLines =
    props.peaks && props.peaks.length > 0
      ? props.peaks.map((pk) => ({
          xAxis: pk.two_theta,
          label: {
            show: true,
            formatter: `${pk.d_spacing.toFixed(2)} Å`,
            position: 'insideEndTop' as const,
            fontSize: 10,
            fontFamily: '"IBM Plex Mono", monospace',
            color: tracePeak,
          },
          lineStyle: {
            color: tracePeak,
            width: 1,
            type: 'dashed' as const,
            opacity: 0.75,
          },
        }))
      : [];

  const hasRes = effectiveResidual.value;

  const grids = hasRes
    ? [
        { top: 18, right: 20, left: 68, height: '56%' },
        { top: '71%', right: 20, left: 68, height: '16%' },
      ]
    : [{ top: 18, right: 20, left: 68, bottom: 56 }];

  const xAxes: echarts.XAXisComponentOption[] = hasRes
    ? [
        {
          type: 'value',
          gridIndex: 0,
          scale: true,
          axisLine: { lineStyle: { color: axisColor } },
          axisLabel: { show: false },
          axisTick: { lineStyle: { color: axisColor } },
          splitLine: { show: true, lineStyle: { color: gridColor, type: 'solid', width: 0.5 } },
        },
        {
          type: 'value',
          gridIndex: 1,
          scale: true,
          name: '2θ (°)',
          nameLocation: 'middle',
          nameGap: 22,
          nameTextStyle: { color: axisColor, fontSize: 11, fontFamily: '"IBM Plex Mono", monospace' },
          axisLine: { lineStyle: { color: axisColor } },
          axisLabel: { color: axisColor, fontSize: 11, fontFamily: '"IBM Plex Mono", monospace' },
          splitLine: { show: true, lineStyle: { color: gridColor, type: 'solid', width: 0.5 } },
        },
      ]
    : [
        {
          type: 'value',
          gridIndex: 0,
          scale: true,
          name: '2θ (°)',
          nameLocation: 'middle',
          nameGap: 24,
          nameTextStyle: { color: axisColor, fontSize: 11, fontFamily: '"IBM Plex Mono", monospace' },
          axisLine: { lineStyle: { color: axisColor } },
          axisLabel: { color: axisColor, fontSize: 11, fontFamily: '"IBM Plex Mono", monospace' },
          splitLine: { show: true, lineStyle: { color: gridColor, type: 'solid', width: 0.5 } },
        },
      ];

  const yAxes: echarts.YAXisComponentOption[] = hasRes
    ? [
        {
          type: 'value',
          gridIndex: 0,
          name: yAxisLabel.value,
          nameLocation: 'middle',
          nameGap: 50,
          nameTextStyle: { color: axisColor, fontSize: 11, fontFamily: '"IBM Plex Sans", sans-serif' },
          axisLine: { show: true, lineStyle: { color: axisColor } },
          axisLabel: { color: axisColor, fontSize: 10.5, fontFamily: '"IBM Plex Mono", monospace' },
          splitLine: { lineStyle: { color: gridColor, width: 0.5 } },
        },
        {
          type: 'value',
          gridIndex: 1,
          name: 'ΔI',
          nameLocation: 'middle',
          nameGap: 50,
          nameTextStyle: { color: traceDiff, fontSize: 11, fontFamily: '"IBM Plex Mono", monospace' },
          splitNumber: 2,
          axisLine: { show: true, lineStyle: { color: axisColor } },
          axisLabel: { color: axisColor, fontSize: 10, fontFamily: '"IBM Plex Mono", monospace' },
          splitLine: { lineStyle: { color: gridColor, width: 0.5 } },
        },
      ]
    : [
        {
          type: 'value',
          gridIndex: 0,
          name: yAxisLabel.value,
          nameLocation: 'middle',
          nameGap: 50,
          nameTextStyle: { color: axisColor, fontSize: 11, fontFamily: '"IBM Plex Sans", sans-serif' },
          axisLine: { show: true, lineStyle: { color: axisColor } },
          axisLabel: { color: axisColor, fontSize: 10.5, fontFamily: '"IBM Plex Mono", monospace' },
          splitLine: { lineStyle: { color: gridColor, width: 0.5 } },
        },
      ];

  const series: echarts.SeriesOption[] = [
    {
      name: 'Experimental (I_obs)',
      type: 'line',
      xAxisIndex: 0,
      yAxisIndex: 0,
      data: expPoints,
      showSymbol: false,
      sampling: 'lttb',
      lineStyle: { color: traceExp, width: 1.35 },
      itemStyle: { color: traceExp },
      markLine: peakLines.length > 0 ? { symbol: ['none', 'none'], silent: true, data: peakLines } : undefined,
    },
  ];

  if (calcPoints.length > 0) {
    series.push({
      name: 'Calculado (I_calc)',
      type: 'line',
      xAxisIndex: 0,
      yAxisIndex: 0,
      data: calcPoints,
      showSymbol: false,
      lineStyle: { color: traceCalc, width: 1.5 },
      itemStyle: { color: traceCalc },
    });
  }

  if (hasRes && diffPoints.length > 0) {
    series.push({
      name: 'Diferencia (I_obs − I_calc)',
      type: 'line',
      xAxisIndex: 1,
      yAxisIndex: 1,
      data: diffPoints,
      showSymbol: false,
      sampling: 'lttb',
      lineStyle: { color: traceDiff, width: 1.1 },
      itemStyle: { color: traceDiff },
      markLine: {
        symbol: ['none', 'none'],
        silent: true,
        lineStyle: { color: axisColor, width: 0.7, type: 'dashed' },
        label: { show: false },
        data: [{ yAxis: 0 }],
      },
    });
  }

  return {
    animation: false,
    backgroundColor: 'transparent',
    axisPointer: {
      link: [{ xAxisIndex: 'all' }],
      lineStyle: { color: axisColor, width: 1, type: 'dashed' },
    },
    tooltip: {
      trigger: 'axis',
      backgroundColor: tooltipBg,
      borderColor: gridColor,
      borderWidth: 1,
      padding: [6, 10],
      textStyle: {
        color: tooltipText,
        fontSize: 11.5,
        fontFamily: '"IBM Plex Mono", monospace',
      },
      axisPointer: { type: 'cross', label: { backgroundColor: '#393939' } },
    },
    grid: grids,
    xAxis: xAxes,
    yAxis: yAxes,
    dataZoom: [
      {
        type: 'inside',
        xAxisIndex: hasRes ? [0, 1] : [0],
        filterMode: 'none',
      },
      {
        type: 'slider',
        xAxisIndex: hasRes ? [0, 1] : [0],
        height: 16,
        bottom: 4,
        borderColor: gridColor,
        fillerColor: 'rgba(15, 98, 254, 0.14)',
        handleStyle: { color: traceExp, borderColor: traceExp },
        textStyle: { color: axisColor, fontSize: 10, fontFamily: '"IBM Plex Mono", monospace' },
      },
    ],
    series,
  };
};

const renderChart = () => {
  if (!chart) return;
  chart.setOption(buildOption(), true);
};

const resetZoom = () => {
  if (!chart) return;
  chart.dispatchAction({ type: 'dataZoom', start: 0, end: 100 });
};

const exportPng = () => {
  if (!chart) return;
  const bg = readCssVar('--bg-surface', '#ffffff');
  const url = chart.getDataURL({ type: 'png', pixelRatio: 2, backgroundColor: bg });
  const link = document.createElement('a');
  link.href = url;
  link.download = `${(props.title || 'difractograma').replace(/\s+/g, '_').toLowerCase()}.png`;
  link.click();
};

onMounted(() => {
  if (!chartRef.value) return;
  chart = echarts.init(chartRef.value);
  renderChart();
  resizeObserver = new ResizeObserver(() => {
    chart?.resize();
  });
  resizeObserver.observe(chartRef.value);
});

watch(
  [() => props.twoTheta, () => props.intensity, () => props.theoreticalData, () => props.peaks, scaleMode, residualVisible, theme],
  () => {
    renderChart();
  },
  { deep: false },
);

onUnmounted(() => {
  resizeObserver?.disconnect();
  resizeObserver = null;
  chart?.dispose();
  chart = null;
});
</script>

<template>
  <div class="w-full border border-[var(--border-subtle)] bg-[var(--bg-surface)]">
    <div class="flex flex-wrap items-center justify-between gap-2 px-3 py-2 border-b border-[var(--border-subtle)] bg-[var(--bg-canvas)]">
      <div class="flex flex-wrap items-center gap-3 text-[11px] font-mono">
        <span v-if="title" class="font-sans font-semibold text-[12px] text-[var(--text-primary)] mr-1">
          {{ title }}
        </span>
        <span class="inline-flex items-center gap-1.5 text-[var(--text-secondary)]">
          <span class="w-3 h-[2px] bg-[var(--trace-exp)] inline-block"></span>
          I<sub>obs</sub>
        </span>
        <span v-if="theoreticalData" class="inline-flex items-center gap-1.5 text-[var(--text-secondary)]">
          <span class="w-3 h-[2px] bg-[var(--trace-calc)] inline-block"></span>
          I<sub>calc</sub>
        </span>
        <span v-if="effectiveResidual" class="inline-flex items-center gap-1.5 text-[var(--text-secondary)]">
          <span class="w-3 h-[2px] bg-[var(--trace-diff)] inline-block"></span>
          I<sub>obs</sub> − I<sub>calc</sub>
        </span>
      </div>

      <div class="flex items-center gap-2">
        <div class="inline-flex border border-[var(--border-subtle)] bg-[var(--bg-surface)] text-[11px] font-mono">
          <button
            v-for="m in ([{ id: 'linear', lbl: 'Lineal' }, { id: 'sqrt', lbl: '√I' }, { id: 'log', lbl: 'Log₁₀' }] as const)"
            :key="m.id"
            @click="scaleMode = m.id"
            :class="[
              'px-2 py-0.5 cursor-pointer transition-colors',
              scaleMode === m.id
                ? 'bg-[var(--accent)] text-white font-medium'
                : 'text-[var(--text-secondary)] hover:bg-[var(--bg-hover)]'
            ]"
          >
            {{ m.lbl }}
          </button>
        </div>

        <button
          v-if="canShowResidual"
          @click="residualVisible = !residualVisible"
          :class="[
            'px-2 py-0.5 border text-[11px] font-mono cursor-pointer transition-colors',
            residualVisible
              ? 'border-[var(--trace-diff)] text-[var(--trace-diff)] bg-[var(--bg-surface)]'
              : 'border-[var(--border-subtle)] text-[var(--text-muted)] bg-[var(--bg-surface)]'
          ]"
        >
          ΔI
        </button>

        <button
          @click="resetZoom"
          class="px-2 py-0.5 border border-[var(--border-subtle)] bg-[var(--bg-surface)] hover:bg-[var(--bg-hover)] text-[11px] font-mono text-[var(--text-secondary)] cursor-pointer"
          title="Restablecer zoom"
        >
          1:1
        </button>

        <button
          @click="exportPng"
          class="px-2 py-0.5 border border-[var(--border-subtle)] bg-[var(--bg-surface)] hover:bg-[var(--bg-hover)] text-[11px] font-mono text-[var(--text-secondary)] cursor-pointer"
          title="Exportar imagen PNG (2x DPI)"
        >
          PNG
        </button>
      </div>
    </div>

    <div ref="chartRef" class="w-full" :style="{ height: `${height}px` }"></div>
  </div>
</template>
