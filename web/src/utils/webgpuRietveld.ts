export interface WebGpuStatus {
  available: boolean;
  label: string;
  vendor: string;
  architecture: string;
}

export interface ExpPeakInput {
  two_theta: number;
  d_spacing?: number;
  rel_intensity: number;
  net_intensity?: number;
}

export interface ReflectionCandidateInput {
  id: number;
  name?: string;
  formula?: string;
  space_group?: string;
  spaceGroup?: string;
  crystal_system?: string;
  has_structure_factors?: boolean;
  n_cell_params?: number;
  n_sig_theor?: number;
  cluster_size?: number;
  clusterSize?: number;
  variant_ids?: number[];
  a?: number;
  b?: number;
  c?: number;
  alpha?: number;
  beta?: number;
  gamma?: number;
  cell?: {
    a: number;
    b: number;
    c: number;
    alpha: number;
    beta: number;
    gamma: number;
  };
  tth: number[];
  weights: number[];
  [key: string]: unknown;
}

export interface WebGpuRietveldInput {
  x: number[];
  y: number[];
  bgSnip: number[];
  noiseFloor: number;
  expPeaks: ExpPeakInput[];
  anodeWl: number;
  candidates: ReflectionCandidateInput[];
  onProgress?: (done: number, total: number, currentName: string) => void;
}

export interface WebGpuRietveldOutput {
  decision: Record<string, unknown>;
  candidates: Record<string, unknown>[];
  compute_backend: 'webgpu' | 'web-cpu';
  compute_device: string;
  elapsed_ms: number;
}

interface WebGpuAdapterInfo {
  vendor?: string;
  architecture?: string;
  device?: string;
  description?: string;
}

interface WebGpuBuffer {
  mapAsync: (mode: number) => Promise<void>;
  getMappedRange: () => ArrayBuffer;
  unmap: () => void;
  destroy: () => void;
}

interface WebGpuCommandEncoder {
  beginComputePass: () => {
    setPipeline: (pipeline: unknown) => void;
    setBindGroup: (index: number, bindGroup: unknown) => void;
    dispatchWorkgroups: (x: number) => void;
    end: () => void;
  };
  copyBufferToBuffer: (
    src: WebGpuBuffer,
    srcOffset: number,
    dst: WebGpuBuffer,
    dstOffset: number,
    size: number,
  ) => void;
  finish: () => unknown;
}

interface WebGpuDevice {
  createShaderModule: (desc: { code: string }) => unknown;
  createComputePipeline: (desc: {
    layout: string;
    compute: { module: unknown; entryPoint: string };
  }) => { getBindGroupLayout: (index: number) => unknown };
  createBuffer: (desc: { size: number; usage: number }) => WebGpuBuffer;
  createBindGroup: (desc: {
    layout: unknown;
    entries: Array<{ binding: number; resource: { buffer: WebGpuBuffer } }>;
  }) => unknown;
  createCommandEncoder: () => WebGpuCommandEncoder;
  queue: {
    writeBuffer: (buffer: WebGpuBuffer, offset: number, data: ArrayBufferView) => void;
    submit: (commands: unknown[]) => void;
  };
  destroy?: () => void;
}

interface WebGpuAdapter {
  info?: WebGpuAdapterInfo;
  requestAdapterInfo?: () => Promise<WebGpuAdapterInfo>;
  requestDevice: () => Promise<WebGpuDevice>;
}

interface WebGpuApi {
  requestAdapter: (options?: { powerPreference?: string }) => Promise<WebGpuAdapter | null>;
}

const USAGE_MAP_READ = 0x0001;
const USAGE_COPY_SRC = 0x0004;
const USAGE_COPY_DST = 0x0008;
const USAGE_UNIFORM = 0x0040;
const USAGE_STORAGE = 0x0080;
const MAP_MODE_READ = 0x0001;

const WGSL_RIETVELD_SHADER = `
struct Uniforms {
  n_pts: u32,
  n_refl: u32,
  n_trials: u32,
  pad: u32,
};

@group(0) @binding(0) var<uniform> uni: Uniforms;
@group(0) @binding(1) var<storage, read> x_arr: array<f32>;
@group(0) @binding(2) var<storage, read> y_net: array<f32>;
@group(0) @binding(3) var<storage, read> wt_arr: array<f32>;
@group(0) @binding(4) var<storage, read> refl_sin: array<f32>;
@group(0) @binding(5) var<storage, read> refl_w: array<f32>;
@group(0) @binding(6) var<storage, read> trials: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> out_metrics: array<vec4<f32>>;

var<workgroup> sh_sy: array<f32, 64>;
var<workgroup> sh_ss: array<f32, 64>;
var<workgroup> sh_yy: array<f32, 64>;
var<workgroup> sh_pk: array<f32, 64>;

@compute @workgroup_size(64)
fn main(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) local_id: vec3<u32>,
) {
  let t_idx = wg_id.x;
  let lid = local_id.x;
  if (t_idx >= uni.n_trials) {
    return;
  }

  let param = trials[t_idx];
  let zero = param.x;
  let cell_scale = param.y;
  let w_cag = param.z;
  let eta = param.w;
  let inv_scale = 1.0 / max(cell_scale, 0.5);

  var acc_sy: f32 = 0.0;
  var acc_ss: f32 = 0.0;
  var acc_yy: f32 = 0.0;
  var acc_pk: f32 = 0.0;

  var i: u32 = lid;
  loop {
    if (i >= uni.n_pts) {
      break;
    }
    let xv = x_arr[i];
    let yv = y_net[i];
    let wv = wt_arr[i];
    var sim: f32 = 0.0;

    var j: u32 = 0u;
    loop {
      if (j >= uni.n_refl) {
        break;
      }
      let s_th = refl_sin[j] * inv_scale;
      if (s_th > 0.0001 && s_th < 0.99999) {
        let th = asin(s_th);
        let center = th * 114.591559 + zero;
        let dx = xv - center;
        if (abs(dx) < 2.2) {
          let tan_th = tan(th);
          let fwhm = sqrt(max(0.01 * tan_th * tan_th - 0.01 * tan_th + w_cag, 0.00005));
          let hf = 0.5 * fwhm;
          let sig = fwhm * 0.4246609;
          let dx2 = dx * dx;
          let g = exp(-dx2 / (2.0 * sig * sig));
          let l = 1.0 / (1.0 + dx2 / (hf * hf));
          sim = sim + refl_w[j] * (eta * l + (1.0 - eta) * g);
        }
      }
      j = j + 1u;
    }

    acc_sy = acc_sy + wv * sim * yv;
    acc_ss = acc_ss + wv * sim * sim;
    acc_yy = acc_yy + wv * yv * yv;
    acc_pk = max(acc_pk, sim);
    i = i + 64u;
  }

  sh_sy[lid] = acc_sy;
  sh_ss[lid] = acc_ss;
  sh_yy[lid] = acc_yy;
  sh_pk[lid] = acc_pk;
  workgroupBarrier();

  var stride: u32 = 32u;
  loop {
    if (stride == 0u) {
      break;
    }
    if (lid < stride) {
      sh_sy[lid] = sh_sy[lid] + sh_sy[lid + stride];
      sh_ss[lid] = sh_ss[lid] + sh_ss[lid + stride];
      sh_yy[lid] = sh_yy[lid] + sh_yy[lid + stride];
      sh_pk[lid] = max(sh_pk[lid], sh_pk[lid + stride]);
    }
    workgroupBarrier();
    stride = stride >> 1u;
  }

  if (lid == 0u) {
    let sy = sh_sy[0];
    let ss = sh_ss[0];
    let yy = sh_yy[0];
    let pk = sh_pk[0];
    var rss: f32 = yy;
    if (ss > 1e-12 && sy > 0.0) {
      rss = max(0.0, yy - (sy * sy) / ss);
    }
    out_metrics[t_idx] = vec4<f32>(sy, ss, pk, rss);
  }
}
`;

const ENANTIOMORPH_MAP: Record<string, string> = {
  p41: 'p41/43',
  p43: 'p41/43',
  p4122: 'p4122/4322',
  p4322: 'p4122/4322',
  p41212: 'p41212/43212',
  p43212: 'p41212/43212',
  p31: 'p31/32',
  p32: 'p31/32',
  p3112: 'p3112/3212',
  p3212: 'p3112/3212',
  p3121: 'p3121/3221',
  p3221: 'p3121/3221',
  p61: 'p61/65',
  p65: 'p61/65',
  p62: 'p62/64',
  p64: 'p62/64',
  p6122: 'p6122/6522',
  p6522: 'p6122/6522',
  p6222: 'p6222/6422',
  p6422: 'p6222/6422',
  p4132: 'p4132/4332',
  p4332: 'p4132/4332',
};

function getNavigatorGpu(): WebGpuApi | null {
  if (typeof navigator === 'undefined') return null;
  const nav = navigator as unknown as { gpu?: WebGpuApi };
  return nav.gpu ?? null;
}

export async function detectWebGpu(): Promise<WebGpuStatus> {
  const gpu = getNavigatorGpu();
  if (!gpu) {
    return {
      available: false,
      label: 'WebGPU no soportado en este navegador',
      vendor: '',
      architecture: '',
    };
  }
  try {
    const adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) {
      return {
        available: false,
        label: 'Sin adaptador WebGPU activo',
        vendor: '',
        architecture: '',
      };
    }
    const info =
      adapter.info ??
      (adapter.requestAdapterInfo ? await adapter.requestAdapterInfo().catch(() => ({} as WebGpuAdapterInfo)) : {});
    const vendor = (info.vendor || '').trim();
    const arch = (info.architecture || '').trim();
    const desc = (info.description || info.device || '').trim();
    const parts = [desc || vendor.toUpperCase(), arch].filter((s) => s.length > 0);
    const label = parts.length > 0 ? `WebGPU (${parts.join(' · ')})` : 'WebGPU GPU Activa';
    return {
      available: true,
      label,
      vendor,
      architecture: arch,
    };
  } catch {
    return {
      available: false,
      label: 'WebGPU no disponible',
      vendor: '',
      architecture: '',
    };
  }
}

function alignBufferSize(bytes: number): number {
  return Math.max(16, Math.ceil(bytes / 4) * 4);
}

function normalizeSg(sg: string | undefined): string {
  if (!sg) return '';
  const noParen = sg.replace(/\([^)]*\)/g, '');
  const noColon = noParen.split(':')[0] ?? '';
  const noSuffix = noColon.trim().replace(/\s+[sz]\s*$/i, '');
  const compact = noSuffix.replace(/[\s_]+/g, '').toLowerCase();
  return ENANTIOMORPH_MAP[compact] ?? compact;
}

function sgCompatible(a: string, b: string): boolean {
  if (!a || !b) return true;
  if (a === b) return true;
  return a === 'p1' || b === 'p1';
}

function extractElements(formula: string | undefined): Set<string> {
  if (!formula || formula.trim().toUpperCase() === 'N/A') return new Set();
  const matches = formula.match(/[A-Z][a-z]?/g) ?? [];
  return new Set(matches);
}

function isStoichiometricSimple(formula: string | undefined): boolean {
  if (!formula) return false;
  return !/\d+\.\d+/.test(formula);
}

function cellsClose(
  a: { a: number; b: number; c: number } | undefined,
  b: { a: number; b: number; c: number } | undefined,
  relTol = 0.015,
): boolean {
  if (!a || !b) return false;
  const la = [a.a, a.b, a.c].sort((u, v) => u - v);
  const lb = [b.a, b.b, b.c].sort((u, v) => u - v);
  for (let i = 0; i < 3; i++) {
    const x = la[i] ?? 0;
    const y = lb[i] ?? 0;
    if (Math.abs(x - y) / Math.max(x, y, 1e-6) > relTol) return false;
  }
  return true;
}

function buildStage1Trials(): Float32Array {
  const zeros: number[] = [];
  for (let z = -0.5; z <= 0.501; z += 0.05) zeros.push(Number(z.toFixed(4)));
  const scales = [0.985, 0.9925, 1.0, 1.0075, 1.015];
  const ws = [0.008, 0.02, 0.045, 0.09, 0.16];
  const out = new Float32Array(zeros.length * scales.length * ws.length * 4);
  let idx = 0;
  for (const z of zeros) {
    for (const s of scales) {
      for (const w of ws) {
        out[idx++] = z;
        out[idx++] = s;
        out[idx++] = w;
        out[idx++] = 0.35;
      }
    }
  }
  return out;
}

function buildStage2Trials(zBest: number, sBest: number, wBest: number): Float32Array {
  const basins: Array<[number, number]> = [[zBest, sBest]];
  if (Math.abs(zBest) > 0.08) {
    basins.push([0.0, 1.0]);
  }
  const tuples: number[] = [];
  const dzOffsets = [-0.06, -0.045, -0.03, -0.015, 0.0, 0.015, 0.03, 0.045, 0.06];
  const dsOffsets = [-0.008, -0.006, -0.004, -0.002, 0.0, 0.002, 0.004, 0.006, 0.008];
  const wMults = [0.6, 1.0, 1.5];
  const etas = [0.2, 0.65];

  for (const [zb, sb] of basins) {
    for (const dz of dzOffsets) {
      const z = Math.max(-0.5, Math.min(0.5, zb + dz));
      for (const ds of dsOffsets) {
        const s = Math.max(0.975, Math.min(1.025, sb + ds));
        for (const wm of wMults) {
          const w = Math.max(0.001, Math.min(0.25, wBest * wm));
          for (const eta of etas) {
            tuples.push(z, s, w, eta);
          }
        }
      }
    }
  }
  return new Float32Array(tuples);
}

function buildStage3Trials(zBest: number, sBest: number, wBest: number, etaBest: number): Float32Array {
  const dzOffsets = [-0.016, -0.008, 0.0, 0.008, 0.016];
  const dsOffsets = [-0.0024, -0.0012, 0.0, 0.0012, 0.0024];
  const wMults = [0.72, 0.86, 1.0, 1.16, 1.35];
  const etas = [
    Math.max(0.0, etaBest - 0.25),
    etaBest,
    Math.min(1.0, etaBest + 0.25),
  ];
  const out = new Float32Array(dzOffsets.length * dsOffsets.length * wMults.length * etas.length * 4);
  let idx = 0;
  for (const dz of dzOffsets) {
    const z = Math.max(-0.5, Math.min(0.5, zBest + dz));
    for (const ds of dsOffsets) {
      const s = Math.max(0.975, Math.min(1.025, sBest + ds));
      for (const wm of wMults) {
        const w = Math.max(0.0006, Math.min(0.25, wBest * wm));
        for (const eta of etas) {
          out[idx++] = z;
          out[idx++] = s;
          out[idx++] = w;
          out[idx++] = eta;
        }
      }
    }
  }
  return out;
}

function evalTrialsCpu(
  xOpt: Float32Array,
  yNetOpt: Float32Array,
  wtOpt: Float32Array,
  reflSin: Float32Array,
  reflW: Float32Array,
  trials: Float32Array,
): Float32Array {
  const nPts = xOpt.length;
  const nRefl = reflSin.length;
  const nTrials = trials.length / 4;
  const out = new Float32Array(nTrials * 4);
  const radTo2Deg = 114.59155902616465;

  for (let t = 0; t < nTrials; t++) {
    const zero = trials[t * 4] ?? 0;
    const cellScale = trials[t * 4 + 1] ?? 1;
    const wCag = trials[t * 4 + 2] ?? 0.04;
    const eta = trials[t * 4 + 3] ?? 0.35;
    const invScale = 1.0 / Math.max(cellScale, 0.5);

    const centers = new Float32Array(nRefl);
    const inv2Sig2 = new Float32Array(nRefl);
    const invHf2 = new Float32Array(nRefl);
    const active = new Uint8Array(nRefl);

    for (let j = 0; j < nRefl; j++) {
      const sTh = (reflSin[j] ?? 0) * invScale;
      if (sTh > 0.0001 && sTh < 0.99999) {
        const th = Math.asin(sTh);
        const tanTh = Math.tan(th);
        const fwhm = Math.sqrt(Math.max(0.01 * tanTh * tanTh - 0.01 * tanTh + wCag, 5e-5));
        const hf = 0.5 * fwhm;
        const sig = fwhm * 0.4246609;
        centers[j] = th * radTo2Deg + zero;
        inv2Sig2[j] = 1.0 / (2.0 * sig * sig);
        invHf2[j] = 1.0 / (hf * hf);
        active[j] = 1;
      }
    }

    let sy = 0;
    let ss = 0;
    let yy = 0;
    let pk = 0;

    for (let i = 0; i < nPts; i++) {
      const xv = xOpt[i] ?? 0;
      const yv = yNetOpt[i] ?? 0;
      const wv = wtOpt[i] ?? 1;
      let sim = 0;
      for (let j = 0; j < nRefl; j++) {
        if (active[j] === 0) continue;
        const dx = xv - (centers[j] ?? 0);
        if (Math.abs(dx) < 2.2) {
          const dx2 = dx * dx;
          const g = Math.exp(-dx2 * (inv2Sig2[j] ?? 1));
          const l = 1.0 / (1.0 + dx2 * (invHf2[j] ?? 1));
          sim += (reflW[j] ?? 0) * (eta * l + (1.0 - eta) * g);
        }
      }
      sy += wv * sim * yv;
      ss += wv * sim * sim;
      yy += wv * yv * yv;
      if (sim > pk) pk = sim;
    }

    const rss = ss > 1e-12 && sy > 0 ? Math.max(0, yy - (sy * sy) / ss) : yy;
    out[t * 4] = sy;
    out[t * 4 + 1] = ss;
    out[t * 4 + 2] = pk;
    out[t * 4 + 3] = rss;
  }
  return out;
}

async function runGpuBatch(
  device: WebGpuDevice,
  pipeline: { getBindGroupLayout: (index: number) => unknown },
  xBuf: WebGpuBuffer,
  yNetBuf: WebGpuBuffer,
  wtBuf: WebGpuBuffer,
  reflSinBuf: WebGpuBuffer,
  reflWBuf: WebGpuBuffer,
  nPts: number,
  nRefl: number,
  trials: Float32Array,
): Promise<Float32Array> {
  const nTrials = trials.length / 4;
  const uniData = new Uint32Array([nPts, nRefl, nTrials, 0]);
  const outBytes = alignBufferSize(nTrials * 4 * 4);

  const uniBuf = device.createBuffer({ size: 16, usage: USAGE_UNIFORM | USAGE_COPY_DST });
  const trialsBuf = device.createBuffer({
    size: alignBufferSize(trials.byteLength),
    usage: USAGE_STORAGE | USAGE_COPY_DST,
  });
  const outBuf = device.createBuffer({
    size: outBytes,
    usage: USAGE_STORAGE | USAGE_COPY_SRC,
  });
  const readBuf = device.createBuffer({
    size: outBytes,
    usage: USAGE_MAP_READ | USAGE_COPY_DST,
  });

  try {
    device.queue.writeBuffer(uniBuf, 0, uniData);
    device.queue.writeBuffer(trialsBuf, 0, trials);

    const bindGroup = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: uniBuf } },
        { binding: 1, resource: { buffer: xBuf } },
        { binding: 2, resource: { buffer: yNetBuf } },
        { binding: 3, resource: { buffer: wtBuf } },
        { binding: 4, resource: { buffer: reflSinBuf } },
        { binding: 5, resource: { buffer: reflWBuf } },
        { binding: 6, resource: { buffer: trialsBuf } },
        { binding: 7, resource: { buffer: outBuf } },
      ],
    });

    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(nTrials);
    pass.end();
    encoder.copyBufferToBuffer(outBuf, 0, readBuf, 0, outBytes);
    device.queue.submit([encoder.finish()]);

    await readBuf.mapAsync(MAP_MODE_READ);
    const mapped = new Float32Array(readBuf.getMappedRange().slice(0, nTrials * 4 * 4));
    readBuf.unmap();
    return mapped;
  } finally {
    uniBuf.destroy();
    trialsBuf.destroy();
    outBuf.destroy();
    readBuf.destroy();
  }
}

function pickBestTrial(trials: Float32Array, metrics: Float32Array): [number, number, number, number] {
  const nTrials = trials.length / 4;
  let bestIdx = 0;
  let bestRss = Number.POSITIVE_INFINITY;
  for (let i = 0; i < nTrials; i++) {
    const rss = metrics[i * 4 + 3] ?? Number.POSITIVE_INFINITY;
    const sy = metrics[i * 4] ?? 0;
    if (sy > 0 && rss < bestRss) {
      bestRss = rss;
      bestIdx = i;
    }
  }
  return [
    trials[bestIdx * 4] ?? 0,
    trials[bestIdx * 4 + 1] ?? 1,
    trials[bestIdx * 4 + 2] ?? 0.04,
    trials[bestIdx * 4 + 3] ?? 0.35,
  ];
}

function synthesizeFullPattern(
  x: number[],
  reflSin: Float32Array,
  reflW: Float32Array,
  zero: number,
  cellScale: number,
  wCag: number,
  eta: number,
): { ySim: Float64Array; shiftedTth: number[]; shiftedW: number[] } {
  const nPts = x.length;
  const nRefl = reflSin.length;
  const ySim = new Float64Array(nPts);
  const invScale = 1.0 / Math.max(cellScale, 0.5);
  const radTo2Deg = 114.59155902616465;

  const shiftedTth: number[] = [];
  const shiftedW: number[] = [];
  const inv2Sig2: number[] = [];
  const invHf2: number[] = [];

  for (let j = 0; j < nRefl; j++) {
    const sTh = (reflSin[j] ?? 0) * invScale;
    if (sTh > 0.0001 && sTh < 0.99999) {
      const th = Math.asin(sTh);
      const tanTh = Math.tan(th);
      const fwhm = Math.sqrt(Math.max(0.01 * tanTh * tanTh - 0.01 * tanTh + wCag, 5e-5));
      const hf = 0.5 * fwhm;
      const sig = fwhm * 0.4246609;
      shiftedTth.push(th * radTo2Deg + zero);
      shiftedW.push(reflW[j] ?? 0);
      inv2Sig2.push(1.0 / (2.0 * sig * sig));
      invHf2.push(1.0 / (hf * hf));
    }
  }

  let peak = 0;
  for (let i = 0; i < nPts; i++) {
    const xv = x[i] ?? 0;
    let acc = 0;
    for (let j = 0; j < shiftedTth.length; j++) {
      const dx = xv - (shiftedTth[j] ?? 0);
      if (Math.abs(dx) < 2.5) {
        const dx2 = dx * dx;
        const g = Math.exp(-dx2 * (inv2Sig2[j] ?? 1));
        const l = 1.0 / (1.0 + dx2 * (invHf2[j] ?? 1));
        acc += (shiftedW[j] ?? 0) * (eta * l + (1.0 - eta) * g);
      }
    }
    ySim[i] = acc;
    if (acc > peak) peak = acc;
  }

  if (peak > 0) {
    for (let i = 0; i < nPts; i++) {
      ySim[i] = (ySim[i] ?? 0) / peak;
    }
  }
  return { ySim, shiftedTth, shiftedW };
}

function solveLinear3x3(m: number[][], rhs: number[]): [number, number, number] | null {
  const a = [
    [m[0]![0]!, m[0]![1]!, m[0]![2]!, rhs[0]!],
    [m[1]![0]!, m[1]![1]!, m[1]![2]!, rhs[1]!],
    [m[2]![0]!, m[2]![1]!, m[2]![2]!, rhs[2]!],
  ];
  for (let col = 0; col < 3; col++) {
    let pivot = col;
    for (let row = col + 1; row < 3; row++) {
      if (Math.abs(a[row]![col]!) > Math.abs(a[pivot]![col]!)) pivot = row;
    }
    if (Math.abs(a[pivot]![col]!) < 1e-12) return null;
    if (pivot !== col) {
      const tmp = a[col]!;
      a[col] = a[pivot]!;
      a[pivot] = tmp;
    }
    const pv = a[col]![col]!;
    for (let j = col; j < 4; j++) a[col]![j] = a[col]![j]! / pv;
    for (let row = 0; row < 3; row++) {
      if (row === col) continue;
      const f = a[row]![col]!;
      for (let j = col; j < 4; j++) a[row]![j] = a[row]![j]! - f * a[col]![j]!;
    }
  }
  return [a[0]![3]!, a[1]![3]!, a[2]![3]!];
}

function fitScaleAndLinearBg(
  x: number[],
  y: number[],
  bgSnip: number[],
  ySim: Float64Array,
  maxNet: number,
): { scale: number; c0: number; c1: number } {
  const n = x.length;
  const xMin = x[0] ?? 0;
  const xSpan = Math.max((x[n - 1] ?? 1) - xMin, 1e-6);

  let s00 = 0;
  let s01 = 0;
  let s02 = 0;
  let s11 = 0;
  let s12 = 0;
  let s22 = 0;
  let b0 = 0;
  let b1 = 0;
  let b2 = 0;

  for (let i = 0; i < n; i++) {
    const yi = y[i] ?? 0;
    const wi = 1.0 / Math.max(yi, 1.0);
    const r = yi - (bgSnip[i] ?? 0);
    const f0 = ySim[i] ?? 0;
    const f1 = 1.0;
    const f2 = (2.0 * ((x[i] ?? 0) - xMin)) / xSpan - 1.0;

    s00 += wi * f0 * f0;
    s01 += wi * f0 * f1;
    s02 += wi * f0 * f2;
    s11 += wi * f1 * f1;
    s12 += wi * f1 * f2;
    s22 += wi * f2 * f2;
    b0 += wi * f0 * r;
    b1 += wi * f1 * r;
    b2 += wi * f2 * r;
  }

  const sol = solveLinear3x3(
    [
      [s00, s01, s02],
      [s01, s11, s12],
      [s02, s12, s22],
    ],
    [b0, b1, b2],
  );
  const bgBound = Math.max(maxNet * 0.15, 15.0);
  if (sol && Number.isFinite(sol[0]) && sol[0] > 0) {
    return {
      scale: sol[0],
      c0: Math.max(-bgBound, Math.min(bgBound, sol[1])),
      c1: Math.max(-bgBound, Math.min(bgBound, sol[2])),
    };
  }
  const scaleFallback = s00 > 1e-12 ? Math.max(0, b0 / s00) : maxNet;
  return { scale: scaleFallback, c0: 0, c1: 0 };
}

function computeExpCoverage(
  x: number[],
  yNetObs: Float64Array,
  yNetCalc: Float64Array,
  expPeaks: ExpPeakInput[],
  window = 0.2,
): number {
  if (expPeaks.length === 0) return 0;
  let totalW = 0;
  let explainedW = 0;
  for (const p of expPeaks) {
    const tth = p.two_theta;
    const w = p.rel_intensity;
    let obsPk = 0;
    let calcPk = 0;
    let found = false;
    for (let i = 0; i < x.length; i++) {
      const xv = x[i] ?? 0;
      if (xv >= tth - window && xv <= tth + window) {
        found = true;
        const o = yNetObs[i] ?? 0;
        const c = yNetCalc[i] ?? 0;
        if (o > obsPk) obsPk = o;
        if (c > calcPk) calcPk = c;
      }
    }
    if (!found) continue;
    totalW += w;
    if (obsPk > 0 && calcPk >= 0.05 * obsPk) {
      explainedW += w * Math.min(1.0, calcPk / obsPk);
    }
  }
  return totalW > 0 ? explainedW / totalW : 0;
}

function computeGhostFraction(
  yNetObs: Float64Array,
  yNetCalc: Float64Array,
  noiseFloor: number,
): number {
  let calcSum = 0;
  let excessSum = 0;
  for (let i = 0; i < yNetCalc.length; i++) {
    const c = yNetCalc[i] ?? 0;
    const o = yNetObs[i] ?? 0;
    calcSum += c;
    const ex = c - 1.5 * o - noiseFloor;
    if (ex > 0) excessSum += ex;
  }
  if (calcSum <= 1e-9) return 1.0;
  return Math.min(1.0, excessSum / calcSum);
}

function computeIntensityCorr(
  x: number[],
  yNetObs: Float64Array,
  shiftedTth: number[],
  shiftedW: number[],
  window = 0.16,
): number {
  if (shiftedTth.length === 0) return 0;
  let maxW = 0;
  for (const w of shiftedW) if (w > maxW) maxW = w;
  if (maxW <= 0) return 0;

  const tw: number[] = [];
  const ew: number[] = [];
  for (let j = 0; j < shiftedTth.length; j++) {
    const wv = shiftedW[j] ?? 0;
    if (wv < 0.02 * maxW) continue;
    const tc = shiftedTth[j] ?? 0;
    let bestObs = 0;
    let found = false;
    for (let i = 0; i < x.length; i++) {
      const xv = x[i] ?? 0;
      if (xv >= tc - window && xv <= tc + window) {
        found = true;
        const o = yNetObs[i] ?? 0;
        if (o > bestObs) bestObs = o;
      }
    }
    if (found) {
      tw.push(wv);
      ew.push(bestObs);
    }
  }
  if (tw.length < 3) return 0;
  const meanT = tw.reduce((a, b) => a + b, 0) / tw.length;
  const meanE = ew.reduce((a, b) => a + b, 0) / ew.length;
  let num = 0;
  let dt2 = 0;
  let de2 = 0;
  for (let i = 0; i < tw.length; i++) {
    const dt = (tw[i] ?? 0) - meanT;
    const de = (ew[i] ?? 0) - meanE;
    num += dt * de;
    dt2 += dt * dt;
    de2 += de * de;
  }
  if (dt2 <= 1e-12 || de2 <= 1e-12) return 0;
  return Math.max(0, num / Math.sqrt(dt2 * de2));
}

function extractResidualPeaks(
  x: number[],
  y: number[],
  bgSnip: number[],
  yFit: number[],
  anodeWl: number,
  minRel = 0.06,
): Array<Record<string, number>> {
  const n = x.length;
  const resNet = new Float64Array(n);
  let maxOrig = 0;
  for (let i = 0; i < n; i++) {
    const bg = bgSnip[i] ?? 0;
    const obs = Math.max((y[i] ?? 0) - bg, 0);
    const calc = Math.max((yFit[i] ?? 0) - bg, 0);
    if (obs > maxOrig) maxOrig = obs;
    resNet[i] = Math.max(obs - calc, 0);
  }
  if (maxOrig <= 0) return [];
  const thresh = maxOrig * minRel;
  const raw: Array<{ two_theta: number; d_spacing: number; net_intensity: number; rel_to_original: number }> = [];

  for (let i = 2; i < n - 2; i++) {
    const v = resNet[i] ?? 0;
    if (
      v >= thresh &&
      v >= (resNet[i - 1] ?? 0) &&
      v > (resNet[i + 1] ?? 0) &&
      v >= (resNet[i - 2] ?? 0) &&
      v >= (resNet[i + 2] ?? 0)
    ) {
      const tth = x[i] ?? 0;
      const sinTh = Math.sin((tth * Math.PI) / 360.0);
      if (sinTh > 1e-4) {
        const dSp = anodeWl / (2.0 * sinTh);
        raw.push({
          two_theta: Number(tth.toFixed(4)),
          d_spacing: Number(dSp.toFixed(4)),
          net_intensity: Number(v.toFixed(2)),
          rel_to_original: Number((v / maxOrig).toFixed(4)),
        });
      }
    }
  }

  raw.sort((a, b) => b.net_intensity - a.net_intensity);
  const kept: Array<Record<string, number>> = [];
  for (const pk of raw) {
    if (kept.every((k) => Math.abs((k.two_theta ?? 0) - pk.two_theta) >= 0.35)) {
      kept.push(pk);
      if (kept.length >= 9) break;
    }
  }
  return kept;
}

function rankAndCollapse(candidates: Array<Record<string, unknown>>): Array<Record<string, unknown>> {
  const ordered = [...candidates].sort((a, b) => Number(b.fom ?? 0) - Number(a.fom ?? 0));
  let changed = true;
  while (changed) {
    changed = false;
    for (let i = 0; i < ordered.length - 1; i++) {
      const a = ordered[i]!;
      const b = ordered[i + 1]!;
      if (Number(a.fom ?? 0) - Number(b.fom ?? 0) <= 0.8) {
        const aSimple = isStoichiometricSimple(String(a.formula ?? ''));
        const bSimple = isStoichiometricSimple(String(b.formula ?? ''));
        const aN = extractElements(String(a.formula ?? '')).size || 99;
        const bN = extractElements(String(b.formula ?? '')).size || 99;
        if ((bSimple && !aSimple) || (bSimple === aSimple && bN < aN)) {
          ordered[i] = b;
          ordered[i + 1] = a;
          changed = true;
        }
      }
    }
  }

  const kept: Array<Record<string, unknown>> = [];
  for (const c of ordered) {
    const elems = [...extractElements(String(c.formula ?? ''))].sort().join(',');
    const sg = normalizeSg(String(c.space_group ?? c.spaceGroup ?? ''));
    const cell = c.refined_cell as { a: number; b: number; c: number } | undefined;

    let merged = false;
    if (elems && sg) {
      for (const rep of kept) {
        const repElems = [...extractElements(String(rep.formula ?? ''))].sort().join(',');
        const repSg = normalizeSg(String(rep.space_group ?? rep.spaceGroup ?? ''));
        const repCell = rep.refined_cell as { a: number; b: number; c: number } | undefined;
        if (elems === repElems && sgCompatible(sg, repSg) && cellsClose(cell, repCell)) {
          rep.cluster_size = Number(rep.cluster_size ?? 1) + Number(c.cluster_size ?? 1);
          const variants = Array.isArray(rep.variant_ids) ? [...(rep.variant_ids as number[])] : [];
          const cid = Number(c.id);
          if (Number.isFinite(cid) && !variants.includes(cid) && variants.length < 20) {
            variants.push(cid);
          }
          rep.variant_ids = variants;
          merged = true;
          break;
        }
      }
    }
    if (!merged) kept.push({ ...c });
  }
  return kept;
}

function evaluateDecisionLocal(
  refined: Array<Record<string, unknown>>,
  x: number[],
  y: number[],
  bgSnip: number[],
  anodeWl: number,
): Record<string, unknown> {
  if (refined.length === 0) {
    return {
      status: 'NO_CONFIDENT_MATCH',
      winner_id: null,
      winner_name: null,
      winner_formula: null,
      confidence: 0,
      fom_margin: 0,
      rwp_ratio: 1,
      tied_ids: [],
      distinguishing_elements: [],
      residual_peaks: [],
      message: 'Ningún candidato superó el refinamiento físico.',
    };
  }

  const top1 = refined[0]!;
  const fom1 = Number(top1.fom ?? 0);
  const d1 = (top1.details ?? {}) as Record<string, number>;
  const r2_1 = Number(d1.profile_r2 ?? 0);
  const cov1 = Number(d1.exp_coverage ?? 0);
  const ghost1 = Number(d1.ghost_fraction ?? 1);
  const cos1 = Number(d1.profile_cosine ?? 0);
  const icorr1 = Number(d1.intensity_corr ?? 0);
  const rwpNet1 = Number(d1.r_wp_net ?? 999);
  const fomMarginRaw =
    refined.length > 1 ? Number((fom1 - Number(refined[1]!.fom ?? 0)).toFixed(2)) : Number(fom1.toFixed(2));

  const residualPeaks = Array.isArray(top1.refined_y)
    ? extractResidualPeaks(x, y, bgSnip, top1.refined_y as number[], anodeWl)
    : [];
  const maxResRel = residualPeaks.reduce((m, p) => Math.max(m, Number(p.rel_to_original ?? 0)), 0);

  if (
    cov1 >= 0.25 &&
    cov1 < 0.78 &&
    ghost1 <= 0.22 &&
    cos1 >= 0.45 &&
    (icorr1 >= 0.6 || r2_1 >= 0.25) &&
    residualPeaks.length >= 2 &&
    (r2_1 < 0.88 || maxResRel >= 0.15)
  ) {
    return {
      status: 'MULTIPHASE_SUSPECTED',
      winner_id: top1.id,
      winner_name: top1.name,
      winner_formula: top1.formula,
      confidence: Number(fom1.toFixed(1)),
      fom_margin: fomMarginRaw,
      rwp_ratio: 1.0,
      tied_ids: [],
      distinguishing_elements: [],
      residual_peaks: residualPeaks,
      message: `Fase primaria ${String(top1.formula ?? '')} detectada (cobertura ${(cov1 * 100).toFixed(0)}%), pero quedan ${residualPeaks.length} picos residuales sin explicar (posible muestra multifase).`,
    };
  }

  if (fom1 < 65.0 || r2_1 < 0.5 || ghost1 > 0.35) {
    return {
      status: 'NO_CONFIDENT_MATCH',
      winner_id: top1.id,
      winner_name: top1.name,
      winner_formula: top1.formula,
      confidence: Number(fom1.toFixed(1)),
      fom_margin: fomMarginRaw,
      rwp_ratio: 1.0,
      tied_ids: [],
      distinguishing_elements: [],
      residual_peaks: residualPeaks,
      message: 'Ningún candidato alcanza ajuste físico suficiente (R² o cobertura demasiado bajos).',
    };
  }

  const tied: Array<Record<string, unknown>> = [];
  for (let i = 1; i < refined.length; i++) {
    const c = refined[i]!;
    const fomC = Number(c.fom ?? 0);
    const rwpNetC = Number(((c.details ?? {}) as Record<string, number>).r_wp_net ?? 999);
    if (fom1 - fomC < 5.0 && rwpNetC / Math.max(rwpNet1, 1.0) < 1.25) {
      tied.push(c);
    }
  }

  const fomMargin =
    refined.length > 1 ? Number((fom1 - Number(refined[1]!.fom ?? 0)).toFixed(2)) : Number(fom1.toFixed(2));
  const rwpRatio =
    refined.length > 1
      ? Number((Number(((refined[1]!.details ?? {}) as Record<string, number>).r_wp_net ?? 999) / Math.max(rwpNet1, 1.0)).toFixed(3))
      : 9.99;

  if (tied.length === 0 && fom1 >= 75.0 && r2_1 >= 0.7) {
    return {
      status: 'CONFIRMED_SINGLE',
      winner_id: top1.id,
      winner_name: top1.name,
      winner_formula: top1.formula,
      confidence: Number(fom1.toFixed(1)),
      fom_margin: fomMargin,
      rwp_ratio: rwpRatio,
      tied_ids: [],
      distinguishing_elements: [],
      residual_peaks: residualPeaks,
      message: `Candidato único confirmado: ${String(top1.name || top1.formula || '')} (FOM ${fom1.toFixed(1)}%, margen +${fomMargin.toFixed(1)}).`,
    };
  }

  const topElems = extractElements(String(top1.formula ?? ''));
  const diffElems = new Set<string>();
  for (const tc of tied) {
    const te = extractElements(String(tc.formula ?? ''));
    for (const el of topElems) if (!te.has(el)) diffElems.add(el);
    for (const el of te) if (!topElems.has(el)) diffElems.add(el);
  }
  const elemsSorted = [...diffElems].sort();
  const tiedFormulas = tied.slice(0, 3).map((tc) => String(tc.formula || tc.id));
  const elemHint = elemsSorted.length > 0 ? ` Elementos diferenciadores: ${elemsSorted.join(', ')}.` : '';

  return {
    status: 'AMBIGUOUS_TIE',
    winner_id: top1.id,
    winner_name: top1.name,
    winner_formula: top1.formula,
    confidence: Number(fom1.toFixed(1)),
    fom_margin: fomMargin,
    rwp_ratio: rwpRatio,
    tied_ids: tied.map((tc) => tc.id),
    distinguishing_elements: elemsSorted,
    residual_peaks: residualPeaks,
    message: `Empate físico entre ${String(top1.formula ?? '')} y ${tiedFormulas.join(', ')}.${elemHint}`,
  };
}

export async function runWebGpuRietveld(input: WebGpuRietveldInput): Promise<WebGpuRietveldOutput> {
  const tStart = performance.now();
  const { x, y, bgSnip, noiseFloor, expPeaks, anodeWl, candidates, onProgress } = input;

  if (x.length < 10 || x.length !== y.length || candidates.length === 0) {
    return {
      decision: evaluateDecisionLocal([], x, y, bgSnip, anodeWl),
      candidates: [],
      compute_backend: 'web-cpu',
      compute_device: 'Browser CPU',
      elapsed_ms: 0,
    };
  }

  const stride = Math.max(1, Math.floor(x.length / 1024));
  const optXList: number[] = [];
  const optYNetList: number[] = [];
  const optWtList: number[] = [];
  let maxNet = 0;
  let weightedY2Sum = 0;

  for (let i = 0; i < x.length; i++) {
    const yi = y[i] ?? 0;
    const bg = bgSnip[i] ?? 0;
    const net = Math.max(yi - bg, 0);
    if (net > maxNet) maxNet = net;
    weightedY2Sum += (yi * yi) / Math.max(yi, 1.0);
    if (i % stride === 0) {
      optXList.push(x[i] ?? 0);
      optYNetList.push(net);
      optWtList.push(1.0 / Math.max(yi, 1.0));
    }
  }

  const xOpt = new Float32Array(optXList);
  const yNetOpt = new Float32Array(optYNetList);
  const wtOpt = new Float32Array(optWtList);
  const nPtsOpt = xOpt.length;

  let device: WebGpuDevice | null = null;
  let pipeline: { getBindGroupLayout: (index: number) => unknown } | null = null;
  let xBuf: WebGpuBuffer | null = null;
  let yNetBuf: WebGpuBuffer | null = null;
  let wtBuf: WebGpuBuffer | null = null;
  let computeBackend: 'webgpu' | 'web-cpu' = 'web-cpu';
  let computeDevice = 'Browser CPU Fallback';

  const gpuStatus = await detectWebGpu();
  const gpuApi = getNavigatorGpu();
  if (gpuStatus.available && gpuApi) {
    try {
      const adapter = await gpuApi.requestAdapter({ powerPreference: 'high-performance' });
      if (adapter) {
        device = await adapter.requestDevice();
        const shaderModule = device.createShaderModule({ code: WGSL_RIETVELD_SHADER });
        pipeline = device.createComputePipeline({
          layout: 'auto',
          compute: { module: shaderModule, entryPoint: 'main' },
        });
        xBuf = device.createBuffer({
          size: alignBufferSize(xOpt.byteLength),
          usage: USAGE_STORAGE | USAGE_COPY_DST,
        });
        yNetBuf = device.createBuffer({
          size: alignBufferSize(yNetOpt.byteLength),
          usage: USAGE_STORAGE | USAGE_COPY_DST,
        });
        wtBuf = device.createBuffer({
          size: alignBufferSize(wtOpt.byteLength),
          usage: USAGE_STORAGE | USAGE_COPY_DST,
        });
        device.queue.writeBuffer(xBuf, 0, xOpt);
        device.queue.writeBuffer(yNetBuf, 0, yNetOpt);
        device.queue.writeBuffer(wtBuf, 0, wtOpt);
        computeBackend = 'webgpu';
        computeDevice = gpuStatus.label;
      }
    } catch {
      device = null;
      pipeline = null;
      computeBackend = 'web-cpu';
      computeDevice = 'Browser CPU Fallback';
    }
  }

  const stage1Trials = buildStage1Trials();
  const rawResults: Array<Record<string, unknown>> = [];
  const xMin = x[0] ?? 0;
  const xSpan = Math.max((x[x.length - 1] ?? 1) - xMin, 1e-6);
  const nExpPeaks = Math.max(expPeaks.length, 1);

  try {
    for (let idx = 0; idx < candidates.length; idx++) {
      const cand = candidates[idx]!;
      onProgress?.(idx, candidates.length, String(cand.name || cand.formula || cand.id));

      const tthArr = cand.tth ?? [];
      const wArr = cand.weights ?? [];
      if (tthArr.length === 0 || tthArr.length !== wArr.length) continue;

      const nRefl = tthArr.length;
      const reflSin = new Float32Array(nRefl);
      const reflW = new Float32Array(nRefl);
      for (let j = 0; j < nRefl; j++) {
        reflSin[j] = Math.sin(((tthArr[j] ?? 0) * Math.PI) / 360.0);
        reflW[j] = wArr[j] ?? 0;
      }

      let bestZ = 0;
      let bestS = 1;
      let bestW = 0.04;
      let bestEta = 0.35;

      if (device && pipeline && xBuf && yNetBuf && wtBuf) {
        const reflSinBuf = device.createBuffer({
          size: alignBufferSize(reflSin.byteLength),
          usage: USAGE_STORAGE | USAGE_COPY_DST,
        });
        const reflWBuf = device.createBuffer({
          size: alignBufferSize(reflW.byteLength),
          usage: USAGE_STORAGE | USAGE_COPY_DST,
        });
        try {
          device.queue.writeBuffer(reflSinBuf, 0, reflSin);
          device.queue.writeBuffer(reflWBuf, 0, reflW);

          const m1 = await runGpuBatch(
            device, pipeline, xBuf, yNetBuf, wtBuf, reflSinBuf, reflWBuf, nPtsOpt, nRefl, stage1Trials,
          );
          [bestZ, bestS, bestW, bestEta] = pickBestTrial(stage1Trials, m1);

          const s2Trials = buildStage2Trials(bestZ, bestS, bestW);
          const m2 = await runGpuBatch(
            device, pipeline, xBuf, yNetBuf, wtBuf, reflSinBuf, reflWBuf, nPtsOpt, nRefl, s2Trials,
          );
          [bestZ, bestS, bestW, bestEta] = pickBestTrial(s2Trials, m2);

          const s3Trials = buildStage3Trials(bestZ, bestS, bestW, bestEta);
          const m3 = await runGpuBatch(
            device, pipeline, xBuf, yNetBuf, wtBuf, reflSinBuf, reflWBuf, nPtsOpt, nRefl, s3Trials,
          );
          [bestZ, bestS, bestW, bestEta] = pickBestTrial(s3Trials, m3);
        } finally {
          reflSinBuf.destroy();
          reflWBuf.destroy();
        }
      } else {
        const m1 = evalTrialsCpu(xOpt, yNetOpt, wtOpt, reflSin, reflW, stage1Trials);
        [bestZ, bestS, bestW, bestEta] = pickBestTrial(stage1Trials, m1);

        const s2Trials = buildStage2Trials(bestZ, bestS, bestW);
        const m2 = evalTrialsCpu(xOpt, yNetOpt, wtOpt, reflSin, reflW, s2Trials);
        [bestZ, bestS, bestW, bestEta] = pickBestTrial(s2Trials, m2);

        const s3Trials = buildStage3Trials(bestZ, bestS, bestW, bestEta);
        const m3 = evalTrialsCpu(xOpt, yNetOpt, wtOpt, reflSin, reflW, s3Trials);
        [bestZ, bestS, bestW, bestEta] = pickBestTrial(s3Trials, m3);
      }

      const { ySim, shiftedTth, shiftedW } = synthesizeFullPattern(
        x, reflSin, reflW, bestZ, bestS, bestW, bestEta,
      );
      const { scale, c0, c1 } = fitScaleAndLinearBg(x, y, bgSnip, ySim, maxNet);

      const nFull = x.length;
      const yFitArr = new Array<number>(nFull);
      const yNetObs = new Float64Array(nFull);
      const yNetCalc = new Float64Array(nFull);

      let wResSq = 0;
      let obsNetSq = 0;
      let netDiffSq = 0;
      let dotOC = 0;
      let calcNetSq = 0;

      for (let i = 0; i < nFull; i++) {
        const yi = y[i] ?? 0;
        const xNorm = (2.0 * ((x[i] ?? 0) - xMin)) / xSpan - 1.0;
        const bgTot = Math.max((bgSnip[i] ?? 0) + c0 + c1 * xNorm, 0);
        const sig = (ySim[i] ?? 0) * scale;
        const yFit = bgTot + sig;
        yFitArr[i] = Number(yFit.toFixed(3));

        const no = Math.max(yi - bgTot, 0);
        yNetObs[i] = no;
        yNetCalc[i] = sig;

        const diff = yi - yFit;
        wResSq += (diff * diff) / Math.max(yi, 1.0);
        obsNetSq += no * no;
        const nd = no - sig;
        netDiffSq += nd * nd;
        dotOC += no * sig;
        calcNetSq += sig * sig;
      }

      const rWp = weightedY2Sum > 0 ? Math.sqrt(wResSq / weightedY2Sum) * 100.0 : 999.0;
      const dof = Math.max(nFull - 7, 1);
      const rExp = weightedY2Sum > 0 ? Math.sqrt(dof / weightedY2Sum) * 100.0 : 1.0;
      const gof = rWp / Math.max(rExp, 0.1);
      const rWpNet = obsNetSq > 0 ? Math.sqrt(netDiffSq / obsNetSq) * 100.0 : 999.0;
      const profileR2 = obsNetSq > 0 ? Math.max(0, 1.0 - netDiffSq / obsNetSq) : 0;
      const profileCos = obsNetSq > 0 && calcNetSq > 0 ? dotOC / Math.sqrt(obsNetSq * calcNetSq) : 0;
      const expCoverage = computeExpCoverage(x, yNetObs, yNetCalc, expPeaks);
      const ghostFraction = computeGhostFraction(yNetObs, yNetCalc, noiseFloor);
      const intensityCorr = computeIntensityCorr(x, yNetObs, shiftedTth, shiftedW);

      const nSigTheor = Number(cand.n_sig_theor ?? shiftedTth.length);
      const nCellParams = Number(cand.n_cell_params ?? 3);
      const ratio = Math.max(1.0, nSigTheor / Math.max(nExpPeaks * 2.0, 12.0));
      const cellPen = 1.0 + 0.015 * Math.max(0, nCellParams - 2);
      const parsimony = 1.0 / ((1.0 + 0.35 * Math.log(ratio)) * cellPen);

      const hasSf = Boolean(cand.has_structure_factors);
      let rawFom =
        (0.35 * profileR2 + 0.25 * profileCos + 0.2 * expCoverage + 0.2 * (1.0 - ghostFraction)) * parsimony;
      if (!hasSf) rawFom *= 0.85;
      const fom = Math.max(0, Math.min(100, rawFom * 100.0));

      const baseCell = cand.cell ?? {
        a: Number(cand.a ?? 0),
        b: Number(cand.b ?? 0),
        c: Number(cand.c ?? 0),
        alpha: Number(cand.alpha ?? 90),
        beta: Number(cand.beta ?? 90),
        gamma: Number(cand.gamma ?? 90),
      };
      const refinedCell = {
        a: Number((baseCell.a * bestS).toFixed(5)),
        b: Number((baseCell.b * bestS).toFixed(5)),
        c: Number((baseCell.c * bestS).toFixed(5)),
        alpha: Number(baseCell.alpha.toFixed(3)),
        beta: Number(baseCell.beta.toFixed(3)),
        gamma: Number(baseCell.gamma.toFixed(3)),
      };

      const { tth: _dropTth, weights: _dropW, ...restCand } = cand;
      void _dropTth;
      void _dropW;

      rawResults.push({
        ...restCand,
        fom: Number(fom.toFixed(2)),
        matchScore: Number(fom.toFixed(2)),
        gof: Number(gof.toFixed(3)),
        r_wp: Number(rWp.toFixed(3)),
        r_wp_net: Number(rWpNet.toFixed(2)),
        space_group: cand.space_group || cand.spaceGroup || '',
        crystal_system: cand.crystal_system || '',
        has_structure_factors: hasSf,
        compute_backend: computeBackend,
        compute_device: computeDevice,
        refined_cell: refinedCell,
        refined_y: yFitArr,
        is_refined: true,
        details: {
          intensity_corr: Number(intensityCorr.toFixed(3)),
          density_penalty: Number(parsimony.toFixed(3)),
          n_theor: nSigTheor,
          zero_shift: Number(bestZ.toFixed(4)),
          r_wp_net: Number(rWpNet.toFixed(2)),
          profile_r2: Number(profileR2.toFixed(4)),
          profile_cosine: Number(profileCos.toFixed(4)),
          exp_coverage: Number(expCoverage.toFixed(4)),
          ghost_fraction: Number(ghostFraction.toFixed(4)),
          r_pref: 1.0,
          has_structure_factors: hasSf,
          crystal_system: cand.crystal_system || '',
          space_group: cand.space_group || cand.spaceGroup || '',
          compute_backend: computeBackend,
          compute_device: computeDevice,
        },
      });
    }
    onProgress?.(candidates.length, candidates.length, 'Finalizado');
  } finally {
    xBuf?.destroy();
    yNetBuf?.destroy();
    wtBuf?.destroy();
    device?.destroy?.();
  }

  const refined = rankAndCollapse(rawResults);
  const decision = evaluateDecisionLocal(refined, x, y, bgSnip, anodeWl);

  return {
    decision,
    candidates: refined,
    compute_backend: computeBackend,
    compute_device: computeDevice,
    elapsed_ms: Math.round(performance.now() - tStart),
  };
}
