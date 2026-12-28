export interface AnodeSpec {
  symbol: string;
  name: string;
  ka1: number;
  ka2: number;
}

export const ANODE_SPECS: AnodeSpec[] = [
  { symbol: 'Cu', name: 'Cobre', ka1: 1.5406, ka2: 1.54439 },
  { symbol: 'Co', name: 'Cobalto', ka1: 1.78896, ka2: 1.79285 },
  { symbol: 'Mo', name: 'Molibdeno', ka1: 0.7093, ka2: 0.71359 },
  { symbol: 'Fe', name: 'Hierro', ka1: 1.93604, ka2: 1.93998 },
  { symbol: 'Cr', name: 'Cromo', ka1: 2.2897, ka2: 2.29361 },
  { symbol: 'W', name: 'Tungsteno', ka1: 0.20901, ka2: 0.21381 },
];

export const ANODE_WL_MAP: Record<string, number> = Object.fromEntries(
  ANODE_SPECS.map((a) => [a.symbol, a.ka1]),
);

export interface FormulaToken {
  text: string;
  sub: boolean;
}

export function formatFormulaTokens(formula: string | undefined | null): FormulaToken[] {
  if (!formula) return [{ text: '—', sub: false }];
  const tokens: FormulaToken[] = [];
  const regex = /([A-Za-z()[\]·]+|\d+(?:\.\d+)?)/g;
  let lastIdx = 0;
  let match: RegExpExecArray | null = regex.exec(formula);
  while (match !== null) {
    if (match.index > lastIdx) {
      tokens.push({ text: formula.slice(lastIdx, match.index), sub: false });
    }
    const piece = match[0] ?? '';
    const isNum = /^\d/.test(piece);
    tokens.push({ text: piece, sub: isNum });
    lastIdx = match.index + piece.length;
    match = regex.exec(formula);
  }
  if (lastIdx < formula.length) {
    tokens.push({ text: formula.slice(lastIdx), sub: false });
  }
  return tokens.length > 0 ? tokens : [{ text: formula, sub: false }];
}

export function formatBackendLabel(tag?: string): string {
  const t = String(tag || '').toLowerCase();
  if (t === 'cuda') return 'CUDA';
  if (t === 'rocm') return 'ROCm';
  if (t === 'mps') return 'MPS';
  if (t === 'webgpu') return 'WebGPU';
  if (t === 'web-cpu') return 'Web-CPU';
  return 'CPU';
}

export function formatDuration(ms: number): string {
  if (ms >= 1000) return `${(ms / 1000).toFixed(2)} s`;
  return `${Math.round(ms)} ms`;
}
