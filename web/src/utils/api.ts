const rawPy = import.meta.env.VITE_PY_API_URL as string | undefined;
const rawCs = import.meta.env.VITE_CS_API_URL as string | undefined;

export const PY_API_BASE = rawPy !== undefined ? rawPy.replace(/\/+$/, '') : 'http://localhost:8000';
export const CS_API_BASE = rawCs !== undefined ? rawCs.replace(/\/+$/, '') : 'http://localhost:7071';
