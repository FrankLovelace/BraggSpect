import { ref } from 'vue';

export type LabTheme = 'light' | 'dark';

const STORAGE_KEY = 'braggspect_theme';

const resolveInitialTheme = (): LabTheme => {
  if (typeof window === 'undefined') return 'light';
  const saved = window.localStorage.getItem(STORAGE_KEY);
  return saved === 'dark' ? 'dark' : 'light';
};

const currentTheme = ref<LabTheme>(resolveInitialTheme());

const applyTheme = (mode: LabTheme) => {
  if (typeof document !== 'undefined') {
    document.documentElement.dataset.theme = mode;
  }
  if (typeof window !== 'undefined') {
    window.localStorage.setItem(STORAGE_KEY, mode);
  }
};

applyTheme(currentTheme.value);

export function useTheme() {
  const setTheme = (mode: LabTheme) => {
    currentTheme.value = mode;
    applyTheme(mode);
  };

  const toggleTheme = () => {
    setTheme(currentTheme.value === 'light' ? 'dark' : 'light');
  };

  return {
    theme: currentTheme,
    setTheme,
    toggleTheme,
  };
}
