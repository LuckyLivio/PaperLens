export const preferenceKey = 'paperlens.workbench.v1';
export const pdfMethod = 'paperrank-v2-pdf';
export function usesReconstructedInput(method: string) {
  return [pdfMethod, 'paperrank-hybrid', 'qwen-hybrid'].includes(method);
}

export interface WorkspacePreferences {
  theme: 'light' | 'dark';
  leftWidth: number;
  rightWidth: number;
  method: string;
  reconstruction: boolean;
  assembly: boolean;
  showBoxes: boolean;
  compare: boolean;
  recent: string[];
}

export const defaultPreferences: WorkspacePreferences = {
  theme: 'light',
  leftWidth: 248,
  rightWidth: 424,
  method: '',
  reconstruction: false,
  assembly: false,
  showBoxes: false,
  compare: false,
  recent: [],
};

export function bounded(value: number, min: number, max: number) {
  return Math.max(min, Math.min(value, max));
}

export function readPreferences(): WorkspacePreferences {
  try {
    const saved = JSON.parse(window.localStorage.getItem(preferenceKey) ?? '{}');
    if (!saved || typeof saved !== 'object') return defaultPreferences;
    return {
      theme: saved.theme === 'dark' ? 'dark' : 'light',
      leftWidth: typeof saved.leftWidth === 'number' ? bounded(saved.leftWidth, 184, 380) : defaultPreferences.leftWidth,
      rightWidth: typeof saved.rightWidth === 'number' ? bounded(saved.rightWidth, 304, 680) : defaultPreferences.rightWidth,
      method: typeof saved.method === 'string' ? saved.method : '',
      reconstruction: saved.reconstruction === true,
      // Earlier mode buttons enabled assembly without a separate user choice.
      assembly: saved.assemblyPreferenceVersion === 1 && saved.assembly === true,
      showBoxes: saved.showBoxes === true,
      compare: saved.compare === true,
      recent: Array.isArray(saved.recent)
        ? saved.recent.filter((id: unknown): id is string => typeof id === 'string' && /^[a-f\d]{64}$/.test(id)).slice(0, 12)
        : [],
    };
  } catch {
    return defaultPreferences;
  }
}

const methodLabels: Record<string, string> = {
  bm25: 'BM25',
  qwen: 'Qwen',
  tfidf: 'TF-IDF',
  fusion: 'Fixed fusion',
  ablated: 'Learned lexical/semantic',
  paperrank: 'PaperRank V1',
  'paperrank-v2': 'PaperRank V2',
  'paperrank-v2-uniform': 'PaperRank V2 uniform',
  [pdfMethod]: 'PaperRank V2 PDF',
  'paperrank-hybrid': 'PaperRank Hybrid · Answer-aware',
  'qwen-hybrid': 'BM25 + Qwen · Answer-aware control',
};

export function methodLabel(id: string, fallback?: string) {
  return methodLabels[id] ?? fallback ?? id;
}

export function methodOptionLabel(id: string, isDefault: boolean, fallback?: string) {
  const experimental: Record<string, string> = {
    ablated: 'PaperRank V1 ablated',
    'paperrank-v2': 'PaperRank V2-B · hard-negative experiment',
    'paperrank-v2-uniform': 'PaperRank V2-B · uniform negatives',
    [pdfMethod]: 'PaperRank V2 PDF · frozen policy',
  };
  const label = experimental[id] ?? methodLabel(id, fallback);
  return isDefault ? `${label} (default)` : label;
}

export function methodGroup(id: string) {
  if (id === 'paperrank-hybrid' || id === 'qwen-hybrid') return 'Joint reranking · experimental';
  if (id === pdfMethod) return 'PDF policy';
  return id.startsWith('paperrank') || id === 'ablated' ? 'Learned ranking' : 'Baselines';
}
