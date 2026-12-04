export type Rect = [number, number, number, number];

export interface Location {
  block_id: string;
  page_index: number;
  bbox: Rect | null;
  coordinate_space: string | null;
}

export interface Paragraph {
  paragraph_id: string;
  section_id: string;
  section_path: string[];
  text: string;
  sources: Location[];
  original_parts?: { block_id: string | null; text: string; source: Location | null }[];
  reconstruction_rules?: string[];
}

export interface DocumentBlock {
  block_id: string;
  type: string;
  text?: string;
  latex?: string;
  table_html?: string;
  table_rows?: TableCell[][];
  caption?: string | string[];
  location: Location;
  section_path: string[];
}

export interface DocumentPage {
  page_index: number;
  width: number;
  height: number;
  rotation: number;
}

export interface ParsedDocument {
  pages: DocumentPage[];
  paragraphs: Paragraph[];
  blocks: DocumentBlock[];
}

export interface TableCell {
  text: string;
  header: boolean;
  rowspan: number;
  colspan: number;
}

export interface Evidence extends Paragraph {
  score: number;
  comparison?: {
    qwen_rank: number;
    v2_rank: number;
    qwen_cosine: number;
    residual: number;
  };
}

export interface ParserInfo {
  name?: string;
  version?: string;
  tier?: string;
  backend?: string;
  device?: string;
  seconds?: number;
  pages?: number;
}

export interface DocumentSummary {
  id: string;
  name: string;
  state: 'queued' | 'parsing' | 'ready' | 'failed';
  parser?: ParserInfo;
  error?: string;
  created_at?: string;
}

export type DocumentDetail = DocumentSummary & Partial<ParsedDocument>;

export interface SearchMethod {
  id: string;
  label: string;
  available: boolean;
}

export interface Health {
  status: string;
  methods: SearchMethod[];
  default_method: string;
  model?: unknown;
}

export interface SearchResponse {
  query: string;
  method: string;
  results: Evidence[];
  qwen_results?: Evidence[];
  candidate_count?: number;
  model?: unknown;
  timing_ms?: number | Record<string, number>;
  reconstruction?: {
    mode: 'raw' | 'reconstructed' | 'context';
    raw_count: number;
    candidate_count: number;
  };
}

export interface EvaluationRow {
  id: string;
  method: string;
  mrr: number;
}

export interface EvaluationSummary {
  documents: number;
  questions: number;
  rows: EvaluationRow[];
  development?: { documents: number; questions: number };
  contrasts?: { label: string; delta: number; ci95: [number, number] }[];
}

export interface Evaluations {
  qasper: EvaluationSummary | null;
  pdf: EvaluationSummary | null;
}
