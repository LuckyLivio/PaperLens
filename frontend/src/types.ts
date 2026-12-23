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
  original_parts?: { block_id: string | null; text: string; source: Location | null; role?: string; parent_block_id?: string | null }[];
  reconstruction_rules?: string[];
  assembly_group_id?: string;
  assembly_part_index?: number;
  assembly_part_count?: number;
  assembly_rules?: string[];
}

export interface DocumentBlock {
  block_id: string;
  type: string;
  source_type?: string;
  source_block_id?: string;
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
  retrieval?: {
    bm25_rank: number;
    semantic_rank: number;
    fusion_rank: number;
    rrf_score: number;
    reranker_score: number;
    final_rank: number;
  };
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
  pages?: number | number[];
}

export interface DocumentSummary {
  id: string;
  name: string;
  state: 'queued' | 'parsing' | 'ready' | 'failed';
  parser?: ParserInfo;
  error?: string;
  created_at?: string;
  last_opened_at?: string | null;
  sample?: boolean;
  cached?: boolean;
  cache_hit?: boolean;
  page_count?: number | null;
  formula_count?: number | null;
  table_count?: number | null;
  image_count?: number | null;
  elapsed_seconds?: number | null;
}

export type DocumentDetail = DocumentSummary & Partial<ParsedDocument>;

export interface SampleInfo {
  available: boolean;
  name?: string | null;
  source_url?: string | null;
}

export interface SearchMethod {
  id: string;
  label: string;
  available: boolean;
}

export interface Health {
  status: string;
  research?: boolean;
  methods: SearchMethod[];
  default_method: string;
  model?: unknown;
}

export interface AnswerItem {
  text: string;
  quote: string;
  rank: number;
  paragraph_id: string;
  start: number;
  end: number;
  sources: Location[];
  section_path: string[];
}

export interface PassageAnswer {
  version: string;
  status: 'extracts' | 'insufficient';
  reason?: string;
  items: AnswerItem[];
}

export interface SearchResponse {
  query: string;
  method: string;
  results: Evidence[];
  answer?: PassageAnswer;
  stages_ms?: { retrieval?: number; answer?: number; cache_lookup?: number };
  qwen_results?: Evidence[];
  candidate_count?: number;
  shortlist_count?: number;
  model?: unknown;
  timing_ms?: number | Record<string, number>;
  cache_hit?: boolean;
  serving?: {
    method: string;
    checkpoint?: string;
    weights_sha256?: string | null;
    embedding_revision?: string | null;
    feature_pipeline: string;
    candidate_profile: string;
    parser_profile: string;
    feature_count?: number;
    residual_alpha?: number;
    network?: Record<string, unknown>;
    budget?: number;
    instruction?: string;
    reranker?: { revision?: string };
  };
  reconstruction?: {
    mode: 'raw' | 'reconstructed' | 'context';
    assembly?: 'off' | 'before_recall' | 'before_rerank';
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
