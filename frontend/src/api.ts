import type { DocumentDetail, DocumentSummary, Evaluations, Health, Paragraph, SampleInfo, SearchResponse } from './types.ts';

async function request(path: string, init?: RequestInit) {
  const response = await fetch(`/api${path}`, init);
  if (!response.ok) {
    const error: unknown = await response.json().catch(() => null);
    const detail = typeof error === 'object' && error !== null && 'detail' in error ? error.detail : null;
    throw new Error(typeof detail === 'string' ? detail : `Local server returned ${response.status}.`);
  }
  return response;
}

function jsonPost(body: unknown, signal?: AbortSignal): RequestInit {
  return {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
    signal,
  };
}

const documentPath = (id: string) => `/documents/${encodeURIComponent(id)}`;

export const api = {
  async health(): Promise<Health> {
    return (await request('/health')).json();
  },
  async evaluations(signal: AbortSignal): Promise<Evaluations> {
    return (await request('/evaluations', { signal })).json();
  },
  async documents(): Promise<DocumentSummary[]> {
    const body = await (await request('/documents')).json();
    return body.documents;
  },
  async detail(id: string, signal?: AbortSignal): Promise<DocumentDetail> {
    return (await request(documentPath(id), { signal })).json();
  },
  async upload(file: File): Promise<DocumentSummary> {
    const data = new FormData();
    data.set('file', file);
    return (await request('/documents', { method: 'POST', body: data })).json();
  },
  async retry(id: string): Promise<DocumentSummary> {
    return (await request(`${documentPath(id)}/retry`, { method: 'POST' })).json();
  },
  async opened(id: string): Promise<DocumentSummary> {
    return (await request(`${documentPath(id)}/open`, { method: 'POST', body: '' })).json();
  },
  async rename(id: string, name: string): Promise<DocumentSummary> {
    return (await request(documentPath(id), { ...jsonPost({ name }), method: 'PATCH' })).json();
  },
  async remove(id: string) {
    await request(documentPath(id), { method: 'DELETE' });
  },
  async sample(): Promise<SampleInfo> {
    return (await request('/sample')).json();
  },
  async loadSample(): Promise<DocumentSummary> {
    return (await request('/sample', { method: 'POST', body: '' })).json();
  },
  async evidenceGroup(id: string, profile: string, groupId: string, signal: AbortSignal): Promise<{ parts: Paragraph[] }> {
    const params = new URLSearchParams({profile, group_id: groupId});
    return (await request(`${documentPath(id)}/evidence-group?${params}`, { signal })).json();
  },
  async search(id: string, query: string, method: string, reconstruction: boolean, assembly: boolean, signal: AbortSignal): Promise<SearchResponse> {
    return (await request(`${documentPath(id)}/search`, jsonPost({ query, method, reconstruction, assembly, limit: 30 }, signal))).json();
  },
  async exportEvidence(id: string, format: 'md' | 'json', result: SearchResponse) {
    const body = {
      query: result.query,
      method: result.method,
      profile: result.reconstruction?.mode ?? 'raw',
      assembly: result.reconstruction?.assembly ?? 'off',
      results: result.results.map(({ paragraph_id, score, comparison, retrieval }) => ({ paragraph_id, score, comparison, retrieval })),
    };
    const response = await request(`${documentPath(id)}/export/${format}`, jsonPost(body));
    await save(response, `paperlens-evidence.${format}`);
  },
  async exportTable(id: string, block: string, rows?: string[][]) {
    const url = `${documentPath(id)}/tables/${encodeURIComponent(block)}/csv`;
    await save(await request(url, jsonPost({ rows })), 'paperlens-table.csv');
  },
  async previewData(id: string, offset: number, length: number, signal: AbortSignal) {
    const url = `/api${documentPath(id)}/preview-data?offset=${offset}&length=${length}`;
    const response = await fetch(url, { cache: 'no-store', signal });
    if (response.status === 409 && response.headers.get('X-PaperLens-PDF-State') === 'pending') return undefined;
    if (response.status !== 200) {
      throw Object.assign(new Error(`Loading preview data returned HTTP ${response.status}.`), { status: response.status });
    }
    const body = await response.json();
    if (body.offset !== offset || !Number.isSafeInteger(body.size) || body.size <= offset || typeof body.data !== 'string') {
      throw new Error('The local service returned invalid PDF preview data.');
    }
    const decoded = atob(body.data);
    if (decoded.length !== Math.min(length, body.size - offset)) {
      throw new Error('The local service returned incomplete PDF preview data.');
    }
    const data = new Uint8Array(decoded.length);
    for (let index = 0; index < data.length; index++) data[index] = decoded.charCodeAt(index);
    return { size: body.size as number, data };
  },
};

async function save(response: Response, fallback: string) {
  const disposition = response.headers.get('Content-Disposition') ?? '';
  const filename = /filename="?([\w.-]+)"?/.exec(disposition)?.[1] ?? fallback;
  const url = URL.createObjectURL(await response.blob());
  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  document.body.append(link);
  link.click();
  link.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function errorMessage(error: unknown) {
  return error instanceof Error ? error.message : 'The local request failed.';
}
