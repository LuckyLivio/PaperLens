import type { DocumentDetail, DocumentSummary, Evaluations, Health, SampleInfo, SearchResponse } from './types.ts';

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
  async search(id: string, query: string, method: string, reconstruction: boolean, signal: AbortSignal): Promise<SearchResponse> {
    return (await request(`${documentPath(id)}/search`, jsonPost({ query, method, reconstruction, limit: 5 }, signal))).json();
  },
  async exportEvidence(id: string, format: 'md' | 'json', result: SearchResponse) {
    const body = {
      query: result.query,
      method: result.method,
      profile: result.reconstruction?.mode ?? 'raw',
      results: result.results.map(({ paragraph_id, score, comparison }) => ({ paragraph_id, score, comparison })),
    };
    const response = await request(`${documentPath(id)}/export/${format}`, jsonPost(body));
    await save(response, `paperlens-evidence.${format}`);
  },
  async exportTable(id: string, block: string, rows?: string[][]) {
    const url = `${documentPath(id)}/tables/${encodeURIComponent(block)}/csv`;
    await save(await request(url, jsonPost({ rows })), 'paperlens-table.csv');
  },
  pdf(id: string) {
    return `/api${documentPath(id)}/pdf`;
  },
  async checkPdf(url: string, signal: AbortSignal): Promise<boolean> {
    const response = await fetch(url, { method: 'HEAD', cache: 'no-store', signal });
    if (response.status === 409 && response.headers.get('X-PaperLens-PDF-State') === 'pending') return false;
    if (response.status !== 200) {
      throw Object.assign(new Error(`Checking the original PDF returned HTTP ${response.status}.`), { status: response.status });
    }
    const size = Number(response.headers.get('Content-Length'));
    if (response.headers.get('Content-Type')?.split(';')[0] !== 'application/pdf' || !Number.isSafeInteger(size) || size <= 0) {
      throw new Error('The preview did not receive a nonempty PDF. Reload the preview to try again.');
    }
    return true;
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
