import { useEffect, useState } from 'react';
import { ArrowUpRight } from 'lucide-react';
import { api, errorMessage } from './api.ts';
import type { Location, Paragraph } from './types.ts';

export function LinkedEvidence({ documentId, groupId, profile, passageId, count, onLocate }: {
  documentId: string;
  groupId: string;
  profile: string;
  passageId: string;
  count: number;
  onLocate: (sources: Location[], page: number) => void;
}) {
  const [open, setOpen] = useState(false);
  const [parts, setParts] = useState<Paragraph[]>();
  const [error, setError] = useState('');
  useEffect(() => {
    if (!open || parts) return;
    const controller = new AbortController();
    setError('');
    api.evidenceGroup(documentId, profile, groupId, controller.signal).then(group => {
      if (!controller.signal.aborted) setParts(group.parts);
    }).catch(failure => {
      if (!controller.signal.aborted) setError(errorMessage(failure));
    });
    return () => controller.abort();
  }, [open, parts, documentId, profile, groupId]);

  return <details className="original-fragments linked-passages" onToggle={event => setOpen(event.currentTarget.open)}>
    <summary>Read all {count} linked passages</summary>
    {open && !parts && !error && <p role="status">Opening source passages…</p>}
    {error && <p className="notice error" role="alert">{error}</p>}
    {parts?.map((part, i) => <section className="original-fragment" key={part.paragraph_id}>
      <b>{i + 1}/{parts.length} · {part.paragraph_id === passageId ? 'Ranked passage' : 'Additional context (unscored here)'}</b>
      <p>{part.text}</p>
      <div className="source-page-links">
        {[...new Set(part.sources.map(source => source.page_index))].map(pageIndex =>
          <button type="button" key={pageIndex} className="text-button" onClick={() => onLocate(part.sources, pageIndex)}>
            Page {pageIndex + 1} <ArrowUpRight size={12} />
          </button>)}
      </div>
    </section>)}
  </details>;
}
