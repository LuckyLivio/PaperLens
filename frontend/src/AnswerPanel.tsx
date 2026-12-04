import { ArrowUpRight } from 'lucide-react';
import { Fragment } from 'react';
import { quoteRange } from './answerText.ts';
import type { AnswerItem, Evidence, Location, PassageAnswer } from './types.ts';

export function MarkedPassage({ text, items }: { text: string; items: AnswerItem[] }) {
  const ranges = items.flatMap(item => {
    const range = quoteRange(text, item);
    return range ? [range] : [];
  }).sort((a, b) => a.start - b.start);
  const parts = [];
  let cursor = 0;
  for (const range of ranges) {
    if (range.end <= cursor) continue;
    const start = Math.max(cursor, range.start);
    parts.push(<Fragment key={start}>{text.slice(cursor, start)}<mark>{text.slice(start, range.end)}</mark></Fragment>);
    cursor = range.end;
  }
  return <>{parts}{text.slice(cursor)}</>;
}

interface AnswerProps {
  answer?: PassageAnswer;
  passages: Evidence[];
  documentName: string;
  onLocate: (sources: Location[], paragraphId: string, pageIndex: number) => void;
}

export function AnswerPanel({ answer, passages, documentName, onLocate }: AnswerProps) {
  const items = answer?.items ?? [];
  const cited = items.map(item => passages[item.rank - 1]);
  const supported = answer?.status === 'extracts' && items.length > 0 && items.every((item, i) =>
    cited[i]?.paragraph_id === item.paragraph_id && item.text.trim() && item.sources.length &&
    quoteRange(cited[i].text, item));
  if (!supported) return <section className="answer-panel" data-testid="key-answer" data-status="insufficient" aria-label="Key answer">
    <h2>Key answer</h2>
    <p className="answer-unavailable" lang="zh-CN">找到相关段落，尚不能据此完整回答。</p>
    {answer?.reason === 'extraction_error' && <p className="answer-unavailable">Answer extraction failed. You can read the ranked passages below or retry your search.</p>}
  </section>;

  // Each excerpt retains its owning result and source blocks. Components quoted
  // from the same sentence can share a single citation and context expander.
  const excerpts: { item: AnswerItem; passage: Evidence }[] = [];
  const indices = items.map((item, i) => {
    const existing = excerpts.findIndex(entry => entry.item.paragraph_id === item.paragraph_id
      && entry.item.start === item.start && entry.item.end === item.end);
    if (existing >= 0) return existing;
    excerpts.push({item, passage: cited[i]});
    return excerpts.length - 1;
  });
  const quoteInAnswer = items.length === 1 && items[0].text === items[0].quote;
  const List = items.length === 1 ? 'div' : 'ol';
  const Row = items.length === 1 ? 'div' : 'li';
  return <section className="answer-panel" data-testid="key-answer" data-status="extracts" aria-label="Key answer">
    <div className="answer-heading"><h2>Key answer</h2><small>{quoteInAnswer ? 'Original excerpt' : 'Extracted from the paper'}</small></div>
    <List className="answer-list">
      {items.map((item, i) => <Row key={i} data-testid="answer-item" data-rank={item.rank}
        data-paragraph-id={item.paragraph_id} data-source-index={indices[i] + 1}>
        <span className="answer-text" data-testid={quoteInAnswer ? 'answer-quote' : undefined}>{item.text}</span>
        {excerpts.length > 1 && <sup className="answer-citation">[{indices[i] + 1}]</sup>}
      </Row>)}
    </List>
    {excerpts.map(({item, passage}, i) => {
      const pages = [...new Set(item.sources.map(source => source.page_index))];
      return <div className="answer-reference" key={i} data-source-index={i + 1}>
        {!quoteInAnswer && <><div className="answer-reference-label">{excerpts.length > 1 && `[${i + 1}] `}Original excerpt</div>
          <blockquote data-testid="answer-quote">{item.quote}</blockquote></>}
        <div className="answer-source-row">
          <span title={documentName}>{documentName}</span>
          {pages.map(page => <button key={page} type="button" className="text-button answer-source"
            title={`Open source PDF block on page ${page + 1}`}
            data-testid="answer-source" data-page={page + 1} data-rank={item.rank} data-paragraph-id={item.paragraph_id}
            data-block-ids={item.sources.filter(source => source.page_index === page).map(source => source.block_id).join(',')}
            onClick={() => onLocate(item.sources, item.paragraph_id, page)}>
            p. {page + 1} <ArrowUpRight size={13} aria-hidden="true" />
          </button>)}
        </div>
        <details className="answer-context" data-testid="answer-context">
          <summary>Full context <span>{item.section_path.at(-1) || 'Paper text'} · #{item.rank}</span></summary>
          <p><MarkedPassage text={passage.text} items={[item]} /></p>
        </details>
      </div>;
    })}
  </section>;
}
