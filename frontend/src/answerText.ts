import type { AnswerItem } from './types.ts';

// The Python service counts Unicode code points; JS slice indexes UTF-16.
export function quoteRange(text: string, item: Pick<AnswerItem, 'start' | 'end' | 'quote'>) {
  if (!Number.isInteger(item.start) || !Number.isInteger(item.end) ||
      item.start < 0 || item.end <= item.start || !item.quote) return null;
  const points = Array.from(text);
  if (item.end > points.length || points.slice(item.start, item.end).join('') !== item.quote) return null;
  const start = points.slice(0, item.start).join('').length;
  return {start, end: start + item.quote.length};
}
