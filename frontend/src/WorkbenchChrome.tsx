import { useRef, type KeyboardEvent, type PointerEvent } from 'react';
import { bounded } from './workspace.ts';

export function PaneHandle({ side, width, max, onResize }: {
  side: 'left' | 'right';
  width: number;
  max: number;
  onResize: (width: number) => void;
}) {
  const drag = useRef<{ pointer: number; start: number; width: number } | null>(null);
  const min = side === 'left' ? 184 : 304;
  const label = side === 'left' ? 'Resize library' : 'Resize research tools';

  function start(event: PointerEvent<HTMLDivElement>) {
    if (event.button !== 0) return;
    drag.current = { pointer: event.pointerId, start: event.clientX, width };
    event.currentTarget.setPointerCapture(event.pointerId);
    event.currentTarget.dataset.dragging = 'true';
    event.preventDefault();
  }

  function move(event: PointerEvent<HTMLDivElement>) {
    const active = drag.current;
    if (!active || event.pointerId !== active.pointer) return;
    const delta = event.clientX - active.start;
    onResize(bounded(active.width + (side === 'left' ? delta : -delta), min, max));
  }

  function stop(event: PointerEvent<HTMLDivElement>) {
    if (drag.current?.pointer !== event.pointerId) return;
    drag.current = null;
    delete event.currentTarget.dataset.dragging;
  }

  function keyboard(event: KeyboardEvent<HTMLDivElement>) {
    const direction = side === 'left' ? 1 : -1;
    const next = {
      ArrowLeft: width - 16 * direction,
      ArrowRight: width + 16 * direction,
      Home: min,
      End: max,
    }[event.key];
    if (next === undefined) return;
    event.preventDefault();
    onResize(bounded(next, min, max));
  }

  return <div className="pane-handle" role="separator" aria-orientation="vertical"
    aria-label={label} aria-valuemin={min} aria-valuemax={max} aria-valuenow={width} tabIndex={0}
    onPointerDown={start} onPointerMove={move} onPointerUp={stop} onPointerCancel={stop}
    onLostPointerCapture={stop} onKeyDown={keyboard} />;
}
