import { useEffect, useRef, useState } from 'react';
import {
  AnnotationMode, getDocument, GlobalWorkerOptions,
  type PDFDocumentProxy, type RenderTask,
} from 'pdfjs-dist';
import workerUrl from 'pdfjs-dist/build/pdf.worker.min.mjs?url';
import { ChevronLeft, ChevronRight, FileText, LoaderCircle, Maximize, Minus, Plus, RotateCw, Upload } from 'lucide-react';
import { api, errorMessage } from './api.ts';
import { rotatedRect } from './location.ts';
import type { DocumentSummary, Location } from './types.ts';

GlobalWorkerOptions.workerSrc = workerUrl;

type Props = {
  document?: DocumentSummary;
  page: number;
  onPage: (page: number) => void;
  highlights: Location[];
  onUpload: () => void;
  uploading: boolean;
};

export function PdfViewer({ document, page, onPage, highlights, onUpload, uploading }: Props) {
  if (!document) {
    return (
      <div className="viewer-area viewer-empty">
        <div className="empty-center">
          <div className="paper-icon"><FileText size={34} strokeWidth={1.35} /></div>
          <h2>Open a paper</h2>
          <p>Import an English-language PDF to read the original and find evidence in its text.</p>
          <button className="button primary" onClick={onUpload} disabled={uploading}>
            <Upload size={16} /> {uploading ? 'Importing…' : 'Import PDF'}
          </button>
        </div>
      </div>
    );
  }
  return <ActivePdf key={document.id} id={document.id} title={document.name} page={page} onPage={onPage} highlights={highlights} />;
}

type ActiveProps = {
  id: string;
  title: string;
  page: number;
  onPage: (page: number) => void;
  highlights: Location[];
};

function ActivePdf({ id, title, page, onPage, highlights }: ActiveProps) {
  const [pdf, setPdf] = useState<PDFDocumentProxy>();
  const [zoom, setZoom] = useState(1);
  const [rotation, setRotation] = useState(0);
  const [pageInput, setPageInput] = useState(String(page + 1));
  const [viewWidth, setViewWidth] = useState(700);
  const [dimensions, setDimensions] = useState<{ width: number; height: number }>();
  const [busy, setBusy] = useState(true);
  const [error, setError] = useState('');
  const scrollerRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const firstHighlight = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const source = getDocument({
      url: api.pdf(id),
      enableXfa: false,
      useWasm: false,
      cMapUrl: '/pdf-assets/cmaps/',
      standardFontDataUrl: '/pdf-assets/standard_fonts/',
      iccUrl: '/pdf-assets/iccs/',
    });
    let current = true;
    source.promise.then(result => {
      if (current) setPdf(result);
    }).catch(reason => {
      if (current) {
        setBusy(false);
        setError(errorMessage(reason));
      }
    });
    return () => {
      current = false;
      void source.destroy().catch(() => undefined);
    };
  }, [id]);

  useEffect(() => {
    const scroller = scrollerRef.current;
    if (!scroller) return;
    const observer = new ResizeObserver(entries => {
      setViewWidth(entries[0].contentRect.width);
    });
    observer.observe(scroller);
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    setPageInput(String(page + 1));
    scrollerRef.current?.scrollTo(0, 0);
  }, [page]);

  useEffect(() => {
    if (!pdf || !canvasRef.current) return;
    setBusy(true);
    setError('');
    let current = true;
    let task: RenderTask | undefined;
    const visibleCanvas = canvasRef.current;
    const render = async () => {
      const sourcePage = await pdf.getPage(Math.min(page + 1, pdf.numPages));
      if (!current) return;
      const activeRotation = (sourcePage.rotate + rotation) % 360;
      const base = sourcePage.getViewport({ scale: 1, rotation: activeRotation });
      const scale = Math.min(940, Math.max(100, viewWidth - 56)) * zoom / base.width;
      const viewport = sourcePage.getViewport({ scale, rotation: activeRotation });
      const ratio = Math.min(window.devicePixelRatio || 1, 2, Math.sqrt(8_000_000 / (viewport.width * viewport.height)));
      const buffer = window.document.createElement('canvas');
      buffer.width = Math.ceil(viewport.width * ratio);
      buffer.height = Math.ceil(viewport.height * ratio);
      task = sourcePage.render({
        canvas: buffer,
        viewport,
        annotationMode: AnnotationMode.DISABLE,
        transform: ratio === 1 ? undefined : [ratio, 0, 0, ratio, 0, 0],
      });
      await task.promise;
      if (!current) return;
      visibleCanvas.width = buffer.width;
      visibleCanvas.height = buffer.height;
      visibleCanvas.getContext('2d')?.drawImage(buffer, 0, 0);
      setDimensions({ width: viewport.width, height: viewport.height });
      setBusy(false);
    };
    render().catch(reason => {
      if (current) {
        setError(errorMessage(reason));
        setBusy(false);
      }
    });
    return () => {
      current = false;
      task?.cancel();
    };
  }, [pdf, page, zoom, rotation, viewWidth]);

  function updatePage() {
    const next = Number(pageInput);
    if (pdf && Number.isInteger(next) && next >= 1 && next <= pdf.numPages) {
      onPage(next - 1);
    } else {
      setPageInput(String(page + 1));
    }
  }

  const locationsOnPage = highlights.filter(location => location.page_index === page);
  const boxes = locationsOnPage.flatMap(location => {
    const rect = rotatedRect(location, rotation);
    return rect ? [{ id: location.block_id, rect }] : [];
  });
  useEffect(() => {
    if (!busy && firstHighlight.current) {
      firstHighlight.current.scrollIntoView({ block: 'center', inline: 'nearest' });
    }
  }, [busy, highlights, page, dimensions, rotation]);

  return (
    <div className="viewer-area">
      <div className="viewer-toolbar">
        <div className="viewer-document"><FileText size={17} /><span title={title}>{title}</span></div>
        <div className="viewer-controls">
          <button className="icon-button" title="Previous page" aria-label="Previous page" onClick={() => onPage(page - 1)} disabled={page <= 0}><ChevronLeft size={17} /></button>
          <form className="page-control" onSubmit={event => { event.preventDefault(); updatePage(); }}>
            <input aria-label="Page number" inputMode="numeric" value={pageInput} onChange={event => setPageInput(event.target.value)} onBlur={updatePage} disabled={!pdf} />
            <span>/ {pdf?.numPages ?? '–'}</span>
          </form>
          <button className="icon-button" title="Next page" aria-label="Next page" onClick={() => onPage(page + 1)} disabled={!pdf || page + 1 >= pdf.numPages}><ChevronRight size={17} /></button>
        </div>
        <div className="viewer-controls zoom-controls">
          <button className="icon-button" title="Zoom out" aria-label="Zoom out" onClick={() => setZoom(value => Math.max(0.5, value - 0.15))} disabled={zoom <= 0.5}><Minus size={17} /></button>
          <output className="zoom-value" aria-label="Zoom level">{Math.round(zoom * 100)}%</output>
          <button className="icon-button" title="Zoom in" aria-label="Zoom in" onClick={() => setZoom(value => Math.min(2.5, value + 0.15))} disabled={zoom >= 2.5}><Plus size={17} /></button>
          <button className="icon-button" title="Fit width" aria-label="Fit width" onClick={() => setZoom(1)}><Maximize size={15} /></button>
          <button className="icon-button" title="Rotate clockwise" aria-label="Rotate clockwise" onClick={() => setRotation(value => (value + 90) % 360)}><RotateCw size={15} /></button>
        </div>
      </div>
      <div className="pdf-scroll" ref={scrollerRef} aria-busy={busy}>
        {error && <div className="notice error" role="alert">{error}</div>}
        {busy && <div className="render-status" role="status"><LoaderCircle size={15} className="spinner" /> Rendering page</div>}
        <div className="pdf-page" data-testid="pdf-page" data-page={page + 1} style={dimensions}>
          <canvas aria-label={`PDF page ${page + 1}`} ref={canvasRef} />
          {!busy && !error && dimensions && boxes.map(({ id: blockId, rect }, index) => {
            const [left, top, right, bottom] = rect;
            return <div key={blockId} ref={index === 0 ? firstHighlight : undefined} className="pdf-highlight" data-testid="pdf-highlight" data-block-id={blockId}
              style={{ left: `${left * 100}%`, top: `${top * 100}%`, width: `${(right - left) * 100}%`, height: `${(bottom - top) * 100}%` }} />;
          })}
        </div>
        {!busy && locationsOnPage.length > 0 && !boxes.length && (
          <p className="page-note">Source located on this page. A bounding box is unavailable.</p>
        )}
      </div>
    </div>
  );
}
