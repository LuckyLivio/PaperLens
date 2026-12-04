import { useCallback, useEffect, useRef, useState, type PointerEvent } from 'react';
import {
  AnnotationMode, getDocument, GlobalWorkerOptions, PDFDataRangeTransport,
  type PDFDocumentProxy, type RenderTask,
} from 'pdfjs-dist';
import workerUrl from 'pdfjs-dist/build/pdf.worker.min.mjs?url';
import { ChevronLeft, ChevronRight, FileText, Layers, LoaderCircle, Maximize, Minus, Plus, RefreshCw, RotateCw, Scan, Upload } from 'lucide-react';
import { api, errorMessage } from './api.ts';
import { rotatedRect } from './location.ts';
import type { DocumentBlock, DocumentSummary, Location, Rect } from './types.ts';

GlobalWorkerOptions.workerSrc = workerUrl;

type Props = {
  document?: DocumentSummary;
  page: number;
  onPage: (page: number) => void;
  highlights: Location[];
  blocks: DocumentBlock[];
  showBoxes: boolean;
  onToggleBoxes: () => void;
  onUpload: () => void;
  uploading: boolean;
  selectingRegion: boolean;
  onCancelSelection: () => void;
  onRegionSelected: (region: { page_index: number; bbox: Rect }) => void;
};

export function PdfViewer({ document, onUpload, uploading, ...viewer }: Props) {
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
  return <ActivePdf key={document.id} id={document.id} title={document.name} {...viewer} />;
}

type ActiveProps = Omit<Props, 'document' | 'onUpload' | 'uploading'> & {
  id: string;
  title: string;
};

const BOX_CATEGORIES = { text: 'Text', formula: 'Formulas', table: 'Tables', figure: 'Figures', other: 'Other' };
type BoxCategory = keyof typeof BOX_CATEGORIES;
const PDF_CHUNK_SIZE = 256 * 1024;
const MAX_PREVIEW_CHUNK = 1024 * 1024;

class PreviewTransport extends PDFDataRangeTransport {
  constructor(private id: string, size: number, initial: Uint8Array, private controller: AbortController,
    private reportFailure: (error: unknown) => void) {
    super(size, initial, true);
  }

  override requestDataRange(begin: number, end: number) {
    void this.readRange(begin, end).then(bytes => {
      if (!this.controller.signal.aborted) this.onDataRange(begin, bytes);
    }).catch(error => {
      if (!this.controller.signal.aborted) this.reportFailure(error);
    });
  }

  private async readRange(begin: number, end: number) {
    const bytes = new Uint8Array(end - begin);
    for (let offset = begin; offset < end; offset += MAX_PREVIEW_CHUNK) {
      const chunk = await api.previewData(this.id, offset, Math.min(MAX_PREVIEW_CHUNK, end - offset), this.controller.signal);
      if (!chunk || chunk.size !== this.length) throw new Error('The original PDF changed while it was being read. Reload the preview.');
      bytes.set(chunk.data, offset - begin);
    }
    return bytes;
  }

  override abort() {
    this.controller.abort();
  }
}

function boxCategory(type: string): BoxCategory {
  if (type === 'formula' || type === 'equation') return 'formula';
  if (type === 'image' || type === 'chart') return 'figure';
  if (type === 'table') return 'table';
  if (type.includes('text') || type === 'heading' || type === 'list') return 'text';
  return 'other';
}

function boxStyle([left, top, right, bottom]: Rect) {
  return { left: `${left * 100}%`, top: `${top * 100}%`, width: `${(right - left) * 100}%`, height: `${(bottom - top) * 100}%` };
}

function pdfStatus(reason: unknown) {
  return reason && typeof reason === 'object' && 'status' in reason ? reason.status : undefined;
}

function pdfErrorMessage(reason: unknown) {
  switch (pdfStatus(reason)) {
    case 204: return 'The local preview data response was empty. Reload the PDF to try again.';
    case 404: return 'The original PDF is missing from the local library. Restore the original file, then reload the preview.';
    case 503: return 'The local service cannot read the original PDF right now. Reload the preview to try again.';
    default: return errorMessage(reason);
  }
}

function ActivePdf({ id, title, page, onPage, highlights, blocks, showBoxes, onToggleBoxes,
  selectingRegion, onCancelSelection, onRegionSelected }: ActiveProps) {
  const [pdf, setPdf] = useState<PDFDocumentProxy>();
  const [zoom, setZoom] = useState(1);
  const [fit, setFit] = useState<'width' | 'page'>('width');
  const [rotation, setRotation] = useState(0);
  const [pageInput, setPageInput] = useState(String(page + 1));
  const [view, setView] = useState({width: 700, height: 780});
  const [dimensions, setDimensions] = useState<{ width: number; height: number }>();
  const [drawnPage, setDrawnPage] = useState<number>();
  const [drawnRotation, setDrawnRotation] = useState(0);
  const [draft, setDraft] = useState<Rect>();
  const [request, setRequest] = useState(0);
  const [waiting, setWaiting] = useState(false);
  const [busy, setBusy] = useState(true);
  const [error, setError] = useState('');
  const scrollerRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const firstHighlight = useRef<HTMLDivElement>(null);
  const selectionStart = useRef<{x: number; y: number; pointer: number} | null>(null);

  const reload = () => {
    setPdf(undefined);
    setDimensions(undefined);
    setDrawnPage(undefined);
    setWaiting(false);
    setBusy(true);
    setError('');
    setRequest(value => value + 1);
  };

  const handlePdfError = useCallback((reason: unknown) => {
    setBusy(false);
    setError(pdfErrorMessage(reason));
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    let source: ReturnType<typeof getDocument> | undefined;
    let timer: number | undefined;
    function close() {
      controller.abort();
      window.clearTimeout(timer);
      const task = source;
      source = undefined;
      void task?.destroy().catch(() => undefined);
    }
    function fail(reason: unknown) {
      if (controller.signal.aborted) return;
      setWaiting(false);
      setPdf(undefined);
      handlePdfError(reason);
      close();
    }
    const load = async () => {
      const initial = await api.previewData(id, 0, PDF_CHUNK_SIZE, controller.signal);
      if (controller.signal.aborted) return;
      if (!initial) {
        setWaiting(true);
        setBusy(false);
        timer = window.setTimeout(open, 1500);
        return;
      }
      if (String.fromCharCode(...initial.data.subarray(0, 5)) !== '%PDF-') {
        throw new Error('The original file does not start with a PDF header.');
      }
      setWaiting(false);
      setBusy(true);
      const payload = initial.size === initial.data.length ? { data: initial.data } : {
        range: new PreviewTransport(id, initial.size, initial.data, controller, fail),
        disableAutoFetch: true,
        disableStream: true,
        rangeChunkSize: PDF_CHUNK_SIZE,
      };
      source = getDocument({
        ...payload,
        enableXfa: false,
        useWasm: false,
        cMapUrl: '/pdf-assets/cmaps/',
        standardFontDataUrl: '/pdf-assets/standard_fonts/',
        iccUrl: '/pdf-assets/iccs/',
      });
      const result = await source.promise;
      if (!controller.signal.aborted) setPdf(result);
    };
    function open() {
      void load().catch(fail);
    }
    open();
    return close;
  }, [id, request, handlePdfError]);

  useEffect(() => {
    const scroller = scrollerRef.current;
    if (!scroller) return;
    let timer = 0;
    const observer = new ResizeObserver(entries => {
      const {width, height} = entries[0].contentRect;
      if (width < 20 || height < 20) return;
      window.clearTimeout(timer);
      timer = window.setTimeout(() => setView({width, height}), 60);
    });
    observer.observe(scroller);
    return () => { observer.disconnect(); window.clearTimeout(timer); };
  }, []);

  useEffect(() => {
    setPageInput(String(page + 1));
    selectionStart.current = null;
    setDraft(undefined);
    scrollerRef.current?.scrollTo(0, 0);
  }, [page]);

  useEffect(() => {
    if (!selectingRegion) {
      selectionStart.current = null;
      setDraft(undefined);
      return;
    }
    const cancel = (event: KeyboardEvent) => {
      if (event.key === 'Escape') onCancelSelection();
    };
    window.addEventListener('keydown', cancel);
    return () => window.removeEventListener('keydown', cancel);
  }, [selectingRegion, onCancelSelection]);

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
      const fitWidth = Math.min(1160, Math.max(100, view.width - 44)) / base.width;
      const fitHeight = Math.max(100, view.height - 27) / base.height;
      const scale = (fit === 'page' ? Math.min(fitWidth, fitHeight) : fitWidth) * zoom;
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
      setDrawnPage(page);
      setDrawnRotation(rotation);
      setBusy(false);
    };
    render().catch(reason => {
      if (current) handlePdfError(reason);
    });
    return () => {
      current = false;
      task?.cancel();
    };
  }, [pdf, page, zoom, rotation, view.width, view.height, fit, handlePdfError]);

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
  const detectedBoxes = showBoxes ? blocks.filter(block => block.location.page_index === page).flatMap(block => {
    const rect = rotatedRect(block.location, rotation);
    return rect ? [{ id: block.block_id, rect, category: boxCategory(block.type) }] : [];
  }) : [];
  const overlayReady = dimensions && !busy && !error && drawnPage === page && drawnRotation === rotation;

  function pointerPoint(event: PointerEvent<HTMLDivElement>) {
    const paper = event.currentTarget.getBoundingClientRect();
    return {x: Math.min(1, Math.max(0, (event.clientX - paper.left) / paper.width)),
      y: Math.min(1, Math.max(0, (event.clientY - paper.top) / paper.height))};
  }

  function pointerBounds(event: PointerEvent<HTMLDivElement>): Rect | undefined {
    const start = selectionStart.current;
    if (!start || start.pointer !== event.pointerId) return undefined;
    const end = pointerPoint(event);
    return [Math.min(start.x, end.x), Math.min(start.y, end.y), Math.max(start.x, end.x), Math.max(start.y, end.y)];
  }

  function finishSelection(event: PointerEvent<HTMLDivElement>) {
    const bbox = pointerBounds(event);
    selectionStart.current = null;
    setDraft(undefined);
    if (!bbox || !dimensions || (bbox[2] - bbox[0]) * dimensions.width < 6 || (bbox[3] - bbox[1]) * dimensions.height < 6) return;
    const original = rotatedRect({
      block_id: 'annotation-region',
      page_index: page,
      bbox,
      coordinate_space: 'pdf-rotated-normalized-top-left',
    }, -rotation);
    if (original) onRegionSelected({page_index: page, bbox: original});
  }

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
          <button className="icon-button" title="Fit width" aria-label="Fit width" onClick={() => {setFit('width');setZoom(1);}}><Maximize size={15} /></button>
          <button className="icon-button" title="Fit page" aria-label="Fit page" onClick={() => {setFit('page');setZoom(1);}}><Scan size={15} /></button>
          <button className="icon-button" title="Rotate clockwise" aria-label="Rotate clockwise" onClick={() => setRotation(value => (value + 90) % 360)}><RotateCw size={15} /></button>
          <button className="icon-button" title="Show detected boxes" aria-label="Show detected boxes" aria-pressed={showBoxes}
            onClick={onToggleBoxes} disabled={!blocks.length}><Layers size={16} /></button>
        </div>
      </div>
      {showBoxes && <div className="box-legend" aria-label="Detected box legend">
        <span>{detectedBoxes.length} on this page</span>
        {Object.entries(BOX_CATEGORIES).filter(([category]) => detectedBoxes.some(box => box.category === category))
          .map(([category, label]) => <span key={category} data-category={category}><i /> {label}</span>)}
      </div>}
      {selectingRegion && <div className="selection-instructions" role="status">
        <span>Drag a rectangle over the source passage.</span><button className="button compact" onClick={onCancelSelection}>Cancel selection</button>
      </div>}
      <div className="pdf-scroll" ref={scrollerRef} aria-busy={busy}>
        {error && <div className="notice error" role="alert">{error}
          <button className="button compact" onClick={reload}><RefreshCw size={13} /> Reload PDF</button>
        </div>}
        {waiting && <div className="notice" role="status">Saving the original PDF. Preview is available as soon as the file is saved.
          <button className="button compact" onClick={reload}><RefreshCw size={13} /> Reload PDF</button>
        </div>}
        {busy && <div className="render-status" role="status"><LoaderCircle size={15} className="spinner" />
          {pdf ? 'Rendering page' : 'Checking original PDF'}</div>}
        <div className={`pdf-page${selectingRegion && overlayReady ? ' selecting-region' : ''}`} data-testid="pdf-page"
          data-page={page + 1} style={dimensions}
          onPointerDown={event => {
            if (!selectingRegion || !overlayReady || event.button !== 0) return;
            selectionStart.current = {...pointerPoint(event), pointer: event.pointerId};
            event.currentTarget.setPointerCapture(event.pointerId);
          }}
          onPointerMove={event => { if (selectingRegion && selectionStart.current) setDraft(pointerBounds(event)); }}
          onPointerUp={finishSelection}
          onPointerCancel={() => { selectionStart.current = null; setDraft(undefined); }}>
          <canvas aria-label={`PDF page ${page + 1}`} ref={canvasRef} />
          {overlayReady && detectedBoxes.map(({id: blockId, rect, category}) =>
            <div key={blockId} className="pdf-detected-box" data-testid="pdf-detected-box" data-block-id={blockId}
              data-category={category} style={boxStyle(rect)} aria-hidden="true" />)}
          {overlayReady && boxes.map(({id: blockId, rect}, index) =>
            <div key={`${blockId}:${rect.join(',')}`} ref={index === 0 ? firstHighlight : undefined} className="pdf-highlight" data-testid="pdf-highlight"
              data-block-id={blockId} style={boxStyle(rect)} />)}
          {selectingRegion && draft && <div className="pdf-region-draft" style={boxStyle(draft)} />}
        </div>
        {!busy && locationsOnPage.length > 0 && !boxes.length && (
          <p className="page-note">Source located on this page. A bounding box is unavailable.</p>
        )}
      </div>
    </div>
  );
}
