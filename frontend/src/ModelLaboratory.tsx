import { useEffect, useState } from 'react';
import './modelLaboratory.css';

type Interval = [number, number];
type Tensor = { name: string; shape: number[]; parameters: number };
type Checkpoint = {
  id: string;
  file: string;
  sha256: string;
  embedding_revision: string;
  verified_parameters: number | null;
  recorded_parameters: number;
  verification: 'verified' | 'unavailable' | 'failed';
  tensors: Tensor[];
};
type Epoch = { epoch: number; loss: number; validation_mrr: number; seconds: number };
type Run = {
  id: string;
  group: string;
  seed: number;
  device: string;
  papers: number;
  triplets: number;
  best_epoch: number;
  epoch_seconds: number;
  epochs: Epoch[];
  dropout: number;
  alpha: number;
  first_step: { gradient_l2: number; output_update_l2: number };
};
type Training = {
  optimizer: string;
  device_name: string;
  config: {
    lr: number; weight_decay: number; batch_size: number;
    max_epochs: number; temperature: number; patience: number;
  };
  runs: Run[];
  sampling: { gold_pairs: number; negative_pairs: number; uniform_triplets: number };
};
type DataSplit = {
  name: string; papers: number; questions: number; paragraphs: number; gold_pairs: number; unanswerable: number;
};
type Qasper = {
  splits: DataSplit[];
  previous_test_papers_excluded: number;
  holdout_papers: number;
  holdout_questions: number;
  rows: { id: string; label: string; mrr: number; recall1: number; recall5: number }[];
  replicates: number;
  contrasts: {
    id: string; label: string; delta_mrr: number; relative_mrr_pct: number;
    paired_question_ci95: Interval; paired_paper_ci95: Interval;
  }[];
  seeds: { group: string; mean: number; sample_std: number; results: { seed: number; mrr: number }[] }[];
  ablations: { label: string; with_mrr: number; control_mrr: number; delta: number }[];
};
type Pdf = {
  papers: number;
  questions: number;
  unmapped_questions: number;
  prior_v2_papers: number;
  prior_v1_papers: number;
  default_method: string;
  alpha: number;
  coverage: { gold_count: number; raw_single_candidate: number; rebuilt_single_candidate: number };
  rows: { id: string; label: string; mrr: number; hit1: number; recall30: number }[];
  contrasts: { id: string; mrr_delta: number; ci95: Interval; replicates: number }[];
  examples: { id: string; paper_id: string; question: string; ranks: Record<string, number | null> }[];
};
type Application = {
  hybrid: { papers: number; questions: number; mrr: Record<string, number>;
    contrasts: { right: string; mrr_delta: number; ci95: Interval }[] };
  assembly: { papers: number; questions: number; old_complete_1: number; new_complete_1: number;
    old_coverage_1: number; new_coverage_1: number };
};
type Lab = { checkpoints: Checkpoint[]; training: Training; qasper: Qasper; pdf: Pdf;
  application: Application; sources: Record<string, string[]> };
type Props = { onOpenDemo?: () => void };

const pipeline = [
  { title: 'MinerU', role: 'Open-source parser', description: 'Read the PDF and locate text, formulas and tables.' },
  { title: 'Reconstruction', role: 'Custom processing', description: 'Join related fragments and keep their source boxes.' },
  { title: 'Qwen Embedding', role: 'Frozen encoder', description: 'Encode the question and candidate passages locally.' },
  { title: 'PaperRank V2-B', role: 'Custom trained network', description: 'Learn a bounded correction to the cosine ordering.' },
  { title: 'Hybrid retrieval', role: 'System integration', description: 'Fuse BM25 and PaperRank ranks. Optionally assemble linked evidence before joint scoring.' },
  { title: 'Qwen3-Reranker', role: 'Frozen cross-encoder', description: 'Score each question and excerpt together. Click results to highlight their source regions.' },
];
const groupLabel = (group: string) => group === 'uniform' ? 'Uniform negatives' : 'Hard negatives';
const integer = (n: number) => n.toLocaleString('en-US');
const metric = (n: number) => n.toFixed(4);
const signed = (n: number) => `${n >= 0 ? '+' : '−'}${Math.abs(n).toFixed(4)}`;
const ci = ([low, high]: Interval) => `[${signed(low)}, ${signed(high)}]`;
const crossesZero = ([low, high]: Interval) => low <= 0 && high >= 0;

function Architecture({ checkpoint }: { checkpoint: Checkpoint }) {
  const size = (name: string) => checkpoint.tensors.find(value => value.name === name)?.shape;
  const projection = size('projection.weight');
  const first = size('hidden.0.weight');
  const second = size('hidden.3.weight');
  const output = size('output.weight');
  return <>
    <h3>Frozen Qwen, trainable residual</h3>
    <p className="lab-equation"><var>s</var> = cosine(<var>q</var>, <var>p</var>) + α tanh(<var>f</var>(<var>x</var>))</p>
    {projection && first && second && output ? <>
      <div className="lab-dimensions">
        <div><b>{projection[1]} → {projection[0]}</b><span>One projection shared by question and passage</span></div>
        <div><b>{2 * projection[0]} + {first[1] - 2 * projection[0]} → {first[1]}</b><span>Elementwise product, absolute difference and scalar features</span></div>
        <div><b>{first[1]} → {first[0]} → {second[0]} → {output[0]}</b><span>Two GELU and dropout layers, then a scalar output</span></div>
      </div>
      <p>The projected vectors are scaled by √{projection[1]} before interaction. Scalar normalization uses training statistics. The zero-initialized output preserves the cosine ordering at initialization.</p>
      <details className="lab-details">
        <summary>Checkpoint tensors and exact shapes</summary>
        <div className="lab-table-wrap">
          <table>
            <thead><tr><th scope="col">Trainable tensor</th><th scope="col">Shape</th><th scope="col">Parameters</th></tr></thead>
            <tbody>{checkpoint.tensors.map(tensor => <tr key={tensor.name}>
              <th scope="row"><code>{tensor.name}</code></th>
              <td>{tensor.shape.join(' × ')}</td><td>{integer(tensor.parameters)}</td>
            </tr>)}</tbody>
          </table>
        </div>
      </details>
    </> : <p>Exact tensor shapes are shown when the local checkpoint can be verified.</p>}
    <details className="lab-details">
      <summary>Seven inputs alongside the vector interaction</summary>
      <p>Qwen cosine, normalized BM25, query-token coverage, lexical Jaccard, Qwen rank fraction, gap to the top Qwen score, and IDF-weighted query-token coverage.</p>
    </details>
  </>;
}

function EpochChart({ run, field, label }: { run: Run; field: 'loss' | 'validation_mrr'; label: string }) {
  const epochs = run.epochs;
  const values = epochs.map(epoch => epoch[field]);
  const min = Math.min(...values);
  const max = Math.max(...values);
  const pad = (max - min) * 0.1 || 0.01;
  const lower = min - pad;
  const upper = max + pad;
  const x = (index: number) => 54 + 291 * index / Math.max(epochs.length - 1, 1);
  const y = (value: number) => 120 - 99 * (value - lower) / (upper - lower);
  const guides = [max, (max + min) / 2, min];
  return <figure className="lab-curve">
    <figcaption>{label}</figcaption>
    <svg viewBox="0 0 360 150" role="img" aria-label={`${label} across ${epochs.length} recorded epochs for seed ${run.seed}`}>
      {guides.map((guide, index) => <g key={index}>
        <line x1="53" x2="345" y1={y(guide)} y2={y(guide)} className="lab-gridline" />
        <text x="46" y={y(guide) + 4} textAnchor="end">{metric(guide)}</text>
      </g>)}
      <polyline points={values.map((value, index) => `${x(index)},${y(value)}`).join(' ')} className="lab-trace" />
      {epochs.map((row, index) => <circle key={row.epoch}
        className={row.epoch === run.best_epoch ? 'lab-chart-best' : 'lab-chart-mark'}
        r={row.epoch === run.best_epoch ? 5 : 3} cx={x(index)} cy={y(row[field])}>
        <title>{`Epoch ${row.epoch}, ${metric(row[field])}, ${row.seconds.toFixed(3)} s`}</title>
      </circle>)}
      <text x="54" y="140">Epoch {epochs[0].epoch}</text>
      {epochs.length > 1 && <text x="345" y="140" textAnchor="end">Epoch {epochs.at(-1)?.epoch}</text>}
    </svg>
  </figure>;
}

function TrainingPanel({ training, run, chooseRun }: { training: Training; run: Run; chooseRun: (id: string) => void }) {
  const config = training.config;
  return <>
    <div className="lab-section-head">
      <div><h2>Training</h2><p>Recorded optimization and validation epochs</p></div>
      <div className="lab-run-picker">
        <label htmlFor="lab-training-run">Training run</label>
        <select id="lab-training-run" value={run.id} onChange={event => chooseRun(event.target.value)}>
          {training.runs.map(item => <option key={item.id} value={item.id}>{groupLabel(item.group)} · seed {item.seed}</option>)}
        </select>
      </div>
    </div>
    <div className="lab-card">
      <div className="lab-run-details">
        <div><span>Device</span><b>{run.device === 'cuda' ? `CUDA · ${training.device_name}` : run.device}</b></div>
        <div><span>Training sample</span><b>{integer(run.papers)} papers · {integer(run.triplets)} triplets</b></div>
        <div><span>Best epoch</span><b>{run.best_epoch} / {run.epochs.length}</b></div>
        <div><span>Recorded epoch wall time</span><b>{run.epoch_seconds.toFixed(2)} s</b></div>
      </div>
      {training.sampling && <p>Each positive comes from the combined annotator evidence for its question. Negatives come from the same paper.
        Gold and near-duplicate evidence is excluded from negatives; partial overlaps receive less weight.
        The uniform run used {integer(training.sampling.gold_pairs)} positive pairs, {integer(training.sampling.negative_pairs)} distinct
        sampled negative pairs and {integer(training.sampling.uniform_triplets)} triplets.
        The hard-negative comparison also sampled high-ranked lexical, semantic and same-section candidates.</p>}
      <p>The checkpoint for each run is the epoch with the highest validation MRR. Final comparisons use frozen test papers.</p>
      <div className="lab-charts">
        <EpochChart run={run} field="loss" label="Weighted pairwise loss" />
        <EpochChart run={run} field="validation_mrr" label="Validation MRR" />
      </div>
      <p className="lab-muted">Each epoch includes optimization and validation. The outlined point marks the checkpoint chosen by validation MRR.</p>
      <details className="lab-details">
        <summary>Epoch values and optimizer settings</summary>
        <div className="lab-table-wrap">
          <table><thead><tr><th scope="col">Epoch</th><th scope="col">Loss</th><th scope="col">Validation MRR</th><th scope="col">Seconds</th></tr></thead>
            <tbody>{run.epochs.map(row => <tr key={row.epoch} className={row.epoch === run.best_epoch ? 'lab-row-focus' : ''}>
              <th scope="row">{row.epoch}</th><td>{metric(row.loss)}</td><td>{metric(row.validation_mrr)}</td>
              <td>{row.seconds.toFixed(3)}</td>
            </tr>)}</tbody>
          </table>
        </div>
        <p>{training.optimizer} · learning rate {config.lr} · weight decay {config.weight_decay} · batch {config.batch_size}
          {' · '}at most {config.max_epochs} epochs · patience {config.patience} · dropout {run.dropout} · residual α {run.alpha}</p>
        <p>First step gradient L2 {run.first_step.gradient_l2.toFixed(5)} · output weight change L2 {run.first_step.output_update_l2.toFixed(5)}</p>
      </details>
    </div>
  </>;
}

function QasperPanel({ data }: { data: Qasper }) {
  return <>
    <div className="lab-section-head">
      <div><h2>QASPER evaluation</h2><p>{integer(data.holdout_papers)} previously unused test papers · {integer(data.holdout_questions)} questions</p></div>
      <span className="lab-chip">Phase 07 · Structured text</span>
    </div>
    <div className="lab-card">
      <h3>Paper-level splits</h3>
      <p>The official splits stay separate. Counts refer to retained papers. The holdout excludes all {integer(data.previous_test_papers_excluded)} Phase 06 test papers. Model selection used validation data before holdout scoring.</p>
      <div className="lab-table-wrap">
        <table><thead><tr><th scope="col">Split</th><th scope="col">Papers</th><th scope="col">Questions</th>
          <th scope="col">Passages</th><th scope="col">Evidence pairs</th><th scope="col">Unanswerable excluded</th></tr></thead>
          <tbody>{data.splits.map(row => <tr key={row.name}>
            <th scope="row">{row.name}</th><td>{integer(row.papers)}</td><td>{integer(row.questions)}</td>
            <td>{integer(row.paragraphs)}</td><td>{integer(row.gold_pairs)}</td><td>{integer(row.unanswerable)}</td>
          </tr>)}</tbody>
        </table>
      </div>
    </div>
    <div className="lab-pair">
      <div className="lab-card">
        <h3>Independent holdout results</h3>
        <div className="lab-table-wrap">
          <table><thead><tr><th scope="col">Method</th><th scope="col">MRR</th><th scope="col">Recall@1</th><th scope="col">Recall@5</th></tr></thead>
            <tbody>{data.rows.map(row => <tr key={row.id} className={row.id === 'selected_random_only' ? 'lab-row-focus' : ''}>
              <th scope="row">{row.label}</th><td>{metric(row.mrr)}</td><td>{metric(row.recall1)}</td><td>{metric(row.recall5)}</td>
            </tr>)}</tbody>
          </table>
        </div>
      </div>
      <div className="lab-card">
        <h3>Paired uncertainty and seed stability</h3>
        {data.contrasts.map(row => <div className="lab-contrast" key={row.id}>
          <b>{row.label} vs Qwen</b>
          <strong>{signed(row.delta_mrr)} MRR · {row.relative_mrr_pct.toFixed(2)}% relative</strong>
          <span>95% CI by question {ci(row.paired_question_ci95)}</span>
          <span>95% CI by paper {ci(row.paired_paper_ci95)}</span>
          {crossesZero(row.paired_question_ci95) && <span className="lab-muted">The interval includes zero.</span>}
        </div>)}
        <p className="lab-muted">{integer(data.replicates)} bootstrap replicates for each resampling unit.</p>
        <div className="lab-table-wrap">
          <table><thead><tr><th scope="col">Seed results</th><th scope="col">MRR mean</th><th scope="col">Sample SD</th></tr></thead>
            <tbody>{data.seeds.map(row => <tr key={row.group}>
              <th scope="row">{groupLabel(row.group)}<small>{row.results.map(item => `${item.seed} · ${metric(item.mrr)}`).join(' / ')}</small></th>
              <td>{metric(row.mean)}</td><td>{row.sample_std.toFixed(5)}</td>
            </tr>)}</tbody>
          </table>
        </div>
      </div>
    </div>
    <div className="lab-card">
      <h3>Matched ablations</h3>
      <div className="lab-table-wrap">
        <table><thead><tr><th scope="col">Change</th><th scope="col">With change</th><th scope="col">Matched control</th><th scope="col">Δ MRR</th></tr></thead>
          <tbody>{data.ablations.map(row => <tr key={row.label}>
            <th scope="row">{row.label}</th><td>{metric(row.with_mrr)}</td><td>{metric(row.control_mrr)}</td><td>{signed(row.delta)}</td>
          </tr>)}</tbody>
        </table>
      </div>
      <p>Differences are measured in matched comparisons. Hard-negative mining underperformed its uniform control. The scalar models remained below Qwen, and the ablation differences cannot be added.</p>
    </div>
  </>;
}

function PdfPanel({ data }: { data: Pdf }) {
  return <>
    <div className="lab-section-head">
      <div><h2>Real PDF evaluation</h2><p>{data.papers} frozen PDFs · {data.questions} answerable questions · MRR@30</p></div>
      <span className="lab-chip">Phase 08 · End to end</span>
    </div>
    <p className="lab-scope">This evaluates the PDF pipeline on fixed documents. {data.prior_v2_papers} papers appeared in the V2 structured evaluation and {data.prior_v1_papers} in the V1 evaluation. The {data.unmapped_questions} answerable questions without a verified original-page mapping remain misses in the end-to-end score.</p>
    <div className="lab-pair">
      <div className="lab-card">
        <h3>PDF holdout results</h3>
        <div className="lab-table-wrap">
          <table><thead><tr><th scope="col">Method</th><th scope="col">MRR@30</th><th scope="col">Hit@1</th><th scope="col">Recall@30</th></tr></thead>
            <tbody>{data.rows.map(row => <tr key={row.id} className={row.id === 'selected' ? 'lab-row-focus' : ''}>
              <th scope="row">{row.label}</th><td>{metric(row.mrr)}</td><td>{metric(row.hit1)}</td><td>{metric(row.recall30)}</td>
            </tr>)}</tbody>
          </table>
        </div>
      </div>
      <div className="lab-card">
        <h3>Pipeline and same-candidate ranking</h3>
        {data.contrasts.map(row => <div className="lab-contrast" key={row.id}>
          <b>{row.id === 'full_vs_raw_qwen' ? 'Complete pipeline vs raw Qwen' : 'Reranking vs Qwen on the same rebuilt candidates'}</b>
          <strong>{signed(row.mrr_delta)} MRR@30</strong>
          <span>Paper-clustered 95% CI {ci(row.ci95)}</span>
          {crossesZero(row.ci95) && <span className="lab-muted">The interval includes zero. The isolated ranking gain remains uncertain.</span>}
        </div>)}
        <p>Single-candidate recovery increased from {data.coverage.raw_single_candidate} to {data.coverage.rebuilt_single_candidate} of {data.coverage.gold_count} gold passages. The PDF adapter uses α {data.alpha}. The workbench default is still <code>{data.default_method}</code>.</p>
      </div>
    </div>
    <div className="lab-pair">
      {data.examples.map(example => <article className="lab-card lab-example" key={example.id}>
        <h3>{example.id === 'success' ? 'Observed improvement' : 'Observed regression'}</h3>
        <p>{example.question}</p>
        <p className="lab-muted">Paper {example.paper_id} · first verified evidence rank</p>
        <p>Raw Qwen {example.ranks.raw_qwen ?? 'outside top 30'}
          {' → '}Rebuilt Qwen {example.ranks.selected_qwen ?? 'outside top 30'}
          {' → '}Adapted {example.ranks.selected ?? 'outside top 30'}</p>
      </article>)}
    </div>
  </>;
}

export function ModelLaboratory({ onOpenDemo }: Props = {}) {
  const [data, setData] = useState<Lab>();
  const [error, setError] = useState('');
  const [selectedRun, setSelectedRun] = useState('');
  useEffect(() => {
    const request = new AbortController();
    fetch('/api/laboratory', { signal: request.signal }).then(response => {
      if (!response.ok) throw new Error('Local experiment evidence is unavailable.');
      return response.json() as Promise<Lab>;
    }).then(setData).catch(() => {
      if (!request.signal.aborted) setError('Local experiment evidence is unavailable.');
    });
    return () => request.abort();
  }, []);
  const run = data?.training.runs.find(item => item.id === selectedRun) ??
    data?.training.runs.find(item => item.group === 'uniform' && item.seed === 17);
  return <div className="model-laboratory" aria-label="Model Laboratory">
    <header className="lab-header">
      <div><h1>Model Laboratory</h1><p>Model architecture, training runs and verified retrieval results.</p></div>
      {onOpenDemo && <button className="button primary" onClick={onOpenDemo}>Open evidence demo</button>}
    </header>
    {error && <p className="notice error" role="alert">{error}</p>}
    {!data && !error && <p className="lab-muted" role="status">Loading local experiment evidence…</p>}
    {data && run && <>
      <section className="lab-section" aria-label="PaperLens pipeline">
        <h2>Evidence pipeline</h2>
        <ol className="lab-pipeline">
          {pipeline.map(item => <li key={item.title}>
            <span>{item.role}</span><h3>{item.title}</h3><p>{item.description}</p>
          </li>)}
        </ol>
      </section>
      <section className="lab-section" aria-label="PaperRank architecture and checkpoints">
        <div className="lab-section-head"><div><h2>PaperRank V2-B architecture</h2><p>Only the projection and ranking head receive gradients.</p></div></div>
        <div className="lab-pair">
          <div className="lab-card"><Architecture checkpoint={data.checkpoints[0]} /></div>
          <div className="lab-card">
            <h3>Checkpoints and objective</h3>
            {data.checkpoints.map(model => <div className="lab-contrast" key={model.id}>
              <b>{groupLabel(model.id)}</b>
              <strong>{integer(model.verified_parameters ?? model.recorded_parameters)} trainable parameters</strong>
              <span>{model.verification === 'verified' ? 'SHA-256 and tensor shapes verified from local weights' :
                model.verification === 'failed' ? 'Local verification failed. Count shown from the manifest.' :
                'Local weights unavailable. Count shown from the manifest.'}</span>
              <code className="lab-hash" title={model.sha256}>{model.file} · {model.sha256.slice(0, 12)}…</code>
            </div>)}
            <p className="lab-equation">Σ<sub>i</sub> w<sub>i</sub> softplus((s<sub>−</sub> − s<sub>+</sub>) / T) / Σ<sub>i</sub> w<sub>i</sub></p>
            <p>{data.training.optimizer} minimizes weighted pairwise loss with T = {data.training.config.temperature}. Each pair compares the final residual-corrected scores for one relevant passage and one sampled negative.</p>
            <details className="lab-details"><summary>Frozen encoder revision</summary><code className="lab-hash">{data.checkpoints[0].embedding_revision}</code></details>
          </div>
        </div>
      </section>
      <section className="lab-section" aria-label="Training runs"><TrainingPanel training={data.training} run={run} chooseRun={setSelectedRun} /></section>
      <section className="lab-section" aria-label="QASPER holdout"><QasperPanel data={data.qasper} /></section>
      <section className="lab-section" aria-label="Real PDF holdout"><PdfPanel data={data.pdf} /></section>
      {data.application && <section className="lab-section" aria-label="Application retrieval"><h2>Application retrieval</h2>
        <div className="lab-pair">
          <article className="lab-card"><h3>Hybrid retrieval · Phase 10</h3>
            <p>{data.application.hybrid.papers} new PDFs at the time of evaluation · {data.application.hybrid.questions} public human-labelled questions.</p>
            <p>MRR@30: original V1 {metric(data.application.hybrid.mrr.raw_ablated)}, BM25 + Qwen + Reranker {metric(data.application.hybrid.mrr.ce_qwen)},
              and BM25 + PaperRank + Reranker {metric(data.application.hybrid.mrr.ce_uniform)}.</p>
            {data.application.hybrid.contrasts.map(row => <p key={row.right}>
              {row.right === 'rrf_uniform' ? 'Adding the open-source cross-encoder on the PaperRank shortlist' : 'Replacing Qwen recall with trained PaperRank at the same budget'}:
              {' '}{signed(row.mrr_delta)} MRR · paper-clustered 95% CI {ci(row.ci95)}.
              {row.right === 'ce_qwen' && ' The interval includes zero.'}
            </p>)}
          </article>
          <article className="lab-card"><h3>Linked evidence · Phase 11</h3>
            <p>{data.application.assembly.papers} additional PDFs · {data.application.assembly.questions} held-out questions.
              The public benchmark supplies the human labels. An assistant reviewed the returned text with model and rank concealed.</p>
            <p>First-result complete evidence: {Math.round(data.application.assembly.old_complete_1 * data.application.assembly.questions)}/{data.application.assembly.questions} before
              and {Math.round(data.application.assembly.new_complete_1 * data.application.assembly.questions)}/{data.application.assembly.questions} after assembly.
              Answer-point coverage: {(100 * data.application.assembly.old_coverage_1).toFixed(1)}% → {(100 * data.application.assembly.new_coverage_1).toFixed(1)}%.</p>
            <p>Explicit lists can regain missing steps. Missing bullets, distant evidence and ambiguous equation subscripts still limit completeness.</p>
          </article>
        </div>
      </section>}
      <details className="lab-card lab-details lab-provenance">
        <summary>Local evidence files</summary>
        <ul>{Object.entries(data.sources).flatMap(([label, paths]) => paths.map(path =>
          <li key={path}><span>{label}</span><code>{path}</code></li>))}</ul>
      </details>
    </>}
  </div>;
}

export default ModelLaboratory;
