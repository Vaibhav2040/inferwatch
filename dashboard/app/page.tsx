"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { DistributionChart, DriftChart, LatencyChart, ThroughputChart } from "@/components/charts";
import { api, type ModelInfo, type PredictResponse, type Stats } from "@/lib/api";
import { clock, ms, pct, uptime } from "@/lib/format";

const REPO_URL = process.env.NEXT_PUBLIC_REPO_URL ?? "https://github.com/Vaibhav2040/inferwatch";
const POLL_MS = 2000;

const EXAMPLES = [
  "had a great weekend hiking with friends, the weather was perfect",
  "my heart keeps racing, my hands shake and i am constantly worried something bad will happen",
  "work deadlines and exams are piling up, i am so stressed and overwhelmed i cannot relax",
  "my mood swings from manic highs where i spend all my money to deep lows, my psychiatrist changed my lithium dose",
  "i feel empty and hopeless every day, i have no energy and cry for no reason",
];

const STATUS = {
  warming_up: { color: "var(--text-secondary)", icon: "…", label: "Warming up" },
  stable: { color: "var(--good)", icon: "✓", label: "Stable" },
  warning: { color: "var(--warning)", icon: "!", label: "Warning" },
  drift: { color: "var(--critical)", icon: "▲", label: "Drift detected" },
} as const;

export default function Home() {
  const [stats, setStats] = useState<Stats | null>(null);
  const [model, setModel] = useState<ModelInfo | null>(null);
  const [offline, setOffline] = useState(false);
  const timer = useRef<ReturnType<typeof setInterval> | null>(null);

  const refresh = useCallback(async () => {
    try {
      setStats(await api.stats());
      setOffline(false);
    } catch {
      setOffline(true);
    }
  }, []);

  useEffect(() => {
    refresh();
    api.model().then(setModel).catch(() => {});
    timer.current = setInterval(() => {
      if (document.visibilityState === "visible") refresh();
    }, POLL_MS);
    return () => {
      if (timer.current) clearInterval(timer.current);
    };
  }, [refresh]);

  const status = STATUS[stats?.drift.status ?? "warming_up"];

  return (
    <main className="wrap">
      <header className="top">
        <div>
          <h1>InferWatch <span className="muted" style={{ fontWeight: 400 }}>· serving MindBridge</span></h1>
          <p>
            My MindBridge mental-health text classifier (7 classes, ~51k posts), exported to ONNX and served by FastAPI
            as a production-style service with live latency, throughput and data-drift monitoring. Everything on this
            page is real, measured traffic.
          </p>
        </div>
        <nav className="links">
          <a href={REPO_URL} target="_blank" rel="noreferrer">GitHub</a>
          <a href="/docs" target="_blank" rel="noreferrer">API docs</a>
          <a href="/metrics" target="_blank" rel="noreferrer">Prometheus</a>
        </nav>
      </header>

      {offline && <div className="banner">Can&apos;t reach the API right now. If the demo was asleep, it&apos;s waking up; this page retries every 2 seconds.</div>}

      <section className="grid tiles">
        <div className="card tile">
          <div className="label">Predictions served</div>
          <div className="value">{stats ? stats.totals.predictions.toLocaleString() : "–"}</div>
          <div className="hint">since start · up {stats ? uptime(stats.uptime_seconds) : "–"}</div>
        </div>
        <div className="card tile">
          <div className="label">Throughput (last minute)</div>
          <div className="value">{stats ? `${stats.throughput_rps_1m.toFixed(1)} req/s` : "–"}</div>
          <div className="hint">visitors + traffic simulator</div>
        </div>
        <div className="card tile">
          <div className="label">p95 inference latency</div>
          <div className="value">{ms(stats?.latency_ms_1m.p95)}</div>
          <div className="hint">p50 {ms(stats?.latency_ms_1m.p50)} · p99 {ms(stats?.latency_ms_1m.p99)}</div>
        </div>
        <div className="card tile">
          <div className="label">Data drift</div>
          <div className="value">
            <span className="status" style={{ fontSize: 22 }}>
              <span aria-hidden style={{ color: status.color }}>{status.icon}</span>
              <span>{status.label}</span>
            </span>
          </div>
          <div className="hint">
            PSI {stats?.drift.prediction_psi?.toFixed(3) ?? "–"} · OOV {pct(stats?.drift.oov_rate)} vs {pct(stats?.drift.reference.oov_rate)} in training
          </div>
        </div>
      </section>

      <section className="grid two">
        <Playground onDone={refresh} />
        <DriftControls stats={stats} onChange={refresh} />
      </section>

      <section className="grid two">
        <div className="card">
          <h2>Inference latency</h2>
          <p className="sub">Per-prediction model time in ONNX Runtime (milliseconds), percentiles per 5-second bucket.</p>
          <LatencyChart data={stats?.series ?? []} />
        </div>
        <div className="card">
          <h2>Throughput</h2>
          <p className="sub">Requests per second, split by where they came from.</p>
          <ThroughputChart data={stats?.series ?? []} />
        </div>
      </section>

      <section className="grid two">
        <div className="card">
          <h2>Drift over time</h2>
          <p className="sub">Population Stability Index of the last {stats?.drift.window_capacity ?? 300} predictions vs the training reference.</p>
          <DriftChart data={stats?.drift_history ?? []} />
        </div>
        <div className="card">
          <h2>Prediction mix</h2>
          <p className="sub">Share of each predicted class in the live window compared with the held-out test set.</p>
          {stats && <DistributionChart drift={stats.drift} />}
        </div>
      </section>

      <section className="grid two">
        <RecentTable stats={stats} />
        <ModelCard model={model} />
      </section>

      <footer>
        Built by Vaibhav Patel · FastAPI · ONNX Runtime · scikit-learn · NLTK · Next.js · Recharts · Docker ·{" "}
        <a href="https://github.com/Vaibhav2040/MindBridge" target="_blank" rel="noreferrer">MindBridge research repo</a>
        <br />
        Data: <a href="https://www.kaggle.com/datasets/suchintikasarkar/sentiment-analysis-for-mental-health" target="_blank" rel="noreferrer">Sentiment Analysis for Mental Health</a>{" "}
        (Kaggle). This is a research demo, not a medical or diagnostic tool. Text you type is classified in memory and is
        never stored or shown on this page. If you are struggling, in the US call or text 988.
      </footer>
    </main>
  );
}

function Playground({ onDone }: { onDone: () => void }) {
  const [text, setText] = useState(EXAMPLES[0]);
  const [result, setResult] = useState<PredictResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  async function run() {
    setBusy(true);
    setError(null);
    try {
      setResult(await api.predict([text]));
      onDone();
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }

  const pred = result?.predictions[0];
  const probs = pred ? Object.entries(pred.probabilities).sort((a, b) => b[1] - a[1]) : [];

  return (
    <div className="card">
      <h2>Try the model</h2>
      <p className="sub">
        Write a few sentences the way someone might post online. The request goes through the same API and shows up in
        the charts. Research demo only, not a diagnosis.
      </p>
      <textarea value={text} maxLength={2000} onChange={(e) => setText(e.target.value)} aria-label="Text to classify" />
      <div className="examples">
        {EXAMPLES.map((ex) => (
          <button key={ex} className="chip" onClick={() => setText(ex)}>
            {ex.length > 34 ? `${ex.slice(0, 34)}…` : ex}
          </button>
        ))}
      </div>
      <button className="btn primary" onClick={run} disabled={busy || !text.trim()}>
        {busy ? "Classifying…" : "Classify"}
      </button>
      {error && <div className="err">{error}</div>}
      {pred && (
        <>
          <p className="sub" style={{ marginTop: 14 }}>
            <b style={{ color: "var(--text-primary)" }}>{pred.label}</b> with {pct(pred.confidence)} confidence ·
            model time {ms(result!.latency_ms)}
          </p>
          {pred.low_information && (
            <div className="banner">Very few meaningful words were left after cleaning, so this prediction is unreliable. Try a longer sentence.</div>
          )}
          {pred.label === "Suicidal" && (
            <div className="banner" style={{ borderLeftColor: "var(--critical)" }}>
              If you or someone you know is struggling, help is available. In the US, call or text <b>988</b>. Elsewhere, see{" "}
              <a href="https://findahelpline.com" target="_blank" rel="noreferrer">findahelpline.com</a>.
            </div>
          )}
          <div className="probs">
            {probs.map(([label, p]) => (
              <div className="prob" key={label}>
                <span title={label}>{label}</span>
                <div className="bar">
                  <div className={label === pred.label ? "" : "dim"} style={{ width: `${Math.max(p * 100, 1)}%` }} />
                </div>
                <span className="num">{pct(p)}</span>
              </div>
            ))}
          </div>
        </>
      )}
    </div>
  );
}

function DriftControls({ stats, onChange }: { stats: Stats | null; onChange: () => void }) {
  const sim = stats?.simulator;
  const [busy, setBusy] = useState(false);
  async function set(mode: "normal" | "drift") {
    setBusy(true);
    try {
      await api.simulator(mode);
      onChange();
    } finally {
      setBusy(false);
    }
  }
  return (
    <div className="card">
      <h2>Simulate a production incident</h2>
      <p className="sub">
        A background simulator replays held-out test posts at about {sim?.rps ?? 4} requests per second. Inject drift to
        switch it to out-of-domain text (server logs, invoices) and an over-sampled rare class, then watch the drift
        detector react within about a minute.
      </p>
      <div className="btns">
        <button className="btn primary" disabled={busy || sim?.mode === "drift" || sim?.mode === "off"} onClick={() => set("drift")}>
          Inject drift
        </button>
        <button className="btn" disabled={busy || sim?.mode !== "drift"} onClick={() => set("normal")}>
          Back to normal traffic
        </button>
      </div>
      <p className="sub" style={{ marginTop: 12 }}>
        Simulator: <b style={{ color: "var(--text-primary)" }}>{sim?.mode ?? "–"}</b>
        {sim?.drift_seconds_left != null && ` · resets automatically in ${sim.drift_seconds_left}s`}
      </p>
      <p className="sub">
        How it works: the API keeps a sliding window of recent predictions and compares the predicted-label mix and input
        length histogram with the training reference using PSI (above 0.1 is a warning, above 0.25 is drift). It also
        tracks the share of words the model never saw in training.
      </p>
    </div>
  );
}

function RecentTable({ stats }: { stats: Stats | null }) {
  return (
    <div className="card">
      <h2>Recent predictions</h2>
      <p className="sub">Latest 12. Text is never stored or shown, only the prediction.</p>
      <table>
        <thead>
          <tr>
            <th>Time</th>
            <th>Source</th>
            <th style={{ textAlign: "right" }}>Words</th>
            <th>Label</th>
            <th style={{ textAlign: "right" }}>Conf.</th>
            <th style={{ textAlign: "right" }}>Latency</th>
          </tr>
        </thead>
        <tbody>
          {(stats?.recent ?? []).slice(0, 12).map((r, i) => (
            <tr key={`${r.t}-${i}`}>
              <td className="muted">{clock(r.t)}</td>
              <td className="muted">{r.source === "user" ? "visitor" : "simulator"}</td>
              <td className="num">{r.tokens}</td>
              <td>{r.label}</td>
              <td className="num">{pct(r.confidence, 0)}</td>
              <td className="num">{ms(r.latency_ms)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function ModelCard({ model }: { model: ModelInfo | null }) {
  const m = model?.metrics;
  return (
    <div className="card">
      <h2>Model card</h2>
      <p className="sub">
        Same configuration as MindBridge&apos;s best model: TF-IDF (20k word 1–2 grams, sublinear TF) + class-balanced
        logistic regression, exported to a single ONNX graph. Same stratified 70/15/15 split.
      </p>
      <table>
        <tbody>
          <tr><td className="muted">Version</td><td>{model?.version ?? "–"}</td></tr>
          <tr><td className="muted">Runtime</td><td>{model?.runtime ?? "–"}</td></tr>
          <tr><td className="muted">Data</td><td>{m?.n_train?.toLocaleString() ?? "–"} train / {m?.n_test?.toLocaleString() ?? "–"} test posts</td></tr>
          <tr><td className="muted">Test accuracy</td><td>{pct(m?.accuracy)}</td></tr>
          <tr><td className="muted">Test weighted-F1</td><td>{pct(m?.weighted_f1)}</td></tr>
          <tr><td className="muted">Test macro AUC-ROC</td><td>{m?.macro_auc_roc?.toFixed(3) ?? "–"}</td></tr>
          <tr><td className="muted">Model size</td><td>{m?.model_mb != null ? `${m.model_mb} MB` : "–"}</td></tr>
        </tbody>
      </table>
      {m?.per_class_f1 && (
        <>
          <p className="sub" style={{ marginTop: 12 }}>F1 by class</p>
          <div className="probs">
            {Object.entries(m.per_class_f1).map(([label, f1]) => (
              <div className="prob" key={label}>
                <span>{label}</span>
                <div className="bar"><div style={{ width: `${f1 * 100}%` }} /></div>
                <span className="num">{pct(f1)}</span>
              </div>
            ))}
          </div>
        </>
      )}
    </div>
  );
}
