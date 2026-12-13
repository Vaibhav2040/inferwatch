"use client";

import {
  Bar,
  BarChart,
  CartesianGrid,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { Drift, SeriesPoint, Stats } from "@/lib/api";
import { clock, ms, pct } from "@/lib/format";

const AXIS = { stroke: "var(--axis)", tick: { fill: "var(--text-secondary)", fontSize: 11 }, tickLine: false };
const GRID = <CartesianGrid stroke="var(--grid)" vertical={false} />;

type Key = { key: string; name: string; color: string; fmt: (v: number) => string };

function Legend({ items, box }: { items: { name: string; color: string }[]; box?: boolean }) {
  return (
    <div className="legend">
      {items.map((i) => (
        <span key={i.name}>
          <i className={box ? "box" : ""} style={{ background: i.color }} />
          {i.name}
        </span>
      ))}
    </div>
  );
}

function ChartTooltip({ active, payload, label, keys, header }: any) {
  if (!active || !payload?.length) return null;
  return (
    <div className="tt">
      <div className="h">{header(label)}</div>
      {(keys as Key[]).map((k) => {
        const p = payload.find((x: any) => x.dataKey === k.key);
        if (!p || p.value == null) return null;
        return (
          <div className="row" key={k.key}>
            <span className="sw" style={{ background: k.color }} />
            <b>{k.fmt(p.value)}</b> <span className="muted">{k.name}</span>
          </div>
        );
      })}
    </div>
  );
}

function Empty({ text }: { text: string }) {
  return <div className="muted" style={{ height: 220, display: "grid", placeItems: "center", fontSize: 13 }}>{text}</div>;
}

export function LatencyChart({ data }: { data: SeriesPoint[] }) {
  const keys: Key[] = [
    { key: "p50", name: "p50", color: "var(--series-1)", fmt: ms },
    { key: "p95", name: "p95", color: "var(--series-2)", fmt: ms },
    { key: "p99", name: "p99", color: "var(--series-3)", fmt: ms },
  ];
  if (data.length < 2) return <Empty text="Collecting latency samples…" />;
  return (
    <>
      <Legend items={keys} />
      <ResponsiveContainer width="100%" height={220}>
        <LineChart data={data} margin={{ top: 6, right: 8, left: 0, bottom: 0 }}>
          {GRID}
          <XAxis dataKey="t" tickFormatter={clock} minTickGap={60} {...AXIS} />
          <YAxis width={44} {...AXIS} />
          <Tooltip
            cursor={{ stroke: "var(--text-secondary)", strokeWidth: 1 }}
            content={<ChartTooltip keys={keys} header={clock} />}
            isAnimationActive={false}
          />
          {keys.map((k) => (
            <Line key={k.key} dataKey={k.key} stroke={k.color} strokeWidth={2} dot={false} isAnimationActive={false} connectNulls />
          ))}
        </LineChart>
      </ResponsiveContainer>
    </>
  );
}

export function ThroughputChart({ data }: { data: SeriesPoint[] }) {
  const keys: Key[] = [
    { key: "rps_user", name: "Visitors (you)", color: "var(--series-1)", fmt: (v) => `${v.toFixed(2)} req/s` },
    { key: "rps_simulator", name: "Traffic simulator", color: "var(--series-2)", fmt: (v) => `${v.toFixed(2)} req/s` },
  ];
  if (data.length < 2) return <Empty text="Waiting for traffic…" />;
  return (
    <>
      <Legend items={keys} box />
      <ResponsiveContainer width="100%" height={220}>
        <BarChart data={data} margin={{ top: 6, right: 8, left: 0, bottom: 0 }} barCategoryGap={2}>
          {GRID}
          <XAxis dataKey="t" tickFormatter={clock} minTickGap={60} {...AXIS} />
          <YAxis width={52} {...AXIS} />
          <Tooltip cursor={{ fill: "rgba(255,255,255,0.04)" }} content={<ChartTooltip keys={keys} header={clock} />} isAnimationActive={false} />
          <Bar dataKey="rps_simulator" stackId="a" fill={keys[1].color} isAnimationActive={false} stroke="var(--surface-1)" strokeWidth={1} />
          <Bar dataKey="rps_user" stackId="a" fill={keys[0].color} radius={[3, 3, 0, 0]} isAnimationActive={false} stroke="var(--surface-1)" strokeWidth={1} />
        </BarChart>
      </ResponsiveContainer>
    </>
  );
}

export function DriftChart({ data }: { data: Stats["drift_history"] }) {
  const keys: Key[] = [
    { key: "prediction_psi", name: "Prediction PSI", color: "var(--series-1)", fmt: (v) => v.toFixed(3) },
    { key: "length_psi", name: "Input length PSI", color: "var(--series-2)", fmt: (v) => v.toFixed(3) },
  ];
  if (data.length < 2) return <Empty text="Drift needs 30+ predictions in the window…" />;
  const max = Math.max(0.35, ...data.map((d) => Math.max(d.prediction_psi, d.length_psi)));
  return (
    <>
      <Legend items={keys} />
      <ResponsiveContainer width="100%" height={220}>
        <LineChart data={data} margin={{ top: 6, right: 8, left: 0, bottom: 0 }}>
          {GRID}
          <XAxis dataKey="t" tickFormatter={clock} minTickGap={60} {...AXIS} />
          <YAxis width={52} domain={[0, Math.ceil(max * 10) / 10]} {...AXIS} />
          <ReferenceLine y={0.1} stroke="var(--warning)" strokeDasharray="4 4" label={{ value: "0.10 warning", fill: "var(--text-secondary)", fontSize: 11, position: "insideTopRight" }} />
          <ReferenceLine y={0.25} stroke="var(--critical)" strokeDasharray="4 4" label={{ value: "0.25 drift", fill: "var(--text-secondary)", fontSize: 11, position: "insideTopRight" }} />
          <Tooltip cursor={{ stroke: "var(--text-secondary)", strokeWidth: 1 }} content={<ChartTooltip keys={keys} header={clock} />} isAnimationActive={false} />
          {keys.map((k) => (
            <Line key={k.key} dataKey={k.key} stroke={k.color} strokeWidth={2} dot={false} isAnimationActive={false} />
          ))}
        </LineChart>
      </ResponsiveContainer>
    </>
  );
}

export function DistributionChart({ drift }: { drift: Drift }) {
  const keys: Key[] = [
    { key: "live", name: "Live window", color: "var(--series-1)", fmt: (v) => pct(v) },
    { key: "reference", name: "Training reference", color: "var(--reference)", fmt: (v) => pct(v) },
  ];
  const data = drift.labels.map((label, i) => ({
    label,
    live: drift.live?.prediction[i] ?? null,
    reference: drift.reference.prediction[i],
  }));
  return (
    <>
      <Legend items={keys} box />
      <ResponsiveContainer width="100%" height={260}>
        <BarChart data={data} layout="vertical" margin={{ top: 0, right: 12, left: 0, bottom: 0 }} barGap={2} barCategoryGap={6}>
          <CartesianGrid stroke="var(--grid)" horizontal={false} />
          <XAxis type="number" domain={[0, (max: number) => Math.ceil(max * 10) / 10]} tickCount={6} tickFormatter={(v) => `${Math.round(v * 100)}%`} {...AXIS} />
          <YAxis type="category" dataKey="label" width={130} {...AXIS} />
          <Tooltip cursor={{ fill: "rgba(255,255,255,0.04)" }} content={<ChartTooltip keys={keys} header={(l: string) => l} />} isAnimationActive={false} />
          <Bar dataKey="live" fill={keys[0].color} radius={[0, 4, 4, 0]} isAnimationActive={false} />
          <Bar dataKey="reference" fill={keys[1].color} radius={[0, 4, 4, 0]} isAnimationActive={false} />
        </BarChart>
      </ResponsiveContainer>
    </>
  );
}
