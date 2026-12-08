import { useEffect, useRef, useState } from "react";
import { Activity, ChevronDown, RotateCcw, Sparkles, Zap } from "lucide-react";
import type { DomainSummary, LatencyTelemetry } from "../types/api";

interface TelemetryHudProps {
  domains: DomainSummary[];
  activeDomain: DomainSummary | null;
  onSelectDomain: (domainId: string) => void;
  telemetry: LatencyTelemetry | null;
  e2eMs: number | null;
  sessionStore: string;
  isBusy: boolean;
  onResetSession: () => void;
}

const DOMAIN_SHORT_LABELS: Record<string, string> = {
  music_1m: "Music 1M",
  movies: "Movies 50K",
  arxiv_papers: "arXiv 100K",
};

function shortDomainLabel(domain: DomainSummary): string {
  return DOMAIN_SHORT_LABELS[domain.domain_id] ?? domain.display_name;
}

export function TelemetryHud({
  domains,
  activeDomain,
  onSelectDomain,
  telemetry,
  e2eMs,
  sessionStore,
  isBusy,
  onResetSession,
}: TelemetryHudProps) {
  const [metricsOpen, setMetricsOpen] = useState(false);
  const popoverRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const onDocClick = (e: MouseEvent) => {
      if (popoverRef.current && !popoverRef.current.contains(e.target as Node)) {
        setMetricsOpen(false);
      }
    };
    document.addEventListener("mousedown", onDocClick);
    return () => document.removeEventListener("mousedown", onDocClick);
  }, []);

  const serverLabel = telemetry ? `${telemetry.total_ms.toFixed(1)} ms` : "—";

  return (
    <header className="relative z-30 shrink-0 bg-paper">
      <div className="mx-auto flex flex-wrap items-center justify-between gap-3 px-4 py-3 lg:px-6">
        {/* Brand */}
        <div className="flex items-center gap-3">
          <div className="flex h-10 w-10 -rotate-3 items-center justify-center rounded-full border-[2.5px] border-ink bg-sky shadow-lift-sm">
            <Sparkles className="h-5 w-5 text-ink" strokeWidth={2.2} />
          </div>
          <div className="flex items-center gap-2.5">
            <span className="font-display text-[22px] font-black tracking-[-0.02em] text-ink">
              VectorPulse
            </span>
            {activeDomain && (
              <span className="hidden -rotate-2 rounded-full border-2 border-ink bg-sun px-2.5 py-0.5 font-mono text-[11px] font-bold text-ink shadow-[2px_2px_0_#141414] sm:inline-block">
                {activeDomain.num_items.toLocaleString()} items
              </span>
            )}
          </div>
        </div>

        {/* Center Domain Pill Switcher */}
        <nav aria-label="Domain Switcher" className="flex flex-wrap items-center gap-2">
          {domains.map((dom) => {
            const active = dom.domain_id === activeDomain?.domain_id;
            return (
              <button
                key={dom.domain_id}
                type="button"
                aria-pressed={active}
                onClick={() => onSelectDomain(dom.domain_id)}
                className={`btn-pill h-9 px-4 text-xs font-bold sm:text-[13px] ${
                  active
                    ? "bg-ink text-paper shadow-[0_3px_0_#E8402A]"
                    : "bg-white text-ink shadow-lift-sm hover:bg-map"
                }`}
              >
                {shortDomainLabel(dom)}
              </button>
            );
          })}
        </nav>

        {/* Right: Clean Latency Pill (click for full breakdown) + Reset CTA */}
        <div className="flex items-center gap-2.5">
          <div ref={popoverRef} className="relative">
            <button
              type="button"
              onClick={() => setMetricsOpen((o) => !o)}
              aria-expanded={metricsOpen}
              className="btn-pill h-9 bg-white px-3.5 font-mono text-xs font-semibold text-ink shadow-lift-sm hover:bg-sky/40"
            >
              <Zap className="h-3.5 w-3.5 text-accent" strokeWidth={2.4} />
              <span>{serverLabel}</span>
              {isBusy && (
                <span
                  className="h-2 w-2 animate-ping rounded-full bg-accent"
                  aria-label="Updating"
                />
              )}
              <ChevronDown
                className={`h-3.5 w-3.5 text-soft transition-transform duration-150 ${
                  metricsOpen ? "rotate-180" : ""
                }`}
              />
            </button>

            {metricsOpen && (
              <div className="absolute right-0 top-[calc(100%+10px)] z-50 w-72 rounded-2xl border-[2.5px] border-ink bg-white p-3.5 shadow-hard">
                <div className="flex items-center justify-between border-b-2 border-ink/10 pb-2">
                  <span className="flex items-center gap-1.5 text-xs font-bold uppercase tracking-wider text-ink">
                    <Activity className="h-3.5 w-3.5 text-accent" />
                    Engine Telemetry
                  </span>
                  <span className="rounded-full border border-ink bg-paper px-2 py-0.5 font-mono text-[10px] font-bold uppercase text-ink">
                    {telemetry?.retriever_backend ?? "faiss"} / {sessionStore}
                  </span>
                </div>

                <dl className="mt-2.5 space-y-1.5 font-mono text-xs">
                  <MetricRow
                    label="E2E Client"
                    value={e2eMs !== null ? `${e2eMs.toFixed(1)} ms` : "—"}
                    accent
                  />
                  <MetricRow
                    label="Server Total"
                    value={telemetry ? `${telemetry.total_ms.toFixed(2)} ms` : "—"}
                  />
                  <MetricRow
                    label="ANN Retrieval"
                    value={telemetry ? `${telemetry.ann_ms.toFixed(2)} ms` : "—"}
                  />
                  <MetricRow
                    label="User Tower ONNX"
                    value={telemetry ? `${telemetry.user_tower_ms.toFixed(2)} ms` : "—"}
                  />
                  <MetricRow
                    label="UMAP Projector"
                    value={telemetry ? `${telemetry.umap_ms.toFixed(2)} ms` : "—"}
                  />
                  <MetricRow
                    label="Bandit Re-rank"
                    value={telemetry ? `${telemetry.bandit_ms.toFixed(2)} ms` : "—"}
                  />
                  <MetricRow
                    label="SQLite + Store"
                    value={
                      telemetry
                        ? `${(telemetry.hydration_ms + telemetry.store_ms).toFixed(2)} ms`
                        : "—"
                    }
                  />
                </dl>
              </div>
            )}
          </div>

          <button
            type="button"
            onClick={onResetSession}
            title="Start a fresh session"
            className="btn-pill h-9 bg-sun px-3.5 text-xs font-bold text-ink shadow-lift-sm hover:-rotate-2"
          >
            <RotateCcw className="h-3.5 w-3.5" strokeWidth={2.4} />
            <span className="hidden sm:inline">Reset</span>
          </button>
        </div>
      </div>

      {/* Hand-drawn wavy ink rule inspired by portfolio Navigation */}
      <svg
        className="block h-2 w-full"
        viewBox="0 0 1440 12"
        preserveAspectRatio="none"
        aria-hidden="true"
      >
        <path
          d="M0 6 Q 180 1, 360 6 T 720 6 T 1080 6 T 1440 6"
          fill="none"
          stroke="#141414"
          strokeWidth="2.2"
          vectorEffect="non-scaling-stroke"
        />
      </svg>
    </header>
  );
}

function MetricRow({
  label,
  value,
  accent = false,
}: {
  label: string;
  value: string;
  accent?: boolean;
}) {
  return (
    <div className="flex items-center justify-between">
      <dt className="text-soft">{label}</dt>
      <dd className={`font-semibold ${accent ? "text-accent" : "text-ink"}`}>{value}</dd>
    </div>
  );
}
