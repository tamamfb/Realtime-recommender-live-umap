import { useState } from "react";
import { SlidersHorizontal, X } from "lucide-react";
import type { BanditMode, RetrieverBackend } from "../types/api";

interface ControlBarProps {
  alpha: number;
  onAlphaChange: (alpha: number) => void;
  banditMode: BanditMode;
  onBanditModeChange: (mode: BanditMode) => void;
  retrieverBackend: RetrieverBackend;
  onRetrieverBackendChange: (backend: RetrieverBackend) => void;
  qdrantReady: boolean;
  numInteractions: number;
  activeCategory: string | null;
  onClearCategory: () => void;
}

export function ControlBar({
  alpha,
  onAlphaChange,
  banditMode,
  onBanditModeChange,
  retrieverBackend,
  onRetrieverBackendChange,
  qdrantReady,
  numInteractions,
  activeCategory,
  onClearCategory,
}: ControlBarProps) {
  const [settingsOpen, setSettingsOpen] = useState(false);

  const promptText =
    numInteractions === 0
      ? "Click 3 items you like — watch your dot glide across the map."
      : `${numInteractions} pick${numInteractions === 1 ? "" : "s"} live — your feed adapts in milliseconds.`;

  return (
    <div className="shrink-0 space-y-3 border-b-[2.5px] border-ink bg-white p-4">
      {/* Friendly editorial guidance */}
      <div className="flex items-start justify-between gap-2">
        <p className="font-serif text-[15px] italic leading-snug text-soft">{promptText}</p>
        <button
          type="button"
          onClick={() => setSettingsOpen((o) => !o)}
          aria-expanded={settingsOpen}
          title="Engine Settings (Bandit & Vector DB)"
          className={`shrink-0 rounded-full border-2 border-ink p-1.5 transition-colors ${
            settingsOpen ? "bg-sun text-ink" : "bg-paper text-soft hover:text-ink"
          }`}
        >
          <SlidersHorizontal className="h-3.5 w-3.5" strokeWidth={2.2} />
        </button>
      </div>

      {/* Familiar <-> Surprise Me Exploration Slider */}
      <div className="space-y-1.5">
        <div className="flex items-center justify-between text-xs">
          <span className="font-bold text-ink">Familiar &harr; Surprise me</span>
          <span className="rounded-full border-[1.5px] border-ink bg-sun px-2 py-0.5 font-mono text-[11px] font-bold text-ink">
            &alpha; = {alpha.toFixed(2)}
          </span>
        </div>
        <input
          type="range"
          aria-label="Exploration level"
          min={0}
          max={2}
          step={0.05}
          value={alpha}
          onChange={(e) => onAlphaChange(parseFloat(e.target.value))}
          className="ink-slider w-full"
        />
      </div>

      {/* Active Topic Filter Pill */}
      {activeCategory && (
        <div className="flex items-center justify-between rounded-xl border-2 border-ink bg-sky/60 px-3 py-1.5 text-xs">
          <span className="font-semibold text-ink">
            Filtered by: <strong>{activeCategory}</strong>
          </span>
          <button
            type="button"
            onClick={onClearCategory}
            className="inline-flex items-center gap-0.5 font-bold text-accent hover:underline"
          >
            Clear <X className="h-3.5 w-3.5" />
          </button>
        </div>
      )}

      {/* Collapsible Advanced Engine Settings */}
      {settingsOpen && (
        <div className="space-y-2.5 rounded-xl border-2 border-ink bg-paper p-3 text-xs">
          <div className="flex items-center justify-between gap-2">
            <span className="font-bold text-soft">Bandit Policy</span>
            <div className="flex items-center gap-1 rounded-full border-2 border-ink bg-white p-0.5">
              {(["linucb", "thompson"] as BanditMode[]).map((mode) => (
                <button
                  key={mode}
                  type="button"
                  onClick={() => onBanditModeChange(mode)}
                  className={`rounded-full px-2.5 py-0.5 text-[11px] font-bold transition ${
                    banditMode === mode
                      ? "bg-ink text-paper"
                      : "text-soft hover:text-ink"
                  }`}
                >
                  {mode === "linucb" ? "LinUCB" : "Thompson"}
                </button>
              ))}
            </div>
          </div>

          <div className="flex items-center justify-between gap-2">
            <span className="font-bold text-soft">Vector Engine</span>
            <div className="flex items-center gap-1 rounded-full border-2 border-ink bg-white p-0.5">
              {(["faiss", "qdrant"] as RetrieverBackend[]).map((backend) => {
                const disabled = backend === "qdrant" && !qdrantReady;
                return (
                  <button
                    key={backend}
                    type="button"
                    disabled={disabled}
                    title={
                      disabled
                        ? "Qdrant server offline (start Docker Compose to enable)"
                        : `Use ${backend.toUpperCase()} retriever`
                    }
                    onClick={() => onRetrieverBackendChange(backend)}
                    className={`rounded-full px-2.5 py-0.5 font-mono text-[11px] font-bold uppercase transition ${
                      retrieverBackend === backend
                        ? "bg-sun text-ink ring-1 ring-ink"
                        : disabled
                          ? "cursor-not-allowed text-muted/60"
                          : "text-soft hover:text-ink"
                    }`}
                  >
                    {backend}
                  </button>
                );
              })}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
