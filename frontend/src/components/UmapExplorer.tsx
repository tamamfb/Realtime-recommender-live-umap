import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { OrthographicView, type PickingInfo } from "@deck.gl/core";
import { PathLayer, ScatterplotLayer } from "@deck.gl/layers";
import DeckGL from "@deck.gl/react";
import { Crosshair, Filter } from "lucide-react";
import type {
  ActionType,
  ClusterInfo,
  ItemDetailResponse,
  RecommendedItem,
  UserStateResponse,
} from "../types/api";
import { fetchItemDetail } from "../utils/apiClient";
import type { ParsedUmapBinary } from "../utils/umapBinary";

interface UmapExplorerProps {
  domainId: string;
  domainCount: number;
  umapData: ParsedUmapBinary | null;
  loadProgress: number;
  clusters: ClusterInfo[];
  activeCategory: string | null;
  onToggleCategory: (category: string) => void;
  candidatesXy: [number, number][];
  recommendations: RecommendedItem[];
  userState: UserStateResponse | null;
  hoveredFeedItem: RecommendedItem | null;
  onInteract: (itemId: number, action: ActionType) => void;
}

interface OrthoViewState {
  target: [number, number, number];
  zoom: number;
}

const INITIAL_VIEW_STATE: OrthoViewState = {
  target: [0, 0, 0],
  zoom: 8.2,
};

const ORTHO_VIEW = new OrthographicView({ id: "ortho", controller: true });

export function UmapExplorer({
  domainId,
  domainCount,
  umapData,
  loadProgress,
  clusters,
  activeCategory,
  onToggleCategory,
  candidatesXy,
  recommendations,
  userState,
  hoveredFeedItem,
  onInteract,
}: UmapExplorerProps) {
  const [viewState, setViewState] = useState<OrthoViewState>(INITIAL_VIEW_STATE);
  const [topicsOpen, setTopicsOpen] = useState<boolean>(false);
  const [tooltip, setTooltip] = useState<{
    x: number;
    y: number;
    item: ItemDetailResponse;
  } | null>(null);

  const hoverTimerRef = useRef<number | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    return () => {
      if (hoverTimerRef.current) window.clearTimeout(hoverTimerRef.current);
      abortRef.current?.abort();
    };
  }, []);

  const handleCatalogHover = useCallback(
    (info: PickingInfo) => {
      if (hoverTimerRef.current) window.clearTimeout(hoverTimerRef.current);
      if (!info.picked || info.index < 0) {
        abortRef.current?.abort();
        setTooltip(null);
        return;
      }
      const itemId = info.index;
      const sx = info.x;
      const sy = info.y;
      hoverTimerRef.current = window.setTimeout(async () => {
        abortRef.current?.abort();
        const ctrl = new AbortController();
        abortRef.current = ctrl;
        try {
          const detail = await fetchItemDetail(domainId, itemId, ctrl.signal);
          setTooltip({ x: sx, y: sy, item: detail });
        } catch {
          // Ignore aborted hover lookups.
        }
      }, 90);
    },
    [domainId]
  );

  const handleCatalogClick = useCallback(
    (info: PickingInfo) => {
      if (!info.picked || info.index < 0) return;
      onInteract(info.index, "click");
    },
    [onInteract]
  );

  const trajectoryPathData = useMemo(() => {
    if (!userState || userState.trajectory.length < 2) return [];
    return [{ path: userState.trajectory.map((p) => [p.x, p.y] as [number, number]) }];
  }, [userState]);

  const layers = useMemo(() => {
    const result = [];

    if (umapData) {
      result.push(
        new ScatterplotLayer({
          id: "base-catalog-1m",
          data: {
            length: umapData.numPoints,
            attributes: {
              getPosition: { value: umapData.positions, size: 2 },
              getFillColor: { value: umapData.colors, size: 4 },
            },
          },
          pickable: true,
          radiusUnits: "pixels",
          getRadius: 1.7,
          radiusMinPixels: 1.2,
          radiusMaxPixels: 3.6,
          onHover: handleCatalogHover,
          onClick: handleCatalogClick,
          updateTriggers: {
            getFillColor: [activeCategory, domainId, umapData.colors],
          },
        })
      );
    }

    if (candidatesXy.length > 0) {
      result.push(
        new ScatterplotLayer<[number, number]>({
          id: "ann-candidates-200",
          data: candidatesXy,
          getPosition: (d) => d,
          getFillColor: [14, 165, 233, 85],
          radiusUnits: "pixels",
          getRadius: 5,
          pickable: false,
        })
      );
    }

    if (recommendations.length > 0) {
      result.push(
        new ScatterplotLayer<RecommendedItem>({
          id: "top20-recs",
          data: recommendations,
          getPosition: (d) => d.umap_xy,
          getFillColor: (d) =>
            d.badge === "explore" ? [255, 217, 74, 245] : [56, 189, 248, 245],
          getLineColor: (d) =>
            hoveredFeedItem?.item_id === d.item_id ? [232, 64, 42, 255] : [20, 20, 20, 255],
          stroked: true,
          lineWidthUnits: "pixels",
          getLineWidth: (d) => (hoveredFeedItem?.item_id === d.item_id ? 3 : 2),
          radiusUnits: "pixels",
          getRadius: (d) => (hoveredFeedItem?.item_id === d.item_id ? 12 : 8),
          pickable: true,
          onClick: (info) => {
            const obj = info.object as RecommendedItem | undefined;
            if (obj) onInteract(obj.item_id, "click");
          },
          updateTriggers: {
            getRadius: [hoveredFeedItem?.item_id],
            getLineColor: [hoveredFeedItem?.item_id],
            getLineWidth: [hoveredFeedItem?.item_id],
          },
        })
      );
    }

    if (trajectoryPathData.length > 0) {
      result.push(
        new PathLayer<{ path: [number, number][] }>({
          id: "user-trajectory-path",
          data: trajectoryPathData,
          getPath: (d) => d.path,
          getColor: [20, 20, 20, 235],
          getWidth: 3,
          widthUnits: "pixels",
          rounded: true,
        })
      );
    }

    if (userState && userState.trajectory.length > 0) {
      result.push(
        new ScatterplotLayer({
          id: "user-trajectory-nodes",
          data: userState.trajectory,
          getPosition: (d) => [d.x, d.y],
          getFillColor: [255, 251, 240, 255],
          getLineColor: [20, 20, 20, 255],
          stroked: true,
          lineWidthUnits: "pixels",
          getLineWidth: 2,
          radiusUnits: "pixels",
          getRadius: 4.5,
        }),
        new ScatterplotLayer({
          id: "user-live-beacon",
          data: [userState.umap_xy],
          getPosition: (d) => d,
          getFillColor: [232, 64, 42, 255],
          getLineColor: [20, 20, 20, 255],
          stroked: true,
          lineWidthUnits: "pixels",
          getLineWidth: 3.5,
          radiusUnits: "pixels",
          getRadius: 11,
        })
      );
    }

    return result;
  }, [
    umapData,
    activeCategory,
    domainId,
    candidatesXy,
    recommendations,
    hoveredFeedItem,
    trajectoryPathData,
    userState,
    handleCatalogHover,
    handleCatalogClick,
    onInteract,
  ]);

  return (
    <div className="relative h-full w-full overflow-hidden rounded-[20px] border-[2.5px] border-ink bg-map shadow-hard">
      <DeckGL
        views={ORTHO_VIEW}
        viewState={viewState}
        onViewStateChange={({ viewState: next }) => setViewState(next as OrthoViewState)}
        layers={layers}
        getCursor={({ isHovering }) => (isHovering ? "pointer" : "grab")}
      />

      {/* Binary UMAP loading overlay */}
      {!umapData && (
        <div className="pointer-events-none absolute inset-0 flex items-center justify-center bg-map/85 backdrop-blur-sm">
          <div className="rounded-2xl border-[2.5px] border-ink bg-white px-6 py-4 text-center shadow-hard">
            <p className="font-display text-sm font-black text-ink">
              Loading {domainCount.toLocaleString()} Vector Map…
            </p>
            <div className="mt-2.5 h-2.5 w-56 overflow-hidden rounded-full border-2 border-ink bg-paper">
              <div
                className="h-full bg-sun transition-all"
                style={{ width: `${loadProgress}%` }}
              />
            </div>
            <p className="mt-1.5 font-mono text-xs font-bold text-ink">{loadProgress}%</p>
          </div>
        </div>
      )}

      {/* Top-Left: Editorial Label Sticker + Compact Legend */}
      <div className="pointer-events-none absolute left-3.5 top-3.5 flex flex-wrap items-center gap-2">
        <span className="label-chip bg-sun shadow-[2px_2px_0_#141414]">
          {domainCount.toLocaleString()} Vector Map
        </span>

        <div className="hidden items-center gap-3 rounded-full border-2 border-ink bg-white/95 px-3 py-1 text-[11px] font-bold text-ink shadow-[2px_2px_0_#141414] sm:flex">
          <span className="flex items-center gap-1.5">
            <span className="h-3 w-3 rounded-full border-2 border-ink bg-accent" />
            You
          </span>
          <span className="flex items-center gap-1.5">
            <span className="h-3 w-3 rounded-full border-[1.5px] border-ink bg-sky" />
            Match
          </span>
          <span className="flex items-center gap-1.5">
            <span className="h-3 w-3 rounded-full border-[1.5px] border-ink bg-sun" />
            Surprise
          </span>
        </div>
      </div>

      {/* Top-Right: Reset View */}
      <button
        type="button"
        onClick={() => setViewState({ ...INITIAL_VIEW_STATE })}
        className="btn-pill absolute right-3.5 top-3.5 h-9 bg-white px-3 text-xs text-ink shadow-lift-sm hover:bg-sun"
      >
        <Crosshair className="h-3.5 w-3.5" strokeWidth={2.3} />
        Reset View
      </button>

      {/* Bottom-Left: Collapsible Topic Filter Tray */}
      <div className="absolute bottom-3.5 left-3.5 flex flex-col items-start gap-2">
        {topicsOpen && (
          <div className="max-w-md rounded-2xl border-[2.5px] border-ink bg-paper/95 p-3 shadow-hard-sm backdrop-blur-sm">
            <div className="mb-2 flex items-center justify-between text-[11px] font-bold uppercase tracking-wider text-soft">
              <span>Click a cluster to filter</span>
              {activeCategory && (
                <button
                  type="button"
                  onClick={() => onToggleCategory(activeCategory)}
                  className="text-accent hover:underline"
                >
                  Clear
                </button>
              )}
            </div>
            <div className="flex flex-wrap gap-1.5">
              {clusters
                .filter((c) => c.count > 0)
                .map((c) => {
                  const selected = activeCategory === c.name;
                  return (
                    <button
                      key={c.cluster_id}
                      type="button"
                      onClick={() => onToggleCategory(c.name)}
                      className={`inline-flex items-center gap-1.5 rounded-full border-[1.5px] border-ink px-2.5 py-0.5 text-[11px] font-bold transition ${
                        selected
                          ? "bg-ink text-paper shadow-[2px_2px_0_#E8402A]"
                          : "bg-white text-ink hover:bg-sun/60"
                      }`}
                    >
                      <span
                        className="h-2.5 w-2.5 rounded-full border border-ink"
                        style={{ backgroundColor: c.color_hex }}
                      />
                      {c.name}
                    </button>
                  );
                })}
            </div>
          </div>
        )}

        <button
          type="button"
          onClick={() => setTopicsOpen((o) => !o)}
          aria-expanded={topicsOpen}
          className={`btn-pill h-9 px-3.5 text-xs ${
            topicsOpen || activeCategory
              ? "bg-ink text-paper shadow-[0_3px_0_#E8402A]"
              : "bg-white text-ink shadow-lift-sm hover:bg-sun"
          }`}
        >
          <Filter className="h-3.5 w-3.5" strokeWidth={2.3} />
          {activeCategory ? `Topic: ${activeCategory}` : "Filter Topics"}
        </button>
      </div>

      {/* Hover Tooltip */}
      {tooltip && (
        <div
          className="pointer-events-none absolute z-20 max-w-xs rounded-xl border-2 border-ink bg-white px-3 py-2 shadow-hard-sm"
          style={{
            left: Math.min(tooltip.x + 14, window.innerWidth - 280),
            top: Math.max(tooltip.y - 12, 12),
          }}
        >
          <p className="truncate text-xs font-bold text-ink">{tooltip.item.title}</p>
          <p className="truncate text-[11px] font-medium text-soft">{tooltip.item.subtitle}</p>
          <div className="mt-1.5 flex items-center gap-2 text-[10px]">
            <span className="rounded-full border border-ink bg-sun px-2 py-0.5 font-bold text-ink">
              {tooltip.item.primary_category}
            </span>
            <span className="font-mono font-semibold text-muted">Click point to pick</span>
          </div>
        </div>
      )}
    </div>
  );
}
