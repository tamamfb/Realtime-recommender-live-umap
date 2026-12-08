import { Heart, MousePointerClick, SkipForward, Sparkles } from "lucide-react";
import type { ActionType, ClusterInfo, RecommendedItem } from "../types/api";

interface FeedPaneProps {
  recommendations: RecommendedItem[];
  clusters: ClusterInfo[];
  onInteract: (itemId: number, action: ActionType) => void;
  onHoverItem: (item: RecommendedItem | null) => void;
  isBusy: boolean;
}

export function FeedPane({
  recommendations,
  clusters,
  onInteract,
  onHoverItem,
  isBusy,
}: FeedPaneProps) {
  const colorByCluster = new Map<number, string>();
  for (const c of clusters) {
    colorByCluster.set(c.cluster_id, c.color_hex);
  }

  return (
    <div className="flex-1 space-y-3 overflow-y-auto bg-paper p-3.5">
      {recommendations.length === 0 ? (
        <div className="rounded-2xl border-2 border-dashed border-ink/30 bg-white p-8 text-center">
          <p className="font-display text-base font-black text-ink">Warming up recommendations…</p>
          <p className="mt-1 text-xs text-soft">Fetching catalog vectors and metadata.</p>
        </div>
      ) : (
        recommendations.map((item, idx) => {
          const clusterColor = colorByCluster.get(item.cluster_id) ?? "#FFD94A";
          const isSurprise = item.badge === "explore";
          return (
            <article
              key={item.item_id}
              onMouseEnter={() => onHoverItem(item)}
              onMouseLeave={() => onHoverItem(null)}
              className="group rounded-2xl border-2 border-ink bg-white p-3.5 shadow-hard-sm transition-[transform,box-shadow] duration-200 hover:-translate-y-0.5 hover:shadow-hard"
            >
              {/* Top Row: Rank + Title + Sticker Badge */}
              <div className="flex items-start justify-between gap-2.5">
                <div className="min-w-0 flex-1">
                  <div className="flex items-center gap-2">
                    <span className="inline-flex h-6 min-w-[26px] items-center justify-center rounded-full border-[1.5px] border-ink bg-paper px-1.5 font-display text-[11px] font-black text-ink">
                      #{idx + 1}
                    </span>
                    <span
                      className="h-3 w-3 shrink-0 rounded-full border-[1.5px] border-ink"
                      style={{ backgroundColor: clusterColor }}
                    />
                    <h3 className="truncate text-[15px] font-bold text-ink">{item.title}</h3>
                  </div>
                  <p className="mt-1 truncate pl-9 text-xs font-medium text-soft">
                    {item.subtitle}
                  </p>
                </div>

                <span
                  className={`inline-flex shrink-0 items-center gap-1 rounded-full border-[1.5px] border-ink px-2.5 py-0.5 text-[11px] font-bold shadow-[2px_2px_0_#141414] ${
                    isSurprise ? "bg-sun text-ink" : "bg-sky text-ink"
                  }`}
                >
                  {isSurprise && <Sparkles className="h-3 w-3" strokeWidth={2.3} />}
                  {isSurprise ? "Surprise" : "Match"}
                </span>
              </div>

              {/* Bottom Row: Category Chip + Tactile Action Pills */}
              <div className="mt-3 flex items-center justify-between gap-2 pl-9">
                <span className="truncate rounded-full border-[1.5px] border-ink/75 bg-paper px-2.5 py-0.5 text-[11px] font-semibold text-ink">
                  {item.primary_category}
                </span>

                <div className="flex shrink-0 items-center gap-1.5">
                  <button
                    type="button"
                    disabled={isBusy}
                    onClick={() => onInteract(item.item_id, "like")}
                    title="Like this item"
                    className="btn-pill h-8 bg-rose px-3 text-xs text-ink shadow-[0_2px_0_#141414] disabled:opacity-50"
                  >
                    <Heart className="h-3.5 w-3.5 fill-accent text-ink" strokeWidth={2.2} />
                    Like
                  </button>
                  <button
                    type="button"
                    disabled={isBusy}
                    onClick={() => onInteract(item.item_id, "click")}
                    title="Pick / inspect this item"
                    className="btn-pill h-8 bg-paper px-3 text-xs text-ink shadow-[0_2px_0_#141414] hover:bg-sun disabled:opacity-50"
                  >
                    <MousePointerClick className="h-3.5 w-3.5" strokeWidth={2.2} />
                    Pick
                  </button>
                  <button
                    type="button"
                    disabled={isBusy}
                    onClick={() => onInteract(item.item_id, "skip")}
                    title="Skip (steer away from similar)"
                    className="btn-pill h-8 border-ink/40 bg-white px-2.5 text-xs text-soft hover:border-ink hover:text-ink disabled:opacity-50"
                  >
                    <SkipForward className="h-3.5 w-3.5" strokeWidth={2.2} />
                  </button>
                </div>
              </div>
            </article>
          );
        })
      )}
    </div>
  );
}
