import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { ControlBar } from "./components/ControlBar";
import { FeedPane } from "./components/FeedPane";
import { TelemetryHud } from "./components/TelemetryHud";
import { UmapExplorer } from "./components/UmapExplorer";
import type {
  ActionType,
  BanditMode,
  DomainSummary,
  LatencyTelemetry,
  RecommendedItem,
  RetrieverBackend,
  UserStateResponse,
} from "./types/api";
import { fetchDomains, initSession, rerankSession, sendInteraction } from "./utils/apiClient";
import {
  buildClusterColors,
  fetchUmapBinary,
  parseUmapBinary,
  type ParsedUmapBinary,
} from "./utils/umapBinary";

export function App() {
  const [domains, setDomains] = useState<DomainSummary[]>([]);
  const [activeDomainId, setActiveDomainId] = useState<string>("");
  const [sessionStore, setSessionStore] = useState<string>("redis");
  const [qdrantReady, setQdrantReady] = useState<boolean>(false);

  const [sessionId, setSessionId] = useState<string>("");
  const [recommendations, setRecommendations] = useState<RecommendedItem[]>([]);
  const [candidatesXy, setCandidatesXy] = useState<[number, number][]>([]);
  const [userState, setUserState] = useState<UserStateResponse | null>(null);
  const [telemetry, setTelemetry] = useState<LatencyTelemetry | null>(null);
  const [e2eMs, setE2eMs] = useState<number | null>(null);

  const [alpha, setAlpha] = useState<number>(0.5);
  const [banditMode, setBanditMode] = useState<BanditMode>("linucb");
  const [retrieverBackend, setRetrieverBackend] = useState<RetrieverBackend>("faiss");
  const [activeCategory, setActiveCategory] = useState<string | null>(null);

  const [umapData, setUmapData] = useState<ParsedUmapBinary | null>(null);
  const [umapProgress, setUmapProgress] = useState<number>(0);
  const [hoveredFeedItem, setHoveredFeedItem] = useState<RecommendedItem | null>(null);
  const [isBusy, setIsBusy] = useState<boolean>(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const rerankTimerRef = useRef<number | null>(null);

  const activeDomain = useMemo(
    () => domains.find((d) => d.domain_id === activeDomainId) ?? null,
    [domains, activeDomainId]
  );

  // Load domain list on initial mount.
  useEffect(() => {
    let cancelled = false;
    fetchDomains()
      .then((res) => {
        if (cancelled) return;
        setDomains(res.domains);
        setSessionStore(res.session_store);
        setQdrantReady(res.qdrant_ready);
        setRetrieverBackend(
          res.default_retriever === "qdrant" && res.qdrant_ready ? "qdrant" : "faiss"
        );
        if (res.domains.length > 0) {
          setActiveDomainId(res.domains[0].domain_id);
        }
      })
      .catch((err) => {
        if (!cancelled) setErrorMsg(err instanceof Error ? err.message : String(err));
      });
    return () => {
      cancelled = true;
    };
  }, []);

  // Load binary UMAP points & initialize session whenever activeDomain changes.
  useEffect(() => {
    if (!activeDomain) return;
    const ctrl = new AbortController();
    setUmapData(null);
    setUmapProgress(0);
    setActiveCategory(null);
    setErrorMsg(null);

    fetchUmapBinary(activeDomain.umap_bin_url, setUmapProgress, ctrl.signal)
      .then((buf) => {
        if (ctrl.signal.aborted) return;
        const parsed = parseUmapBinary(buf, activeDomain.clusters, null);
        setUmapData(parsed);
      })
      .catch((err) => {
        if (!ctrl.signal.aborted) {
          setErrorMsg(err instanceof Error ? err.message : String(err));
        }
      });

    initSession({
      domain: activeDomain.domain_id,
      retriever_backend: retrieverBackend,
    })
      .then(({ data, e2eMs: ms }) => {
        if (ctrl.signal.aborted) return;
        setSessionId(data.session_id);
        setRecommendations(data.recommendations);
        setCandidatesXy(data.candidates_xy);
        setUserState(data.user_state);
        setTelemetry(data.telemetry);
        setE2eMs(ms);
      })
      .catch((err) => {
        if (!ctrl.signal.aborted) {
          setErrorMsg(err instanceof Error ? err.message : String(err));
        }
      });

    return () => ctrl.abort();
  }, [activeDomain]); // eslint-disable-line react-hooks/exhaustive-deps

  // Recolor 1M UMAP buffer in-place whenever activeCategory changes.
  useEffect(() => {
    if (!umapData || !activeDomain) return;
    const updatedColors = buildClusterColors(
      umapData.clusterIds,
      activeDomain.clusters,
      activeCategory
    );
    setUmapData((prev) => (prev ? { ...prev, colors: updatedColors } : null));
  }, [activeCategory, activeDomain]); // eslint-disable-line react-hooks/exhaustive-deps

  const triggerRerank = useCallback(
    (
      nextAlpha: number,
      nextMode: BanditMode,
      nextBackend: RetrieverBackend,
      nextCat: string | null
    ) => {
      if (!activeDomainId || !sessionId) return;
      if (rerankTimerRef.current) window.clearTimeout(rerankTimerRef.current);
      rerankTimerRef.current = window.setTimeout(async () => {
        setIsBusy(true);
        try {
          const { data, e2eMs: ms } = await rerankSession({
            domain: activeDomainId,
            session_id: sessionId,
            alpha: nextAlpha,
            bandit_mode: nextMode,
            retriever_backend: nextBackend,
            category_filter: nextCat,
          });
          setRecommendations(data.recommendations);
          setCandidatesXy(data.candidates_xy);
          setUserState(data.user_state);
          setTelemetry(data.telemetry);
          setE2eMs(ms);
        } catch (err) {
          setErrorMsg(err instanceof Error ? err.message : String(err));
        } finally {
          setIsBusy(false);
        }
      }, 60);
    },
    [activeDomainId, sessionId]
  );

  const handleInteract = useCallback(
    async (itemId: number, action: ActionType) => {
      if (!activeDomainId || !sessionId) return;
      setIsBusy(true);
      setErrorMsg(null);
      try {
        const { data, e2eMs: ms } = await sendInteraction({
          domain: activeDomainId,
          session_id: sessionId,
          item_id: itemId,
          action,
          alpha,
          bandit_mode: banditMode,
          retriever_backend: retrieverBackend,
          category_filter: activeCategory,
        });
        setRecommendations(data.recommendations);
        setCandidatesXy(data.candidates_xy);
        setUserState(data.user_state);
        setTelemetry(data.telemetry);
        setE2eMs(ms);
      } catch (err) {
        setErrorMsg(err instanceof Error ? err.message : String(err));
      } finally {
        setIsBusy(false);
      }
    },
    [activeDomainId, sessionId, alpha, banditMode, retrieverBackend, activeCategory]
  );

  const handleResetSession = useCallback(async () => {
    if (!activeDomainId) return;
    setIsBusy(true);
    setErrorMsg(null);
    setActiveCategory(null);
    try {
      const { data, e2eMs: ms } = await initSession({
        domain: activeDomainId,
        retriever_backend: retrieverBackend,
      });
      setSessionId(data.session_id);
      setRecommendations(data.recommendations);
      setCandidatesXy(data.candidates_xy);
      setUserState(data.user_state);
      setTelemetry(data.telemetry);
      setE2eMs(ms);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setIsBusy(false);
    }
  }, [activeDomainId, retrieverBackend]);

  const handleAlphaChange = (nextAlpha: number) => {
    setAlpha(nextAlpha);
    triggerRerank(nextAlpha, banditMode, retrieverBackend, activeCategory);
  };

  const handleBanditModeChange = (nextMode: BanditMode) => {
    setBanditMode(nextMode);
    triggerRerank(alpha, nextMode, retrieverBackend, activeCategory);
  };

  const handleBackendChange = (nextBackend: RetrieverBackend) => {
    setRetrieverBackend(nextBackend);
    triggerRerank(alpha, banditMode, nextBackend, activeCategory);
  };

  const handleToggleCategory = (cat: string) => {
    const nextCat = activeCategory === cat ? null : cat;
    setActiveCategory(nextCat);
    triggerRerank(alpha, banditMode, retrieverBackend, nextCat);
  };

  return (
    <div className="flex h-screen w-screen flex-col overflow-hidden bg-paper text-ink">
      <TelemetryHud
        domains={domains}
        activeDomain={activeDomain}
        onSelectDomain={setActiveDomainId}
        telemetry={telemetry}
        e2eMs={e2eMs}
        sessionStore={sessionStore}
        isBusy={isBusy}
        onResetSession={handleResetSession}
      />

      {errorMsg && (
        <div className="mx-4 mt-2 flex items-center justify-between rounded-xl border-2 border-ink bg-rose px-4 py-2 text-xs font-semibold text-ink shadow-hard-sm lg:mx-6">
          <span>{errorMsg}</span>
          <button
            type="button"
            onClick={() => setErrorMsg(null)}
            className="font-bold text-accent hover:underline"
          >
            Dismiss
          </button>
        </div>
      )}

      <main className="flex min-h-0 flex-1 flex-col gap-4 p-3 md:flex-row lg:p-5">
        {/* Left Pane: Controls + Ranked Top-20 Feed */}
        <section className="ink-card flex h-[48%] w-full flex-col overflow-hidden md:h-full md:w-[430px] md:shrink-0 lg:w-[470px]">
          <ControlBar
            alpha={alpha}
            onAlphaChange={handleAlphaChange}
            banditMode={banditMode}
            onBanditModeChange={handleBanditModeChange}
            retrieverBackend={retrieverBackend}
            onRetrieverBackendChange={handleBackendChange}
            qdrantReady={qdrantReady}
            numInteractions={userState?.num_interactions ?? 0}
            activeCategory={activeCategory}
            onClearCategory={() => {
              setActiveCategory(null);
              triggerRerank(alpha, banditMode, retrieverBackend, null);
            }}
          />
          <FeedPane
            recommendations={recommendations}
            clusters={activeDomain?.clusters ?? []}
            onInteract={handleInteract}
            onHoverItem={setHoveredFeedItem}
            isBusy={isBusy}
          />
        </section>

        {/* Right Pane: Live 1M-Point WebGL2 UMAP Explorer */}
        <section className="relative min-h-0 flex-1">
          <UmapExplorer
            domainId={activeDomainId || "music_1m"}
            domainCount={activeDomain?.num_items ?? 1_000_000}
            umapData={umapData}
            loadProgress={umapProgress}
            clusters={activeDomain?.clusters ?? []}
            activeCategory={activeCategory}
            onToggleCategory={handleToggleCategory}
            candidatesXy={candidatesXy}
            recommendations={recommendations}
            userState={userState}
            hoveredFeedItem={hoveredFeedItem}
            onInteract={handleInteract}
          />
        </section>
      </main>
    </div>
  );
}

export default App;
