import type { ClusterInfo } from "../types/api";

export interface ParsedUmapBinary {
  numPoints: number;
  numClusters: number;
  positions: Float32Array; // length = numPoints * 2
  clusterIds: Uint8Array; // length = numPoints
  colors: Uint8Array; // RGBA, length = numPoints * 4
}

const API_BASE = (import.meta.env.VITE_API_BASE as string | undefined) ?? "";

function hexToRgb(hex: string): [number, number, number] {
  const clean = hex.startsWith("#") ? hex.slice(1) : hex;
  if (clean.length !== 6) return [100, 116, 139];
  const r = parseInt(clean.slice(0, 2), 16);
  const g = parseInt(clean.slice(2, 4), 16);
  const b = parseInt(clean.slice(4, 6), 16);
  return [
    Number.isFinite(r) ? r : 100,
    Number.isFinite(g) ? g : 116,
    Number.isFinite(b) ? b : 139,
  ];
}

// Slightly deepen bright pastels so points pop cleanly against warm light parchment (#FFF4D6).
function adjustForLightPaper(r: number, g: number, b: number): [number, number, number] {
  const lum = (0.299 * r + 0.587 * g + 0.114 * b) / 255;
  if (lum > 0.72) {
    return [Math.round(r * 0.76), Math.round(g * 0.72), Math.round(b * 0.72)];
  }
  return [Math.round(r * 0.92), Math.round(g * 0.92), Math.round(b * 0.92)];
}

export function buildClusterColors(
  clusterIds: Uint8Array,
  clusters: ClusterInfo[],
  activeCategory: string | null
): Uint8Array {
  const n = clusterIds.length;
  const rgba = new Uint8Array(n * 4);

  const paletteR = new Uint8Array(256).fill(110);
  const paletteG = new Uint8Array(256).fill(118);
  const paletteB = new Uint8Array(256).fill(130);
  let activeClusterId = -1;

  for (const c of clusters) {
    const [rawR, rawG, rawB] = hexToRgb(c.color_hex);
    const [r, g, b] = adjustForLightPaper(rawR, rawG, rawB);
    paletteR[c.cluster_id] = r;
    paletteG[c.cluster_id] = g;
    paletteB[c.cluster_id] = b;
    if (activeCategory && c.name === activeCategory) {
      activeClusterId = c.cluster_id;
    }
  }

  for (let i = 0; i < n; i++) {
    const cid = clusterIds[i];
    const base = i * 4;
    rgba[base] = paletteR[cid];
    rgba[base + 1] = paletteG[cid];
    rgba[base + 2] = paletteB[cid];
    if (activeClusterId >= 0) {
      rgba[base + 3] = cid === activeClusterId ? 225 : 22;
    } else {
      rgba[base + 3] = 175;
    }
  }
  return rgba;
}

export function parseUmapBinary(
  buffer: ArrayBuffer,
  clusters: ClusterInfo[],
  activeCategory: string | null
): ParsedUmapBinary {
  if (buffer.byteLength < 16) {
    throw new Error("Invalid umap_points.bin: buffer shorter than 16 bytes.");
  }
  const view = new DataView(buffer);
  const magic = String.fromCharCode(
    view.getUint8(0),
    view.getUint8(1),
    view.getUint8(2),
    view.getUint8(3)
  );
  if (magic !== "UMAP") {
    throw new Error(`Invalid umap_points.bin magic: '${magic}'`);
  }
  const version = view.getUint32(4, true);
  if (version !== 1) {
    throw new Error(`Unsupported umap_points.bin version: ${version}`);
  }
  const numPoints = view.getUint32(8, true);
  const numClusters = view.getUint32(12, true);
  const expectedBytes = 16 + numPoints * 9;
  if (buffer.byteLength < expectedBytes) {
    throw new Error(
      `Truncated umap_points.bin: expected ${expectedBytes} bytes, got ${buffer.byteLength}`
    );
  }

  const positions = new Float32Array(buffer, 16, numPoints * 2);
  const clusterIds = new Uint8Array(buffer, 16 + numPoints * 8, numPoints);
  const colors = buildClusterColors(clusterIds, clusters, activeCategory);

  return { numPoints, numClusters, positions, clusterIds, colors };
}

export async function fetchUmapBinary(
  url: string,
  onProgress?: (pct: number) => void,
  signal?: AbortSignal
): Promise<ArrayBuffer> {
  const resp = await fetch(`${API_BASE}${url}`, { signal });
  if (!resp.ok) {
    throw new Error(`Failed to fetch UMAP binary (${resp.status})`);
  }
  const totalStr = resp.headers.get("Content-Length");
  const total = totalStr ? parseInt(totalStr, 10) : 0;

  if (!resp.body || !total) {
    const buf = await resp.arrayBuffer();
    onProgress?.(100);
    return buf;
  }

  const reader = resp.body.getReader();
  const chunks: Uint8Array[] = [];
  let received = 0;

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    if (value) {
      chunks.push(value);
      received += value.byteLength;
      onProgress?.(Math.min(99, Math.round((received / total) * 100)));
    }
  }

  const merged = new Uint8Array(received);
  let offset = 0;
  for (const c of chunks) {
    merged.set(c, offset);
    offset += c.byteLength;
  }
  onProgress?.(100);
  return merged.buffer;
}
