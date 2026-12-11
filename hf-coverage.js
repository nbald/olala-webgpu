// Coordinates within an eight-MiB tile. Its segment list is sorted and disjoint.
// The optional third field references a range written by an older browser build.
export const TILE_BYTES = 8 * 1024 ** 2;

export function missingSegments(from, to, segments) {
  let at = from;
  const gaps = [];
  for (const [lo, hi] of segments) {
    if (hi <= at) continue;
    if (lo >= to) break;
    if (lo > at) gaps.push([at, lo]);
    at = Math.max(at, hi);
  }
  if (at < to) gaps.push([at, to]);
  return gaps;
}

export function segmentBytes(segments) {
  return segments.reduce((sum, [lo, hi]) => sum + hi - lo, 0);
}

export function tileSize(total, id) {
  return Math.min(TILE_BYTES, total - id * TILE_BYTES);
}

export function* tilesFor(start, size) {
  const end = start + size;
  for (let at = start; at < end; ) {
    const id = Math.floor(at / TILE_BYTES),
      base = id * TILE_BYTES;
    const next = Math.min(end, base + TILE_BYTES);
    yield { id, base, lo: at - base, hi: next - base };
    at = next;
  }
}
