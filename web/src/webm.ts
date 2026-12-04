/**
 * A minimal WebM (Matroska) writer for one video track of encoded chunks
 * from WebCodecs, kept in memory and written once at the end, so every size
 * is known: EBML header, then a Segment with Info (duration), Tracks, and
 * Clusters of SimpleBlocks (a new cluster at each key frame, and at least
 * every 30 s so block times fit in 16 bits), then Cues for seeking.
 */

type Bytes = Uint8Array<ArrayBuffer>;

const ID = {
  EBML: 0x1a45dfa3,
  EBMLVersion: 0x4286,
  EBMLReadVersion: 0x42f7,
  EBMLMaxIDLength: 0x42f2,
  EBMLMaxSizeLength: 0x42f3,
  DocType: 0x4282,
  DocTypeVersion: 0x4287,
  DocTypeReadVersion: 0x4285,
  Segment: 0x18538067,
  Info: 0x1549a966,
  TimecodeScale: 0x2ad7b1,
  Duration: 0x4489,
  MuxingApp: 0x4d80,
  WritingApp: 0x5741,
  Tracks: 0x1654ae6b,
  TrackEntry: 0xae,
  TrackNumber: 0xd7,
  TrackUID: 0x73c5,
  TrackType: 0x83,
  CodecID: 0x86,
  Video: 0xe0,
  PixelWidth: 0xb0,
  PixelHeight: 0xba,
  Cluster: 0x1f43b675,
  Timecode: 0xe7,
  SimpleBlock: 0xa3,
  Cues: 0x1c53bb6b,
  CuePoint: 0xbb,
  CueTime: 0xb3,
  CueTrackPositions: 0xb7,
  CueTrack: 0xf7,
  CueClusterPosition: 0xf1,
} as const;

function concat(parts: Bytes[]): Bytes {
  const out = new Uint8Array(parts.reduce((n, p) => n + p.length, 0));
  let o = 0;
  for (const p of parts) {
    out.set(p, o);
    o += p.length;
  }
  return out;
}

/** An element ID as written (its bytes already carry the length marker). */
function idBytes(id: number): Bytes {
  const out = [];
  for (let v = id; v > 0; v = Math.floor(v / 256)) out.unshift(v & 0xff);
  return new Uint8Array(out);
}

/** A data size as an EBML variable-length integer (1–8 bytes). */
function sizeBytes(n: number): Bytes {
  for (let len = 1; len <= 8; len++) {
    if (n < 2 ** (7 * len) - 1) {
      const out = new Uint8Array(len);
      let v = n;
      for (let i = len - 1; i >= 0; i--) {
        out[i] = v % 256;
        v = Math.floor(v / 256);
      }
      out[0] |= 1 << (8 - len);
      return out;
    }
  }
  throw new Error("element too large");
}

function element(id: number, data: Bytes | Bytes[]): Bytes {
  const body = Array.isArray(data) ? concat(data) : data;
  return concat([idBytes(id), sizeBytes(body.length), body]);
}

function uint(id: number, v: number): Bytes {
  const out = [];
  let x = v;
  do {
    out.unshift(x % 256);
    x = Math.floor(x / 256);
  } while (x > 0);
  return element(id, new Uint8Array(out));
}

function float(id: number, v: number): Bytes {
  const b = new Uint8Array(8);
  new DataView(b.buffer).setFloat64(0, v);
  return element(id, b);
}

function text(id: number, s: string): Bytes {
  return element(id, new TextEncoder().encode(s));
}

interface Frame {
  data: Bytes;
  /** Milliseconds. */
  time: number;
  key: boolean;
}

export class WebmWriter {
  private frames: Frame[] = [];

  /** `codec`: Matroska codec ID, "V_VP9" or "V_VP8". */
  constructor(
    private readonly width: number,
    private readonly height: number,
    private readonly codec: string,
  ) {}

  add(chunk: EncodedVideoChunk) {
    const data = new Uint8Array(chunk.byteLength);
    chunk.copyTo(data);
    this.frames.push({ data, time: chunk.timestamp / 1000, key: chunk.type === "key" });
  }

  get frameCount(): number {
    return this.frames.length;
  }

  /** The finished file. `duration`: milliseconds. */
  finish(duration: number): Blob {
    const header = element(ID.EBML, [
      uint(ID.EBMLVersion, 1),
      uint(ID.EBMLReadVersion, 1),
      uint(ID.EBMLMaxIDLength, 4),
      uint(ID.EBMLMaxSizeLength, 8),
      text(ID.DocType, "webm"),
      uint(ID.DocTypeVersion, 4),
      uint(ID.DocTypeReadVersion, 2),
    ]);
    const info = element(ID.Info, [
      uint(ID.TimecodeScale, 1_000_000), // 1 ms
      float(ID.Duration, duration),
      text(ID.MuxingApp, "astrophysics-sandbox"),
      text(ID.WritingApp, "astrophysics-sandbox"),
    ]);
    const tracks = element(ID.Tracks, [
      element(ID.TrackEntry, [
        uint(ID.TrackNumber, 1),
        uint(ID.TrackUID, 1),
        uint(ID.TrackType, 1), // video
        text(ID.CodecID, this.codec),
        element(ID.Video, [uint(ID.PixelWidth, this.width), uint(ID.PixelHeight, this.height)]),
      ]),
    ]);

    // Clusters, remembering where each starts relative to the segment data.
    const clusters: Bytes[] = [];
    const cues: { time: number; position: number }[] = [];
    let offset = info.length + tracks.length;
    let start = 0;
    let blocks: Bytes[] = [];
    const flush = () => {
      if (blocks.length === 0) return;
      const cluster = element(ID.Cluster, [uint(ID.Timecode, start), ...blocks]);
      cues.push({ time: start, position: offset });
      clusters.push(cluster);
      offset += cluster.length;
      blocks = [];
    };
    for (const f of this.frames) {
      const t = Math.round(f.time);
      if (blocks.length === 0 || f.key || t - start > 30_000) {
        flush();
        start = t;
      }
      const head = new Uint8Array(4);
      head[0] = 0x81; // track 1
      new DataView(head.buffer).setInt16(1, t - start);
      head[3] = f.key ? 0x80 : 0;
      blocks.push(element(ID.SimpleBlock, [head, f.data]));
    }
    flush();
    const cueElement = element(
      ID.Cues,
      cues.map((c) =>
        element(ID.CuePoint, [
          uint(ID.CueTime, c.time),
          element(ID.CueTrackPositions, [uint(ID.CueTrack, 1), uint(ID.CueClusterPosition, c.position)]),
        ]),
      ),
    );
    // The segment is handed to the Blob in parts, so the video isn't copied again.
    const parts = [info, tracks, ...clusters, cueElement];
    const length = parts.reduce((n, p) => n + p.length, 0);
    return new Blob([header, idBytes(ID.Segment), sizeBytes(length), ...parts], { type: "video/webm" });
  }
}
