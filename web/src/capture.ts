/**
 * Screenshots (PNG) and video (WebM through WebCodecs).
 *
 * A WebGPU canvas holds its image only until the browser presents it, so
 * both read the canvas in the same task that drew it. Video is rendered
 * offline at a fixed time step: each frame advances the scene by exactly
 * 1/fps, whatever the real frame rate, so a recording is reproducible and
 * smooth even when the scene can't run in real time.
 */

import { WebmWriter } from "./webm";

export function download(blob: Blob, name: string) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 10_000);
}

/** A file-name-friendly time stamp, e.g. 2026-12-04_14-03-22. */
export function stamp(): string {
  const d = new Date();
  const p = (n: number) => String(n).padStart(2, "0");
  return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())}_${p(d.getHours())}-${p(d.getMinutes())}-${p(d.getSeconds())}`;
}

/** PNG of the canvas; call right after drawing, in the same task. */
export function snapshot(canvas: HTMLCanvasElement): Promise<Blob> {
  return new Promise((resolve, reject) =>
    canvas.toBlob((b) => (b ? resolve(b) : reject(new Error("could not read the canvas"))), "image/png"),
  );
}

export interface RecordOptions {
  seconds: number;
  fps: number;
  /** Bits per second. */
  bitrate: number;
}

export const canRecord = () => typeof VideoEncoder !== "undefined" && typeof VideoFrame !== "undefined";

/** Codecs to try, best first: WebCodecs codec string and Matroska codec ID. */
const CODECS: [string, string][] = [
  ["vp09.00.10.08", "V_VP9"],
  ["vp8", "V_VP8"],
];

const nextFrame = () => new Promise<number>((resolve) => requestAnimationFrame(resolve));

export class Recording {
  private cancelled = false;

  cancel() {
    this.cancelled = true;
  }

  /**
   * Render `opts.seconds · opts.fps` frames, calling `draw(dt)` to advance
   * and draw each one with dt = 1/fps, and encode them. `progress` gets the
   * fraction done. Resolves to the file, or null if cancelled.
   */
  async run(
    canvas: HTMLCanvasElement,
    opts: RecordOptions,
    draw: (dt: number) => void,
    progress: (done: number) => void,
  ): Promise<Blob | null> {
    const { width, height } = canvas;
    let chosen: [VideoEncoderConfig, string] | undefined;
    for (const [codec, id] of CODECS) {
      const config: VideoEncoderConfig = {
        codec,
        width,
        height,
        bitrate: opts.bitrate,
        framerate: opts.fps,
        latencyMode: "quality",
      };
      if ((await VideoEncoder.isConfigSupported(config)).supported) {
        chosen = [config, id];
        break;
      }
    }
    if (!chosen) throw new Error(`this browser cannot encode ${width}×${height} VP9 or VP8 video`);
    const [config, codecId] = chosen;
    const writer = new WebmWriter(width, height, codecId);
    let failure: Error | undefined;
    const encoder = new VideoEncoder({
      output: (chunk) => writer.add(chunk),
      error: (e) => (failure = e instanceof Error ? e : new Error(String(e))),
    });
    encoder.configure(config);

    const frames = Math.max(1, Math.round(opts.seconds * opts.fps));
    const step = 1e6 / opts.fps; // µs
    try {
      for (let i = 0; i < frames; i++) {
        if (this.cancelled || failure) break;
        await nextFrame();
        draw(1 / opts.fps);
        const frame = new VideoFrame(canvas, { timestamp: Math.round(i * step), duration: Math.round(step) });
        encoder.encode(frame, { keyFrame: i % (2 * opts.fps) === 0 });
        frame.close();
        while (encoder.encodeQueueSize > 4 && !failure) {
          await new Promise((r) => setTimeout(r, 1));
        }
        progress((i + 1) / frames);
      }
      if (failure) throw failure;
      if (this.cancelled) return null;
      await encoder.flush();
      if (failure) throw failure;
      return writer.finish((frames * 1000) / opts.fps);
    } finally {
      if (encoder.state !== "closed") encoder.close();
    }
  }
}
