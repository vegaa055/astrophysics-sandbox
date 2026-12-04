import { defineConfig, type Plugin } from "vite";
import { mkdir, writeFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";

/**
 * Dev server only: `POST /__thumbnail/<scene-id>` with a WebP body writes
 * public/thumbs/<scene-id>.webp. The page's `?thumbnails` mode renders each
 * scene and posts its picture here, so the gallery's images can be remade
 * after the scenes change.
 */
function thumbnails(): Plugin {
  const dir = fileURLToPath(new URL("./public/thumbs/", import.meta.url));
  return {
    name: "sandbox-thumbnails",
    apply: "serve",
    configureServer(server) {
      server.middlewares.use("/__thumbnail", async (req, res) => {
        const id = (req.url ?? "").replace(/^\//, "");
        if (req.method !== "POST" || !/^[a-z0-9-]+$/.test(id)) {
          res.statusCode = 400;
          res.end();
          return;
        }
        const chunks: Buffer[] = [];
        for await (const chunk of req) chunks.push(chunk as Buffer);
        await mkdir(dir, { recursive: true });
        await writeFile(`${dir}${id}.webp`, Buffer.concat(chunks));
        res.end("saved");
      });
    },
  };
}

export default defineConfig({
  // GitHub Pages serves a project site under /<repository>/: the Pages
  // workflow sets BASE_PATH to that.
  base: process.env.BASE_PATH ?? "/",
  build: { target: "es2022" },
  server: { port: 5173, strictPort: true },
  plugins: [thumbnails()],
});
