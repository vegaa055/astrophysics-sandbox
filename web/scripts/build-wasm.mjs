// Compile the `web` crate to wasm32 and generate JS bindings into src/wasm/.
// Usage: node scripts/build-wasm.mjs [--release]
import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import path from "node:path";

const release = process.argv.includes("--release");
const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const outDir = path.resolve(root, "web/src/wasm");
const profileDir = release ? "release" : "debug";

const run = (cmd, args) => {
  console.log(`> ${cmd} ${args.join(" ")}`);
  execFileSync(cmd, args, { cwd: root, stdio: "inherit" });
};

run("cargo", [
  "build",
  "-p",
  "web",
  "--target",
  "wasm32-unknown-unknown",
  ...(release ? ["--release"] : []),
]);
run("wasm-bindgen", [
  path.join(root, "target/wasm32-unknown-unknown", profileDir, "web.wasm"),
  "--out-dir",
  outDir,
  "--out-name",
  "sandbox",
  "--target",
  "web",
  ...(release ? [] : ["--debug", "--keep-debug"]),
]);
console.log(`wasm bindings written to ${path.relative(root, outDir)}`);
