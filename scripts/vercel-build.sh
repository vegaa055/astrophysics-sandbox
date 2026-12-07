#!/usr/bin/env bash
# Build the site on Vercel (see vercel.json). Vercel's build machines have
# Node but no Rust, so this installs a minimal Rust toolchain with the wasm
# target and the prebuilt wasm-bindgen CLI from its GitHub release, then
# runs the normal production build into web/dist.
#
# Anything already installed at the right version is reused, so the script
# also runs as is on a machine that has the tools.
set -euo pipefail

# Must match the wasm-bindgen crate version in Cargo.lock.
WASM_BINDGEN_VERSION=0.2.130

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if ! command -v cargo >/dev/null 2>&1; then
  if [ -f "$HOME/.cargo/env" ]; then
    # shellcheck source=/dev/null
    . "$HOME/.cargo/env"
  else
    echo "Installing Rust (stable, minimal profile)"
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs |
      sh -s -- -y --profile minimal --default-toolchain stable --target wasm32-unknown-unknown
    # shellcheck source=/dev/null
    . "$HOME/.cargo/env"
  fi
fi
rustup target add wasm32-unknown-unknown

# wasm-bindgen goes in a folder of our own that is always on PATH: the
# build image may already have Rust installed somewhere other than
# ~/.cargo (Vercel's does), and then nothing puts ~/.cargo/bin on PATH.
tools="$root/target/tools/bin"
mkdir -p "$tools"
export PATH="$tools:$PATH"
if [ "$(wasm-bindgen --version 2>/dev/null || true)" != "wasm-bindgen $WASM_BINDGEN_VERSION" ]; then
  echo "Installing wasm-bindgen $WASM_BINDGEN_VERSION"
  name="wasm-bindgen-$WASM_BINDGEN_VERSION-x86_64-unknown-linux-musl"
  curl --proto '=https' --tlsv1.2 -sSfL \
    "https://github.com/wasm-bindgen/wasm-bindgen/releases/download/$WASM_BINDGEN_VERSION/$name.tar.gz" |
    tar -xz -C "$tools" --strip-components=1 "$name/wasm-bindgen"
fi
echo "Using $(wasm-bindgen --version) at $(command -v wasm-bindgen)"

cd "$root/web"
npm run build
