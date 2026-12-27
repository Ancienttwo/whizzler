#!/bin/bash
# Build a two-operation comparison CLI, separate from desktop Hex.
# Arguments are a new output directory, the Blood Hex source tree at
# 45a1083032b7af67d2f16f3d9a3a4a38f650ba2e, and the transcribe directory from
# https://github.com/anomalyco/transcribe.cpp/releases/download/hex-prebuilt-20261226/transcribe-7547c1c-macos-arm64.tar.gz
# (SHA256 fe8ca3da27a4ae2bf35d510fd5e190a46e21615a793d646954af4db0d497be82).
# Both builds use the same native objects. Run bench/hex.py --indexed --cli
# with the original signed Blood beta inside its app bundle.
set -euo pipefail
bench=$(cd "$(dirname "$0")" && pwd -P)
host=$(cd "${2:?Blood source tree}/libs/hex_host" && pwd -P)
asr=$(cd "${3:?transcribe directory}" && pwd -P)
grep -q '"7547c1c"' "$asr/lib/transcribe-link.json"
mkdir "${1:?fresh output directory}"
cd "$1"
root=$(pwd -P)
git apply --include=src/control/transcript_cli/indexed.rs "$bench/hex_index.patch"
cp src/control/transcript_cli/indexed.rs src/indexed.rs
cp "$bench/hex_cli.rs" src/main.rs
cat > Cargo.toml <<'MANIFEST'
[workspace]
[package]
name = "hex-matched"
version = "0.1.0"
edition = "2024"

[dependencies]
color-eyre = { version = "=0.6.5", default-features = false }
hound = "=3.5.1"
rusqlite = { version = "=0.44.0", default-features = false, features = ["bundled"] }

[profile.release]
strip = true
MANIFEST
export MACOSX_DEPLOYMENT_TARGET=15.0
cargo generate-lockfile
clang -c -O3 -arch arm64 -fblocks -I"$host/mac" -I"$asr/include" \
    "$host/asr_shim.c" "$host/mac/transcribe_parakeet_hooks.m" \
    "$host/mac"/blood_parakeet_{dec,weights,neon}.c
ar rcs libhex_host.a ./*.o
native=(-L "native=$root" -L "native=$asr/lib")
for lib in hex_host transcribe ggml ggml-cpu ggml-metal ggml-base; do
    native+=(-l "static=$lib")
done
for framework in Accelerate Foundation Metal MetalKit; do
    native+=(-l "framework=$framework")
done
# Rust passes -nodefaultlibs, so supply the SME2 save/restore helpers explicitly.
native+=(-l c++ -l objc "-Clink-arg=$(clang -print-resource-dir)/lib/darwin/libclang_rt.osx.a")
CARGO_TARGET_DIR="$root/wz" "${WZ:-whizzler}" rustc --codegen whizzler-v2 \
    --uncached --release --locked --bin hex-matched -- "${native[@]}"
CARGO_TARGET_DIR="$root/stock" cargo rustc --release --locked --bin hex-matched -- "${native[@]}"
