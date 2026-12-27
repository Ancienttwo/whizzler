#!/bin/bash
# Optional final linker for the macOS ARM64 desktop benchmark. Use only for
# the Hex executable with whizzler rustc --release --bin hex --codegen whizzler-v2
# --uncached --locked -- -Clinker=/absolute/path/to/hex_link.sh -Clink-arg=-Wl,-dead_strip
set -euo pipefail
args=()
output=
while (( $# )); do
    if [[ $1 == -o ]]; then
        output=$2
        shift 2
    else
        args+=("$1")
        shift
    fi
done
[[ -n $output ]] || exec clang "${args[@]}"
tmp=$(mktemp -d "${TMPDIR:-/tmp}/hex-link.XXXXXXXX")
trap 'rm -rf "$tmp"' EXIT
sdk=${SDKROOT:-$(xcrun --sdk macosx --show-sdk-path)}
sysroot=$("${RUSTC:-rustc}" --print sysroot)
ln -s "$sysroot/lib/rustlib/aarch64-apple-darwin/bin/rust-lld" "$tmp/ld64.lld"

# Apple ld handles the Swift auto-link records in ScreenCaptureKit. Pass
# those same runtime libraries explicitly to LLD, which otherwise misses them.
clang "${args[@]}" -o "$tmp/apple"
otool -L "$tmp/apple" | sed -nE 's|^[[:space:]]*/usr/lib/swift/lib([^/ ]+)\.dylib .*|\1|p' > "$tmp/swift"
while IFS= read -r lib; do
    args+=("-l$lib")
done < "$tmp/swift"
if [[ -n ${HEX_LINK_MAP:-} ]]; then
    args+=(-Xlinker -map -Xlinker "$HEX_LINK_MAP")
fi
clang -fuse-ld="$tmp/ld64.lld" "${args[@]}" -L"$sdk/usr/lib/swift" \
    -Wl,--icf=safe_thunks,-dead_strip,-dead_strip_dylibs -o "$output"
strip -x "$output"
codesign --force --sign - "$output"
