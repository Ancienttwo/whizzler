#!/bin/bash
# macOS ARM64. See README.md for inputs and comparison scope.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd -P)
mkdir "${1:?new output directory}"
out=$(cd "$1" && pwd -P)
asr=$(cd "${2:?transcribe 7547c1c directory}/lib" && pwd -P)
sqlite=$(cd "${3:?SQLite include directory}" && pwd -P)
db="$(cd "$(dirname "${4:?libsqlite3.a}")" && pwd -P)/$(basename "$4")"
host="$(cd "$(dirname "${5:?libhex_host.a}")" && pwd -P)/$(basename "$5")"
: "${WHIZZLER_V2_PLUGIN:?path to matching Whizzler plugin}" "${WHIZZLER_CORE_LIB:?release core}"
grep -q '"7547c1c"' "$asr/transcribe-link.json"
export MACOSX_DEPLOYMENT_TARGET=15.0
cd "$out"
cp "$here"/{matched,package}.blood .
"${BLOOD:-blood}" build matched.main --release --opt 3 --emit staticlib -o blood.a
rust=("${RUSTC:-rustc}" --edition=2024 --crate-type=staticlib -Copt-level=3 -Cpanic=abort "$here/matched.rs")
"${rust[@]}" -o stock.a
RUSTC_BOOTSTRAP=1 WHIZZLER_LTO=auto "${rust[@]}" -Zcodegen-backend="$WHIZZLER_V2_PLUGIN" -o whizzler.a
clang -Wall -Wextra -Werror -O3 -arch arm64 -I"$sqlite" -c "$here/host.c" -o host.o
objects=(host.o "$db" "$host" "$asr"/lib{transcribe,ggml,ggml-cpu,ggml-metal,ggml-base}.a)
shasum -a 256 "${objects[@]}" > shared.sha256
for name in whizzler stock blood; do
    clang -Wall -Wextra -Werror -O2 -arch arm64 "$here/check.c" "$name.a" -Wl,-dead_strip -o "$name.check"
    "./$name.check"
    clang -arch arm64 -o "$name" "$name.a" "${objects[@]}" -lc++ -lobjc \
        -framework Accelerate -framework Foundation -framework Metal -framework MetalKit \
        -Wl,-dead_strip,-dead_strip_dylibs,-map,"$name.map"
    strip -x "$name"
    codesign --force --sign - --identifier hex-pair "$name"
    "./$name" --version
done
shasum -a 256 --check shared.sha256
