"""Run only hand-written fixtures. Third-party dependencies are compile-only."""
import os
import platform
import re
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

from corpus import HERE, OUT, fetch
from oracle import ROOT, build_env, tool

FIXTURES = HERE / "fixtures"
CRATES = {
    "libm-0.2.16": "b6d2cec3eae94f9f509c767b45932f1ada8350c4bdb85af2fcab4a3c14807981",
    "portable-atomic-1.13.1": "c33a9471896f1c69cecef8d20cbe2f7accd12527ce60845ff44c153bb2a21b49",
}


def unpack(name, dest):
    crate = name.rsplit("-", 1)[0]
    archive = OUT / "sources" / (name + ".crate")
    fetch(f"https://static.crates.io/crates/{crate}/{archive.name}", archive, CRATES[name])
    # Only materialize regular source files, never symlinks or build scripts.
    with tarfile.open(archive) as tar:
        for m in tar:
            if not m.isfile() or not m.name.startswith(name + "/src/"):
                continue
            if ".." in Path(m.name).parts:
                raise ValueError(m.name)
            file = dest / m.name
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(tar.extractfile(m).read())
    return dest / name / "src"


def dependencies(build, dump, dest):
    math = unpack("libm-0.2.16", dest)
    shutil.copyfile(math / "math/arch/aarch64.rs", dest / "aarch64.rs")
    shutil.copyfile(FIXTURES / "math.rs", dest / "math.rs")
    build(dest / "math.rs", "--crate-type=lib", "--emit=obj", "-o", dest / "math.o")
    listing = dump("-d", dest / "math.o")
    for op in ["fmadd", "frintn", "fsqrt"]:
        if not re.search(rf"\s{op}\s", listing):
            raise RuntimeError(f"libm did not exercise {op}")
    atomic = unpack("portable-atomic-1.13.1", dest)
    lib = dest / "libportable_atomic.rlib"
    build(atomic / "lib.rs", "--crate-name=portable_atomic", "--crate-type=rlib",
          "--cfg", 'feature="fallback"', "-o", lib, edition=2018)
    build(FIXTURES / "atomic.rs", "--crate-type=lib", "--emit=obj", "--extern",
          f"portable_atomic={lib}", "-o", dest / "atomic.o")
    listing = dump("-d", "--mattr=+lse", dest / "atomic.o")
    for op in ["casp", "caspa", "caspl", "caspal"]:
        if not re.search(rf"\s{op}\s", listing):
            raise RuntimeError(f"portable-atomic did not exercise {op}")
    return list(CRATES)


def check_relocations(listing):
    for symbol in ("wz_tail", "wz_global_add", "wz_external"):
        if not re.search(rf"^\s*[0-9a-fA-F]+\s+ARM64_RELOC_BRANCH26\s+_{symbol}\s*$", listing, re.M):
            raise RuntimeError(f"missing Mach-O BRANCH26 to _{symbol}")


def run(weekly=False):
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise RuntimeError("native Rust probes require macOS ARM64")
    rustc = Path(tool("rustc"))
    objdump = rustc.parents[1] / "lib/rustlib/aarch64-apple-darwin/bin/llvm-objdump"
    backend = Path(os.getenv("WHIZZLER_BACKEND_PLUGIN",
                             ROOT / "v2/crates/wz-mir/target/release/librustc_codegen_whizzler_v2.dylib"))
    core = Path(os.getenv("WHIZZLER_CORE_LIB", ROOT / "target/release/libwhizzler_core.dylib"))
    for path in (objdump, backend, core):
        if not path.is_file():
            raise RuntimeError(f"missing {path}")
    env = dict(build_env(), RUSTC_BOOTSTRAP="1", WHIZZLER_STRICT="1", WHIZZLER_FALLBACK="forbid",
               WHIZZLER_LAZY_LIBS="0", WHIZZLER_CORE_LIB=str(core.resolve()))
    env.pop("WHIZZLER_V2_EMITTER", None)
    env.pop("RUSTC_WRAPPER", None)

    def build(src, *args, edition=2024):
        # Direct rustc cannot trigger the conductor's per-crate LLVM retry.
        cmd = [rustc, f"-Zcodegen-backend={backend.resolve()}", f"--edition={edition}",
               "-Cpanic=abort", "-Ccodegen-units=1", "-Copt-level=2", src, *args]
        p = subprocess.run(cmd, env=env, cwd=dest, text=True, capture_output=True, timeout=120)
        if p.returncode or re.search(r"LLVM fallback|\[wz-fallback:", p.stderr, re.I):
            raise RuntimeError(f"strict compile failed for {src}: {p.stderr[-2000:]}")

    def dump(*args):
        return subprocess.check_output([objdump, *args], text=True, timeout=30)

    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp)
        obj, exe = dest / "native.o", dest / "native"
        build(FIXTURES / "external.rs", "--crate-type=lib", "--emit=obj", "-o", dest / "external.o")
        build(FIXTURES / "native.rs", f"-Clink-arg={dest / 'external.o'}", f"--emit=obj={obj},link={exe}")
        check_relocations(dump("-r", obj))
        if subprocess.check_output([exe], text=True, timeout=15).strip() != "wz-asm-ok":
            raise RuntimeError("native fixture produced unexpected output")
        return {"execution": "passed", "branch_relocations": 3, "llvm_fallbacks": 0,
                "dependencies": dependencies(build, dump, dest) if weekly else []}
