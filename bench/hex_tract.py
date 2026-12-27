#!/usr/bin/env python3
"""Prepare a private Tract overlay for indexed Hex 3.9.1 on release macOS.

Run this once in an isolated benchmark directory with
  python3 bench/hex_tract.py HEX_CHECKOUT TRACT_CRATE OVERLAY
TRACT_CRATE is the cached tract-onnx-0.23.11.crate archive from cargo fetch.
Pass --config /absolute/path/to/OVERLAY/hex.toml to cargo or whizzler. Use a
disposable copy of the checkout and update its lock file offline first. Do
not use this overlay for tests, custom ONNX inputs or another application.

The release app checks the hashes of its three fixed models. Only their
importers are needed. This leaves Tract's inference and execution unchanged.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import tarfile

CRATE = "tract-onnx-0.23.11"
CHECKSUM = "16baa7c8d80bfd43cff4b287eedce660186e151b8d523694d42d10d79fc84613"
# GraphProto.node[*].op_type from the SHA-256-pinned PP-OCRv6 detector and
# recognizer and 3D-Speaker CAM++. None of these graphs has nested subgraphs.
MODELS = {
    "src/dictation/ocr.rs": (
        "d73e0058b7a8086bbd57f3d10b8bcd4ff95363f67e06e2762b5e814fe9c9410e",
        "5435fd747c9e0efe15a96d0b378d5bd157e9492ed8fd80edf08f30d02fa24634",
    ),
    "src/meeting/speakers/model.rs": (
        "53cab20ba8f2eb2f6e2d89ecc18e88ef3222169b61b4419cbc13666744a4574b",
    ),
}
OPS = frozenset("""
Add AveragePool BatchNormalization Cast Concat Constant ConstantOfShape Conv
ConvTranspose Div Equal Erf Expand Gather GlobalAveragePool HardSigmoid Identity
MatMul MaxPool Mul Pow ReduceMean ReduceProd Relu Reshape Resize Shape Sigmoid
Slice Softmax Sqrt Squeeze Sub Transpose Unsqueeze Where
""".split())
REGISTER = re.compile(r'reg\.insert\(\s*"(\w+)"\s*,')
MACRO = """
// Retain type checking for every builder. Constant conditions drop unused
// function pointers before monomorphization in the benchmark executable.
macro_rules! hex_register {
    ($reg:ident, $used:literal, $($args:tt)*) => {
        if $used || !cfg!(all(target_os = "macos", not(debug_assertions))) {
            $reg.insert($($args)*);
        }
    };
}

"""


def check_inputs(checkout, archive):
    if not (checkout / "Cargo.toml").read_text().startswith(
        '[package]\nname = "hex"\nversion = "3.9.1"\n'
    ):
        raise ValueError("Expected Hex v3.9.1")
    if CHECKSUM not in (checkout / "Cargo.lock").read_text():
        raise ValueError("Tract dependency changed")
    if hashlib.sha256(archive.read_bytes()).hexdigest() != CHECKSUM:
        raise ValueError("Wrong Tract archive")
    for file, hashes in MODELS.items():
        source = (checkout / file).read_text().partition("#[cfg(test)]")[0]
        got = re.findall(r'sha256: "([a-f0-9]{64})"', source)
        if tuple(got) != hashes:
            raise ValueError(f"Recheck operators for the new models in {file}")


def prepare(checkout, archive, output):
    check_inputs(checkout, archive)
    output.mkdir(parents=True)
    # Work exclusively on a fresh copy. Never edit a shared Cargo registry.
    with tarfile.open(archive) as package:
        for item in package:
            relative = Path(item.name).relative_to(CRATE)
            if not item.isfile():
                continue
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError("Invalid archive member")
            dest = output / relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(package.extractfile(item).read())

    registered = set()

    def specialize(match):
        name = match[1]
        registered.add(name)
        used = str(name in OPS).lower()
        return f'hex_register!(reg, {used}, "{name}",'

    ops = output / "src/ops"
    for file in ops.rglob("*.rs"):
        source = file.read_text()
        changed = REGISTER.sub(specialize, source)
        if file == ops / "mod.rs":
            changed = changed.replace("mod array;", MACRO + "mod array;", 1)
        if changed != source:
            file.write_text(changed)
    if OPS - registered:
        raise ValueError(f"Missing importers: {sorted(OPS - registered)}")
    (output / "hex.toml").write_text(
        '[patch.crates-io]\ntract-onnx = { path = '
        + json.dumps(str(output.resolve()), ensure_ascii=False) + ' }\n'
    )
    print(f"{len(OPS)} of {len(registered)} Tract importers enabled for release macOS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.checkout, args.archive, args.output)
