//! Test-only, line-oriented adapter for bench/asm_conformance.
//! Each line gets an independent symbol table and assembly unit. Panics and
//! malformed output are harness errors, never "rejected" negative tests.
use std::io::{self, BufRead, Write};
use wz_arm64::global_asm::assemble_global_asm_full;
use wz_ir::Module;
use wz_target::{CpuFeatures, TargetSpec};

fn main() -> io::Result<()> {
    let mut target = TargetSpec::parse("aarch64-unknown-linux-gnu").unwrap();
    let CpuFeatures::AArch64(features) = &mut target.features else {
        unreachable!()
    };
    for flag in std::env::args().skip(1) {
        match flag.as_str() {
            "+lse" => features.lse = true,
            "+fullfp16" => features.fp16 = true,
            _ => panic!("unknown probe feature {flag}"),
        }
    }
    let mut out = io::BufWriter::new(io::stdout().lock());
    for line in io::stdin().lock().lines() {
        let line = line?;
        let mut module = Module::new(target);
        let label = if line.ends_with(" 2f") { "2:\n" } else { "" };
        module
            .global_asm
            .push(format!(".text\nprobe:\n{line}\n{label}"));
        let result =
            std::panic::catch_unwind(|| assemble_global_asm_full(&module, &[], &[], &mut 0));
        match result {
            Ok(Ok(asm)) => {
                let [function] = asm.functions.as_slice() else {
                    panic!("unexpected function count for {line:?}");
                };
                assert!(
                    asm.data.is_empty() && !function.bytes.is_empty(),
                    "{line:?}"
                );
                if let [reloc] = function.relocs.as_slice()
                    && reloc.kind == wz_obj::RelocKind::Arm64Page21
                    && let [symbol] = asm.externs.as_slice()
                    && symbol.sym.0 == reloc.symbol.0
                {
                    write!(
                        out,
                        "page21:{}:{}:{}:",
                        reloc.offset, symbol.name, reloc.addend
                    )?;
                } else if !function.relocs.is_empty() {
                    writeln!(out, "relocation")?;
                    continue;
                }
                for byte in &function.bytes {
                    write!(out, "{byte:02x}")?;
                }
                writeln!(out)?;
            }
            Ok(Err(error)) => writeln!(
                out,
                "reject {}",
                error.to_string().replace(['\r', '\n'], " ")
            )?,
            Err(_) => writeln!(out, "panic")?,
        }
    }
    out.flush()
}
