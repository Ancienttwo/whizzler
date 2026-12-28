// Copyright 2026 Whizzler Contributors. Licensed under the Apache-2.0 License.
//! Clean-room AArch64 v1.2 ISA differential conformance suite (`TS-1734`).
//!
//! Verifies hundreds of ARM64 instructions across Base/CRC32/CSSC/FLAGM,
//! LSE/LSE2/RCPC/LSE128, PAC/BTI, MTE, MOPS, barriers/hints/sysregs/RNG,
//! NEON/FP16/DotProd/I8MM/BF16/AES/PMULL/SHA1/SHA256/SHA512/SHA3/SM3/SM4/RDM/FCMA/FHM/FRINTTS/JSCVT,
//! SVE/SVE2/SVE2-Crypto/BitPerm/F32MM/F64MM/I8MM/BF16, SME (`smstart`/`smstop`/`zero`/`rdsvl`/
//! `addsvl`/`fmopa`/`fmops`/`bfmopa`/`smopa`/`umopa`/`sumopa`/`usmopa`/`addha`/`addva`/`mova`),
//! GAS directives/macros/CFI, and `inline_asm!` bit-for-bit against `llvm-mc`.

use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};

use wz_arm64::enc::SymRef;
use wz_arm64::enc::isa_tables::{
    base_sys::ARM64_BASE_SYS_FORMS, lookup_arm64_forms, neon_crypto::ARM64_NEON_CRYPTO_FORMS,
    sve_sme::ARM64_SVE_SME_FORMS, total_arm64_form_count,
};
use wz_arm64::global_asm::assemble_global_asm_full;
use wz_arm64::{ModuleCtx, compile_module};
use wz_ir::{AsmData, AsmOptions, CallingConv, FunctionBuilder, Module, Signature, TypeId, verify_module};
use wz_obj::UnwindRecord;
use wz_target::TargetSpec;

const ARM64_MATTR: &str = concat!(
    "+v9a,+sve2,+sve2-aes,+sve2-sm4,+sve2-sha3,+sve2-bitperm,",
    "+sme,+sme-f64f64,+sme-i16i64,+mte,+pauth,+lse,+lse128,+rcpc,",
    "+mops,+cssc,+flagm,+sha3,+sm4,+bf16,+i8mm,+f32mm,+f64mm,",
    "+dotprod,+fullfp16,+fp16fml,+rdm,+complxnum,+jsconv,+fptoint,+rand,+spe"
);

fn find_llvm_mc() -> Option<String> {
    for cand in ["/opt/homebrew/opt/llvm/bin/llvm-mc", "llvm-mc"] {
        if (cand.starts_with('/') && Path::new(cand).is_file())
            || Command::new(cand).arg("--version").output().is_ok_and(|o| o.status.success())
        {
            return Some(cand.to_owned());
        }
    }
    None
}

fn llvm_mc_assemble_lines(mc: &str, lines: &[&str]) -> Vec<Vec<u8>> {
    let mut results = vec![Vec::new(); lines.len()];
    let mut normal_idx = Vec::new();
    for (i, &ln) in lines.iter().enumerate() {
        if ln.starts_with("movprfx ") {
            results[i] = llvm_mc_batch(mc, &[ln]).pop().unwrap();
        } else {
            normal_idx.push(i);
        }
    }
    let normal_lines: Vec<&str> = normal_idx.iter().map(|&i| lines[i]).collect();
    let normal_bytes = llvm_mc_batch(mc, &normal_lines);
    for (i, b) in normal_idx.into_iter().zip(normal_bytes) {
        results[i] = b;
    }
    results
}

fn llvm_mc_batch(mc: &str, lines: &[&str]) -> Vec<Vec<u8>> {
    if lines.is_empty() {
        return Vec::new();
    }
    let mut child = Command::new(mc)
        .args([
            "-triple=aarch64-unknown-linux-gnu",
            &format!("-mattr={ARM64_MATTR}"),
            "-show-encoding",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("failed to spawn llvm-mc");
    {
        let stdin = child.stdin.as_mut().unwrap();
        for ln in lines {
            writeln!(stdin, "{ln}").unwrap();
        }
    }
    let out = child.wait_with_output().expect("llvm-mc wait failed");
    assert!(
        out.status.success(),
        "llvm-mc rejected lines:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    let mut res = Vec::new();
    for line in stdout.lines() {
        if let Some((_, rest)) = line.split_once("encoding: [")
            && let Some((hex_list, _)) = rest.split_once(']')
        {
            let bytes: Vec<u8> = hex_list
                .split(',')
                .filter_map(|t| u8::from_str_radix(t.trim().trim_start_matches("0x"), 16).ok())
                .collect();
            res.push(bytes);
        }
    }
    assert_eq!(res.len(), lines.len(), "llvm-mc encoding count mismatch");
    res
}

fn whizzler_assemble_one(line: &str) -> Vec<u8> {
    let target = TargetSpec::parse("aarch64-unknown-linux-gnu").unwrap();
    let mut m = Module::new(target);
    m.global_asm.push(format!(".text\nprobe:\n{line}\n"));
    let mut next_sym = 1u32;
    let out = assemble_global_asm_full(&m, &[], &[], &mut next_sym)
        .unwrap_or_else(|e| panic!("wz-arm64 failed to assemble `{line}`: {e}"));
    out.functions[0].bytes.clone()
}

fn assert_batch_matches_llvm_mc(mc: &str, label: &str, lines: &[&str]) {
    let expected = llvm_mc_assemble_lines(mc, lines);
    let mut mismatches = Vec::new();
    for (line, exp) in lines.iter().zip(expected.iter()) {
        let got = whizzler_assemble_one(line);
        if got != *exp {
            mismatches.push(format!("  `{line}`: wz={got:02x?} llvm-mc={exp:02x?}"));
        }
    }
    assert!(
        mismatches.is_empty(),
        "{label}: {} / {} mismatches:\n{}",
        mismatches.len(),
        lines.len(),
        mismatches.join("\n")
    );
}

#[test]
fn arm64_isa_tables_are_sorted_and_nonempty() {
    assert!(total_arm64_form_count() >= 1200);
    for shard in [
        ARM64_BASE_SYS_FORMS,
        ARM64_NEON_CRYPTO_FORMS,
        ARM64_SVE_SME_FORMS,
    ] {
        for win in shard.windows(2) {
            assert!(
                win[0].mnemonic <= win[1].mnemonic,
                "unsorted arm64 shard: `{}` > `{}`",
                win[0].mnemonic,
                win[1].mnemonic
            );
        }
    }
    assert!(lookup_arm64_forms("ldaddal").iter().any(|s| !s.is_empty()));
    assert!(lookup_arm64_forms("eor3").iter().any(|s| !s.is_empty()));
    assert!(lookup_arm64_forms("fmopa").iter().any(|s| !s.is_empty()));
}

#[test]
fn differential_arm64_base_lse_pac_mte_mops_cssc_flagm_sys_against_llvm_mc() {
    let Some(mc) = find_llvm_mc() else {
        eprintln!("skipping llvm-mc diff (llvm-mc not found)");
        return;
    };
    let cases = [
        // Base / CRC32 / CSSC / FLAGM
        "crc32b w0, w1, w2",
        "crc32h w3, w4, w5",
        "crc32w w6, w7, w8",
        "crc32x w9, w10, x11",
        "crc32cb w0, w1, w2",
        "crc32cx w3, w4, x5",
        "smax x0, x1, x2",
        "smin w3, w4, w5",
        "umax x6, x7, #12",
        "umin w8, w9, #7",
        "abs x10, x11",
        "cnt x12, x13",
        "ctz w14, w15",
        "cfinv",
        "axflag",
        "xaflag",
        "setf8 w1",
        "setf16 w2",
        "rmif x3, #5, #9",
        // LSE / LSE2 / RCPC / LSE128 atomics
        "ldadd x0, x1, [x2]",
        "ldaddal x3, x4, [x5]",
        "ldclra w6, w7, [x8]",
        "ldeorl x9, x10, [x11]",
        "ldsetal x12, x13, [x14]",
        "ldsmax x0, x1, [x2]",
        "ldsminal w3, w4, [x5]",
        "ldumaxl x6, x7, [x8]",
        "lduminb w0, w1, [x2]",
        "swpal x3, x4, [x5]",
        "staddl x0, [x1]",
        "stset x2, [x3]",
        "cas w0, w1, [x2]",
        "casal x3, x4, [x5]",
        "casab w6, w7, [x8]",
        "caspal x0, x1, x2, x3, [x4]",
        "ldapr x0, [x1]",
        "ldaprb w2, [x3]",
        "ldaprh w4, [x5]",
        "ldar x6, [x7]",
        "stlr x8, [x9]",
        "ldaxr x10, [x11]",
        "stlxr w12, x13, [x14]",
        "ldxp x0, x1, [x2]",
        "stlxp w3, x4, x5, [x6]",
        "ldclrpal x0, x1, [x2]",
        "ldsetpa x2, x3, [x4]",
        "swppl x4, x5, [x6]",
        // PAC / BTI
        "pacia x0, x1",
        "pacib x2, sp",
        "pacda x3, x4",
        "pacdb x5, x6",
        "autia x0, x1",
        "autib x2, sp",
        "autda x3, x4",
        "autdb x5, x6",
        "xpaci x7",
        "xpacd x8",
        "pacga x9, x10, x11",
        "paciasp",
        "pacibsp",
        "autiasp",
        "autibsp",
        "xpaclri",
        "bti c",
        "bti j",
        "bti jc",
        // MTE
        "irg x0, x1, x2",
        "irg x3, sp",
        "addg x0, x1, #32, #5",
        "subg x2, x3, #48, #3",
        "stg x0, [x1, #32]",
        "stzg x2, [x3, #-16]",
        "st2g x4, [x5]",
        "stz2g x6, [x7, #64]",
        "ldg x8, [x9, #16]",
        "gmi x10, x11, x12",
        "subp x0, x1, x2",
        "subps x3, x4, x5",
        "cmpp x6, x7",
        // MOPS
        "cpyfp [x0]!, [x1]!, x2!",
        "cpyfm [x0]!, [x1]!, x2!",
        "cpyfe [x0]!, [x1]!, x2!",
        "cpyp [x3]!, [x4]!, x5!",
        "cpym [x3]!, [x4]!, x5!",
        "cpye [x3]!, [x4]!, x5!",
        "setp [x0]!, x1!, x2",
        "setm [x0]!, x1!, x2",
        "sete [x0]!, x1!, x2",
        "setgp [x3]!, x4!, x5",
        "setgm [x3]!, x4!, x5",
        "setge [x3]!, x4!, x5",
        // Barriers / hints / sysregs / RNG / exceptions / maintenance
        "dmb ish",
        "dmb ishst",
        "dsb sy",
        "isb",
        "sb",
        "csdb",
        "yield",
        "wfe",
        "wfi",
        "sev",
        "sevl",
        "esb",
        "psb csync",
        "nop",
        "clrex",
        "mrs x0, rndr",
        "mrs x1, rndrrs",
        "mrs x2, tpidr_el0",
        "msr tpidr_el0, x3",
        "sys #0, c7, c6, #2, x0",
        "dc cisw, x1",
        "ic ialluis",
        "at s1e1r, x2",
        "tlbi vmalle1is",
        "svc #0x80",
        "hvc #1",
        "smc #2",
        "brk #3",
        "hlt #4",
        "udf #0x123",
        "eret",
        "eretaa",
        "eretab",
        "drps",
    ];
    assert_batch_matches_llvm_mc(&mc, "ARM64 Base/LSE/PAC/MTE/MOPS/CSSC/Sys", &cases);
}

#[test]
fn differential_arm64_neon_fp16_dotprod_i8mm_bf16_crypto_against_llvm_mc() {
    let Some(mc) = find_llvm_mc() else {
        return;
    };
    let cases = [
        // NEON FP16 vector & scalar
        "fadd v0.8h, v1.8h, v2.8h",
        "fsub v3.4h, v4.4h, v5.4h",
        "fmul v6.8h, v7.8h, v8.8h",
        "fdiv v9.4h, v10.4h, v11.4h",
        "fmla v0.8h, v1.8h, v2.8h",
        "fmaxnm v3.8h, v4.8h, v5.8h",
        "fsqrt v6.8h, v7.8h",
        "fadd h0, h1, h2",
        "fmul h3, h4, h5",
        "fsqrt h6, h7",
        // DotProd / I8MM / BF16
        "sdot v0.4s, v1.16b, v2.16b",
        "udot v3.2s, v4.8b, v5.8b",
        "smmla v0.4s, v1.16b, v2.16b",
        "ummla v3.4s, v4.16b, v5.16b",
        "usmmla v6.4s, v7.16b, v8.16b",
        "usdot v9.4s, v10.16b, v11.16b",
        "bfdot v0.4s, v1.8h, v2.8h",
        "bfmmla v3.4s, v4.8h, v5.8h",
        "bfmlalb v6.4s, v7.8h, v8.8h",
        "bfmlalt v9.4s, v10.8h, v11.8h",
        "bfcvtn v0.4h, v1.4s",
        "bfcvtn2 v2.8h, v3.4s",
        "bfcvt h0, s1",
        // Crypto: AES / PMULL / SHA1 / SHA256 / SHA512 / SHA3 / SM3 / SM4
        "aese v0.16b, v1.16b",
        "aesd v2.16b, v3.16b",
        "aesmc v4.16b, v5.16b",
        "aesimc v6.16b, v7.16b",
        "pmull v0.8h, v1.8b, v2.8b",
        "pmull2 v3.1q, v4.2d, v5.2d",
        "sha1c q0, s1, v2.4s",
        "sha1p q3, s4, v5.4s",
        "sha1m q6, s7, v8.4s",
        "sha1h s0, s1",
        "sha1su0 v0.4s, v1.4s, v2.4s",
        "sha1su1 v3.4s, v4.4s",
        "sha256h q0, q1, v2.4s",
        "sha256h2 q3, q4, v5.4s",
        "sha256su0 v0.4s, v1.4s",
        "sha256su1 v2.4s, v3.4s, v4.4s",
        "sha512h q0, q1, v2.2d",
        "sha512h2 q3, q4, v5.2d",
        "sha512su0 v0.2d, v1.2d",
        "sha512su1 v2.2d, v3.2d, v4.2d",
        "eor3 v0.16b, v1.16b, v2.16b, v3.16b",
        "bcax v4.16b, v5.16b, v6.16b, v7.16b",
        "rax1 v0.2d, v1.2d, v2.2d",
        "xar v3.2d, v4.2d, v5.2d, #13",
        "sm3ss1 v0.4s, v1.4s, v2.4s, v3.4s",
        "sm3partw1 v4.4s, v5.4s, v6.4s",
        "sm3partw2 v7.4s, v8.4s, v9.4s",
        "sm4e v0.4s, v1.4s",
        "sm4ekey v2.4s, v3.4s, v4.4s",
        // RDM / FCMA / FHM / FRINTTS / JSCVT
        "sqrdmlah v0.8h, v1.8h, v2.8h",
        "sqrdmlsh v3.4s, v4.4s, v5.4s",
        "fcadd v0.4s, v1.4s, v2.4s, #90",
        "fcadd v3.2d, v4.2d, v5.2d, #270",
        "fcmla v0.4s, v1.4s, v2.4s, #180",
        "fmlal v0.2s, v1.2h, v2.2h",
        "fmlal2 v3.4s, v4.4h, v5.4h",
        "fmlsl v6.2s, v7.2h, v8.2h",
        "fmlsl2 v9.4s, v10.4h, v11.4h",
        "frint32z s0, s1",
        "frint32x d2, d3",
        "frint64z v0.4s, v1.4s",
        "frint64x v2.2d, v3.2d",
        "fjcvtzs w0, d1",
    ];
    assert_batch_matches_llvm_mc(&mc, "ARM64 NEON/FP16/Crypto/DotProd/I8MM/BF16", &cases);
}

#[test]
fn differential_arm64_sve_sve2_sme_against_llvm_mc() {
    let Some(mc) = find_llvm_mc() else {
        return;
    };
    let cases = [
        // SVE
        "ptrue p0.s, all",
        "ptrue p1.d, vl4",
        "pfalse p2.b",
        "whilelt p0.s, x1, x2",
        "whilelo p1.b, x3, x4",
        "cntw x0",
        "rdvl x1, #2",
        "addvl x2, x3, #-4",
        "addpl x4, x5, #3",
        "movprfx z0, z1",
        "movprfx z2.s, p0/z, z3.s",
        "movprfx z4.d, p1/m, z5.d",
        "sel z0.s, p0, z1.s, z2.s",
        "dup z0.s, w1",
        "index z0.d, #1, #2",
        "add z0.s, z1.s, z2.s",
        "add z0.s, p0/m, z0.s, z1.s",
        "sub z3.d, p1/m, z3.d, z4.d",
        "mul z5.s, p2/m, z5.s, z6.s",
        "abs z0.s, p0/m, z1.s",
        "clz z2.d, p1/m, z3.d",
        "rbit z4.b, p2/m, z5.b",
        "fadd z0.s, z1.s, z2.s",
        "fmul z3.d, p0/m, z3.d, z4.d",
        "fdiv z5.s, p1/m, z5.s, z6.s",
        "fmla z0.s, p0/m, z1.s, z2.s",
        "fsqrt z3.d, p1/m, z4.d",
        "zip1 z0.s, z1.s, z2.s",
        "uzp2 z3.h, z4.h, z5.h",
        "trn1 z6.d, z7.d, z8.d",
        "tbl z0.b, z1.b, z2.b",
        "rev z3.s, z4.s",
        "compact z5.s, p0, z6.s",
        "saddv d0, p0, z1.s",
        "uaddv d1, p1, z2.d",
        "sdot z0.s, z1.b, z2.b",
        "udot z3.s, z4.b, z5.b",
        "ld1b z0.b, p0/z, [x1]",
        "ld1w z2.s, p1/z, [x3]",
        "st1d z4.d, p2, [x5]",
        // SVE2 + SVE2-AES/SM4/SHA3/BitPerm + MatMul + BF16
        "bsl z0.d, z0.d, z1.d, z2.d",
        "nbsl z3.d, z3.d, z4.d, z5.d",
        "eor3 z0.d, z0.d, z1.d, z2.d",
        "bcax z3.d, z3.d, z4.d, z5.d",
        "saba z0.s, z1.s, z2.s",
        "adclb z0.s, z1.s, z2.s",
        "sbclt z3.d, z4.d, z5.d",
        "bdep z0.s, z1.s, z2.s",
        "bext z3.d, z4.d, z5.d",
        "bgrp z6.h, z7.h, z8.h",
        "aese z0.b, z0.b, z1.b",
        "aesd z2.b, z2.b, z3.b",
        "aesmc z4.b, z4.b",
        "aesimc z5.b, z5.b",
        "rax1 z0.d, z1.d, z2.d",
        "sm4e z0.s, z0.s, z1.s",
        "sm4ekey z2.s, z3.s, z4.s",
        "pmullb z0.q, z1.d, z2.d",
        "pmullt z3.q, z4.d, z5.d",
        "fmmla z0.s, z1.s, z2.s",
        "fmmla z3.d, z4.d, z5.d",
        "smmla z0.s, z1.b, z2.b",
        "ummla z3.s, z4.b, z5.b",
        "usmmla z6.s, z7.b, z8.b",
        "bfmmla z0.s, z1.h, z2.h",
        "bfdot z3.s, z4.h, z5.h",
        // SME
        "smstart",
        "smstart sm",
        "smstart za",
        "smstop",
        "smstop sm",
        "smstop za",
        "zero {za}",
        "rdsvl x0, #1",
        "addsvl x1, x2, #-2",
        "fmopa za0.s, p0/m, p1/m, z0.s, z1.s",
        "fmops za1.s, p2/m, p3/m, z2.s, z3.s",
        "fmopa za2.d, p0/m, p1/m, z4.d, z5.d",
        "bfmopa za0.s, p0/m, p1/m, z0.h, z1.h",
        "smopa za1.s, p0/m, p1/m, z2.b, z3.b",
        "umopa za2.s, p2/m, p3/m, z4.b, z5.b",
        "sumopa za3.s, p0/m, p1/m, z6.b, z7.b",
        "usmopa za0.s, p0/m, p1/m, z8.b, z9.b",
        "addha za0.s, p0/m, p1/m, z2.s",
        "addva za3.d, p2/m, p3/m, z4.d",
        "mova za0h.s[w12, #0], p0/m, z1.s",
        "mova z2.s, p1/m, za1v.s[w13, #2]",
    ];
    assert_batch_matches_llvm_mc(&mc, "ARM64 SVE/SVE2/SME", &cases);
}

#[test]
fn arm64_gas_macros_cfi_and_inline_asm_v12_smoke() {
    let target = TargetSpec::parse("aarch64-unknown-linux-gnu").unwrap();
    let mut m = Module::new(target);
    m.global_asm.push(
        r#"
.macro sme_step tile, z1, z2
    fmopa \tile, p0/m, p1/m, \z1, \z2
.endm
.text
.globl sme_kernel
sme_kernel:
    .cfi_startproc
    paciasp
    smstart
    zero {za}
    sme_step za0.s, z0.s, z1.s
    smstop
    autiasp
    ret
    .cfi_endproc
"#
        .to_owned(),
    );
    let mut next_sym = 1u32;
    let out = assemble_global_asm_full(&m, &[], &[], &mut next_sym)
        .expect("ARM64 macro+CFI+PAC+SME global_asm failed");
    assert_eq!(out.functions.len(), 1);
    assert!(matches!(
        out.functions[0].unwind,
        Some(UnwindRecord::DwarfCfi { .. })
    ));

    // inline_asm! end-to-end with concrete v1.2 instructions (PAC + MTE + Crypto SHA3 + SME)
    let mut m2 = Module::new(target);
    let sig = Signature::new(vec![], vec![], CallingConv::Aapcs64);
    let fid = m2.define_function("inline_arm64_v12", sig, None);
    {
        let f = m2.defined_func_mut(fid).unwrap();
        let bb = f.create_block();
        let mut fb = FunctionBuilder::new(f);
        fb.switch_to_block(bb);
        let _ = fb.inline_asm(
            AsmData {
                template: concat!(
                    "paciasp\n",
                    "eor3 v0.16b, v1.16b, v2.16b, v3.16b\n",
                    "fmopa za0.s, p0/m, p1/m, z0.s, z1.s\n",
                    "autiasp"
                )
                .to_owned(),
                operands: vec![],
                clobbers: vec![],
                options: AsmOptions {
                    nostack: true,
                    preserves_flags: true,
                    ..AsmOptions::default()
                },
            },
            TypeId::VOID,
        );
        fb.ret(&[]);
    }
    verify_module(&m2).unwrap();
    let fsyms = [SymRef(0)];
    let ctx = ModuleCtx {
        func_syms: &fsyms,
        data_syms: &[],
        extern_data: &[],
        first_free_sym: 1,
        pic: true,
        emit_debug: false,
        verify_regalloc: true,
        force_dwarf_unwind: false,
        patchable_min_prefix: 0,
        outline_size_opt: false,
    };
    let compiled = compile_module(&m2, &ctx).expect("inline_asm ARM64 v1.2 failed");
    assert!(!compiled.functions[0].bytes.is_empty());
}

#[test]
fn verifier_regression_arm64_tfsr_el1_sysreg_and_i64_min_imm_no_overflow() {
    // Defect 3: `tfsr_el1` and `tfsre0_el1` encode distinctly and match llvm-mc;
    // non-existent `tfsr_el0` must be rejected (never aliased to `tfsre0_el1`).
    if let Some(mc) = find_llvm_mc() {
        assert_batch_matches_llvm_mc(
            &mc,
            "ARM64 MTE TFSR sysregs",
            &[
                "mrs x0, tfsr_el1",
                "mrs x1, tfsre0_el1",
                "msr tfsr_el1, x2",
                "msr tfsre0_el1, x3",
            ],
        );
    }
    let target = TargetSpec::parse("aarch64-unknown-linux-gnu").unwrap();
    let mut bad = Module::new(target);
    bad.global_asm
        .push(".text\nprobe:\nmrs x0, tfsr_el0\n".to_owned());
    let mut next_sym = 1u32;
    assert!(
        assemble_global_asm_full(&bad, &[], &[], &mut next_sym).is_err(),
        "non-existent `tfsr_el0` must be rejected"
    );

    // Defect 3: `parse_imm_i64` must not overflow in debug mode on i64::MIN (`-9223372036854775808`).
    assert!(
        wz_arm64::enc::isa_tables::encode_arm64_table_inst(
            "smax",
            &["x0", "x1", "#-9223372036854775808"]
        )
        .is_none(),
        "out-of-range i64::MIN immediate must cleanly return None without panic/overflow"
    );
}
