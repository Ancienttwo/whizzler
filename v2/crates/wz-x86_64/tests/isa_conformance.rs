// Copyright 2026 Whizzler Contributors. Licensed under the Apache-2.0 License.
//! Clean-room x86-64 v1.2 ISA differential conformance suite (`TS-1734`).
//!
//! Verifies hundreds of x86-64 instructions across GP/BMI1/BMI2/ADX/CET/system,
//! SSE–SSE4.2/AVX/AVX2/FMA3/F16C/AES/SHA/GFNI/VAES/VNNI/SM3/SM4/AVX-NE-CONVERT,
//! AVX-512F/BW/DQ/VL/CD/IFMA/VBMI/VBMI2/VNNI/BITALG/VPOPCNTDQ/FP16/BF16/VP2INTERSECT
//! (`{k1}{z}`, `{1toN}`, `{rn-sae}`/`{sae}`, `zmm16..31`, compressed `disp8*N`),
//! opmask `k0..k7`, AMX `tmm0..7`, x87 `st(0)..st(7)`, AT&T syntax, GAS macros,
//! DWARF CFI / Win64 SEH, and `inline_asm!` bit-for-bit against `llvm-mc`.

use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};

use wz_ir::{AsmData, AsmOptions, CallingConv, Module, ModuleBuilder, TypeId, verify_module};
use wz_obj::UnwindRecord;
use wz_target::{CpuFeatures, TargetSpec, X86_64Features};
use wz_x86_64::enc::isa_tables::{ALL_X86_SHARDS, lookup_x86_forms, total_x86_form_count};
use wz_x86_64::{ModuleCtx, SymRef, compile_module};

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

fn llvm_mc_assemble_lines(mc: &str, lines: &[&str], att: bool) -> Vec<Vec<u8>> {
    let syntax = if att { "att" } else { "intel" };
    let mut child = Command::new(mc)
        .args([
            "-triple=x86_64-unknown-linux-gnu",
            &format!("-x86-asm-syntax={syntax}"),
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

fn whizzler_assemble_one(line: &str, att: bool) -> Vec<u8> {
    try_assemble_one(line, att)
        .unwrap_or_else(|e| panic!("wz-x86_64 failed to assemble `{line}`: {e}"))
}

fn try_assemble_one(line: &str, att: bool) -> Result<Vec<u8>, String> {
    let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
    let mut m = Module::new(target);
    let dir = if att { ".att_syntax\n" } else { ".intel_syntax noprefix\n" };
    m.global_asm.push(format!(".text\n{dir}probe:\n{line}\n"));
    let ctx = ModuleCtx {
        func_syms: &[],
        data_syms: &[],
        extern_data: &[],
        first_free_sym: 1,
        pic: true,
        emit_debug: false,
        verify_regalloc: true,
        patchable_min_prefix: 0,
    };
    let compiled = compile_module(&m, &ctx).map_err(|e| e.to_string())?;
    Ok(compiled.global_asm_functions[0].bytes.clone())
}

fn assert_batch_matches_llvm_mc(mc: &str, label: &str, lines: &[&str], att: bool) {
    let expected = llvm_mc_assemble_lines(mc, lines, att);
    let mut mismatches = Vec::new();
    for (line, exp) in lines.iter().zip(expected.iter()) {
        let got = whizzler_assemble_one(line, att);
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
fn x86_isa_tables_are_sorted_and_nonempty() {
    assert!(total_x86_form_count() >= 2200);
    for shard in ALL_X86_SHARDS {
        for win in shard.windows(2) {
            assert!(
                win[0].mnemonic <= win[1].mnemonic,
                "unsorted x86 shard: `{}` > `{}`",
                win[0].mnemonic,
                win[1].mnemonic
            );
        }
    }
    assert!(lookup_x86_forms("vaddph").iter().any(|s| !s.is_empty()));
    assert!(lookup_x86_forms("tdpbf16ps").iter().any(|s| !s.is_empty()));
    assert!(lookup_x86_forms("fyl2xp1").iter().any(|s| !s.is_empty()));
}

#[test]
fn differential_gp_bmi_adx_string_atomic_cet_system_against_llvm_mc() {
    let Some(mc) = find_llvm_mc() else {
        eprintln!("skipping llvm-mc diff (llvm-mc not found)");
        return;
    };
    let cases = [
        // BMI1 / BMI2 / ADX / bit-manip
        "andn rax, rbx, rcx",
        "andn r8d, r9d, dword ptr [r10 + 16]",
        "bextr rax, rbx, rcx",
        "blsi r11, r12",
        "blsmsk r13d, r14d",
        "blsr rax, qword ptr [rdi + 8]",
        "bzhi rdx, rsi, rdi",
        "mulx r8, r9, r10",
        "pdep rax, rbx, rcx",
        "pext r12, r13, r14",
        "rorx r15, r11, 7",
        "sarx rax, rbx, rcx",
        "shlx r8, r9, r10",
        "shrx r11d, r12d, r13d",
        "adcx rax, rbx",
        "adox r8, r9",
        "lzcnt rax, rbx",
        "tzcnt r8d, r9d",
        "popcnt r10, r11",
        "movbe rax, qword ptr [rdi + 8]",
        "movbe qword ptr [rsi + 16], r8",
        "crc32 eax, bl",
        "crc32 rax, r9",
        // Shifts / bit / atomics / string ops
        "shld rax, rbx, 5",
        "shrd r8, r9, cl",
        "bt rax, rbx",
        "bts r8, 12",
        "btr qword ptr [rdi], 3",
        "btc r9d, r10d",
        "bsf rax, rbx",
        "bsr r8, r9",
        "bswap r11",
        "bswap r12d",
        "lock xadd qword ptr [rdi], rax",
        "lock cmpxchg qword ptr [rdi], rbx",
        "lock cmpxchg8b qword ptr [rdi]",
        "lock cmpxchg16b xmmword ptr [rdi]",
        "rep movsb",
        "rep movsq",
        "rep stosb",
        "rep stosq",
        "repe cmpsb",
        "repne scasb",
        "lodsq",
        // System / barriers / CET / random / cache / timing / flags / MOVNT / MOVDIR / ENQCMD
        "rdtsc",
        "rdtscp",
        "cpuid",
        "lfence",
        "sfence",
        "mfence",
        "pause",
        "clflush [rdi]",
        "clflushopt [rsi + 64]",
        "clwb [rdx]",
        "prefetcht0 [rax]",
        "prefetcht1 [rbx]",
        "prefetcht2 [rcx]",
        "prefetchnta [rdx]",
        "prefetchw [rdi]",
        "rdrand rax",
        "rdseed r8",
        "rdpid r9",
        "xgetbv",
        "xsetbv",
        "xsave [rdi]",
        "xsave64 [rdi]",
        "xsavec64 [rdi]",
        "xsaveopt64 [rdi]",
        "xsaves64 [rdi]",
        "xrstor64 [rdi]",
        "xrstors64 [rdi]",
        "fxsave [rdi]",
        "fxrstor [rdi]",
        "ldmxcsr dword ptr [rdi]",
        "stmxcsr dword ptr [rdi]",
        "rdfsbase rax",
        "rdgsbase r8",
        "wrfsbase r9",
        "wrgsbase r10",
        "endbr64",
        "rdsspd eax",
        "rdsspq rax",
        "incsspd ebx",
        "incsspq r11",
        "syscall",
        "int3",
        "ud2",
        "nop",
        "xlatb",
        "lahf",
        "sahf",
        "clc",
        "stc",
        "cmc",
        "cld",
        "std",
        "cbw",
        "cwde",
        "cdqe",
        "cwd",
        "cdq",
        "cqo",
        "movnti dword ptr [rdi], eax",
        "movnti qword ptr [rdi], r8",
        "movntdq xmmword ptr [rdi], xmm1",
        "movntps xmmword ptr [rdi], xmm2",
        "movntpd xmmword ptr [rdi], xmm3",
        "movntdqa xmm4, xmmword ptr [rsi]",
        "clzero",
        "serialize",
        "enqcmd rax, [rdi]",
        "enqcmds r8, [rsi]",
        "movdiri qword ptr [rdi], rax",
        "movdir64b rax, [rsi]",
        "xend",
        "xtest",
        "xabort 7",
    ];
    assert_batch_matches_llvm_mc(&mc, "GP/BMI/ADX/CET/system", &cases, false);
}

#[test]
fn differential_sse_avx_fma_crypto_vnni_against_llvm_mc() {
    let Some(mc) = find_llvm_mc() else {
        return;
    };
    let cases = [
        // SSE / SSE2 / SSE3 / SSSE3 / SSE4.1 / SSE4.2
        "movaps xmm0, xmm1",
        "movups xmm8, xmmword ptr [rdi + 16]",
        "movdqa xmm2, xmm9",
        "addps xmm0, xmm1",
        "subpd xmm2, xmm3",
        "mulss xmm4, xmm5",
        "divsd xmm6, xmm7",
        "haddps xmm1, xmm2",
        "pshufb xmm3, xmm4",
        "palignr xmm5, xmm6, 4",
        "pmulld xmm7, xmm8",
        "pcmpistri xmm1, xmm2, 0x08",
        "roundps xmm1, xmm2, 3",
        "dpps xmm3, xmm4, 0x71",
        "pmovsxbd xmm1, xmm2",
        "pmovzxwq xmm3, xmm4",
        "pblendvb xmm1, xmm2, xmm0",
        "blendvps xmm3, xmm4, xmm0",
        // AES-NI / PCLMULQDQ / SHA-NI / GFNI
        "aesenc xmm0, xmm1",
        "aesenclast xmm2, xmm3",
        "aesdec xmm4, xmm5",
        "aesdeclast xmm6, xmm7",
        "aesimc xmm8, xmm9",
        "aeskeygenassist xmm1, xmm2, 0x01",
        "pclmulqdq xmm1, xmm2, 0x11",
        "sha1rnds4 xmm0, xmm1, 2",
        "sha1nexte xmm2, xmm3",
        "sha1msg1 xmm4, xmm5",
        "sha1msg2 xmm6, xmm7",
        "sha256rnds2 xmm1, xmm2, xmm0",
        "sha256msg1 xmm3, xmm4",
        "sha256msg2 xmm5, xmm6",
        "gf2p8mulb xmm1, xmm2",
        "gf2p8affineqb xmm3, xmm4, 0x05",
        "gf2p8affineinvqb xmm5, xmm6, 0x11",
        // AVX / AVX2 / FMA3 / F16C / VAES / VPCLMULQDQ / VNNI-INT8 / NE-CONVERT / SHA512 / SM3 / SM4
        "vaddps ymm0, ymm1, ymm2",
        "vmulpd ymm8, ymm9, ymm10",
        "vpaddd ymm3, ymm4, ymm5",
        "vpsllvd ymm1, ymm2, ymm3",
        "vpsravd ymm4, ymm5, ymm6",
        "vpbroadcastd ymm1, xmm2",
        "vpermd ymm1, ymm2, ymm3",
        "vpermq ymm4, ymm5, 0x4E",
        "vperm2i128 ymm1, ymm2, ymm3, 0x21",
        "vinserti128 ymm1, ymm2, xmm3, 1",
        "vextracti128 xmm1, ymm2, 1",
        "vpblendvb ymm1, ymm2, ymm3, ymm4",
        "vfmadd213ps ymm0, ymm1, ymm2",
        "vfmsub231pd ymm3, ymm4, ymm5",
        "vfnmadd132ss xmm1, xmm2, xmm3",
        "vfnmsub213sd xmm4, xmm5, xmm6",
        "vfmaddsub213ps ymm1, ymm2, ymm3",
        "vcvtph2ps ymm1, xmm2",
        "vcvtps2ph xmm1, ymm2, 0",
        "vaesenc ymm1, ymm2, ymm3",
        "vaesdeclast ymm4, ymm5, ymm6",
        "vpclmulqdq ymm1, ymm2, ymm3, 0x10",
        "vgf2p8mulb ymm1, ymm2, ymm3",
        "vgf2p8affineqb ymm4, ymm5, ymm6, 0x33",
        "vpdpbssd ymm1, ymm2, ymm3",
        "vpdpbsud ymm4, ymm5, ymm6",
        "vpdpbuuds ymm7, ymm8, ymm9",
        "vbcstnebf162ps ymm1, word ptr [rdi]",
        "vcvtneebf162ps ymm2, ymmword ptr [rsi]",
        "vcvtneoph2ps xmm3, xmmword ptr [rdx]",
        "vsha512msg1 ymm1, xmm2",
        "vsha512msg2 ymm3, ymm4",
        "vsha512rnds2 ymm5, ymm6, xmm7",
        "vsm3msg1 xmm1, xmm2, xmm3",
        "vsm3msg2 xmm4, xmm5, xmm6",
        "vsm3rnds2 xmm1, xmm2, xmm3, 4",
        "vsm4key4 ymm1, ymm2, ymm3",
        "vsm4rnds4 ymm4, ymm5, ymm6",
        "vzeroupper",
        "vzeroall",
    ];
    assert_batch_matches_llvm_mc(&mc, "SSE/AVX/AVX2/FMA/Crypto/VNNI", &cases, false);
}

#[test]
fn differential_avx512_opmask_amx_x87_against_llvm_mc() {
    let Some(mc) = find_llvm_mc() else {
        return;
    };
    let cases = [
        // AVX-512F / BW / DQ / VL / CD / IFMA / VBMI / VBMI2 / VNNI / BITALG / VPOPCNTDQ / FP16 / BF16 / VP2INTERSECT
        "vaddps zmm0, zmm1, zmm2",
        "vaddps zmm16 {k1}{z}, zmm17, zmm18",
        "vaddps zmm0 {k1}{z}, zmm1, dword ptr [rax + 4]{1to16}",
        "vaddps zmm0 {k2}{z}, zmm1, zmmword ptr [rdi + 64]",
        "vaddps zmm0 {k3}, zmm1, zmm2, {rn-sae}",
        "vsubpd zmm19 {k4}{z}, zmm20, zmm21, {rd-sae}",
        "vmulps ymm16 {k1}{z}, ymm17, dword ptr [rbx + 8]{1to8}",
        "vdivpd xmm22 {k5}, xmm23, qword ptr [rcx + 16]{1to2}",
        "vminps zmm1 {k1}, zmm2, zmm3, {sae}",
        "vsqrtpd zmm4 {k2}{z}, zmm5, {ru-sae}",
        "vfmadd213ps zmm16 {k1}{z}, zmm17, zmm18, {rz-sae}",
        "vfmadd231pd zmm0 {k2}, zmm1, qword ptr [rax + 16]{1to8}",
        "vmovdqa32 zmm0 {k1}{z}, zmmword ptr [rdi + 128]",
        "vmovdqu8 zmmword ptr [rsi + 64] {k3}, zmm2",
        "vpaddd zmm1 {k1}{z}, zmm2, dword ptr [rax + 4]{1to16}",
        "vpaddq zmm16, zmm17, zmm18",
        "vpmullq zmm1 {k2}{z}, zmm2, zmm3",
        "vpternlogd zmm0 {k1}{z}, zmm1, zmm2, 0x96",
        "valignq zmm3 {k2}, zmm4, zmm5, 3",
        "vprold zmm1 {k1}{z}, zmm2, 5",
        "vplzcntd zmm3 {k1}{z}, zmm4",
        "vpconflictq zmm5 {k2}, zmm6",
        "vpopcntb zmm1 {k1}{z}, zmm2",
        "vpopcntq zmm16 {k3}{z}, zmm17",
        "vpermb zmm1 {k1}{z}, zmm2, zmm3",
        "vpermt2d zmm4 {k2}, zmm5, zmm6",
        "vpshldvd zmm1 {k1}{z}, zmm2, zmm3",
        "vpshrdw zmm4 {k2}, zmm5, zmm6, 7",
        "vpmadd52luq zmm1 {k1}{z}, zmm2, zmm3",
        "vpmadd52huq zmm4 {k2}, zmm5, qword ptr [rdi + 8]{1to8}",
        "vpdpbusd zmm1 {k1}{z}, zmm2, zmm3",
        "vpdpwssd zmm4 {k2}, zmm5, dword ptr [rsi + 4]{1to16}",
        "vpshufbitqmb k1 {k2}, zmm3, zmm4",
        "vpcmpd k1 {k2}, zmm3, zmm4, 4",
        "vptestmq k3 {k4}, zmm5, zmm6",
        "vpmovd2m k1, zmm2",
        "vpmovm2q zmm3, k4",
        "vpbroadcastd zmm1 {k1}{z}, eax",
        "vpbroadcastq zmm16 {k2}{z}, r8",
        "vpmovdb xmm1 {k1}{z}, zmm2",
        "vpmovqd ymm3 {k2}, zmm4",
        "vp2intersectd k2, zmm1, zmm3",
        "vp2intersectq k4, zmm5, zmm6",
        // AVX-512 FP16 (Map5 / Map6) & BF16
        "vaddph zmm0 {k1}{z}, zmm1, zmm2, {rn-sae}",
        "vmulph zmm16 {k2}{z}, zmm17, word ptr [rax + 2]{1to32}",
        "vsqrtph zmm3 {k1}{z}, zmm4, {rz-sae}",
        "vfmadd213ph zmm5 {k3}{z}, zmm6, zmm7",
        "vfmaddcph zmm1 {k1}{z}, zmm2, zmm3",
        "vfcmulcph zmm4 {k2}, zmm5, zmm6",
        "vaddsh xmm1 {k1}{z}, xmm2, xmm3, {rn-sae}",
        "vmovsh xmm1 {k1}{z}, word ptr [rdi + 4]",
        "vmovw xmm2, eax",
        "vcvtph2psx zmm1 {k1}{z}, ymm2",
        "vcvtps2phx ymm1 {k1}{z}, zmm2, {rn-sae}",
        "vdpbf16ps zmm0 {k1}{z}, zmm1, zmm2",
        "vcvtne2ps2bf16 zmm3 {k2}{z}, zmm4, zmm5",
        "vcvtneps2bf16 ymm1 {k1}{z}, zmm2",
        // AVX-512 VAES / VPCLMULQDQ / GFNI 512-bit
        "vaesenc zmm0, zmm1, zmm2",
        "vaesdeclast zmm16, zmm17, zmm18",
        "vpclmulqdq zmm1, zmm2, zmm3, 0x01",
        "vgf2p8affineqb zmm1 {k1}{z}, zmm2, zmm3, 0x55",
        // Opmask instructions
        "kaddb k1, k2, k3",
        "kaddw k1, k2, k3",
        "kaddd k4, k5, k6",
        "kaddq k1, k2, k7",
        "kandw k1, k2, k3",
        "kandnq k4, k5, k6",
        "kmovb k1, eax",
        "kmovw k2, ecx",
        "kmovd eax, k3",
        "kmovq k4, r8",
        "kmovq r9, k5",
        "knotq k1, k2",
        "korw k3, k4, k5",
        "kortestd k1, k2",
        "ktestq k3, k4",
        "kshiftlw k1, k2, 4",
        "kshiftrq k3, k4, 7",
        "kunpckbw k1, k2, k3",
        "kunpckdq k4, k5, k6",
        "kxnorb k1, k2, k3",
        "kxorq k4, k5, k6",
        // AMX
        "ldtilecfg [rax]",
        "sttilecfg [rbx + 64]",
        "tilerelease",
        "tilezero tmm3",
        "tileloadd tmm0, [rax + rbx*2 + 16]",
        "tileloaddt1 tmm2, [r8 + r9*4]",
        "tilestored [rdi + rsi*1 + 32], tmm4",
        "tdpbssd tmm0, tmm1, tmm2",
        "tdpbsud tmm3, tmm4, tmm5",
        "tdpbusd tmm1, tmm2, tmm3",
        "tdpbuud tmm4, tmm5, tmm6",
        "tdpbf16ps tmm0, tmm1, tmm2",
        "tdpfp16ps tmm5, tmm6, tmm7",
        // x87 FPU
        "fld dword ptr [rax]",
        "fld qword ptr [rbx + 8]",
        "fld tbyte ptr [rcx]",
        "fld st(2)",
        "fst dword ptr [rax]",
        "fstp qword ptr [rbx]",
        "fstp tbyte ptr [rcx]",
        "fstp st(1)",
        "fild word ptr [rax]",
        "fild dword ptr [rax]",
        "fild qword ptr [rax]",
        "fistp qword ptr [rax]",
        "fisttp dword ptr [rax]",
        "fadd st(0), st(2)",
        "fadd st(2), st(0)",
        "faddp st(1), st(0)",
        "fsub st(0), st(1)",
        "fsubp st(2), st(0)",
        "fmul st(0), st(3)",
        "fdiv st(0), st(1)",
        "fsqrt",
        "fabs",
        "fchs",
        "fcompp",
        "fucompp",
        "fxch st(2)",
        "fld1",
        "fldz",
        "fldpi",
        "fldl2e",
        "fldl2t",
        "fldlg2",
        "fldln2",
        "fnstcw word ptr [rax]",
        "fldcw word ptr [rax]",
        "fnstsw ax",
        "fninit",
        "fwait",
        "fnclex",
        "fscale",
        "fprem",
        "fprem1",
        "frndint",
        "fsin",
        "fcos",
        "fsincos",
        "fptan",
        "fpatan",
        "f2xm1",
        "fyl2x",
        "fyl2xp1",
        "fcmovb st(0), st(1)",
        "fcmovne st(0), st(2)",
        "fcomi st(0), st(1)",
        "fucomip st(0), st(3)",
        "ffree st(1)",
        "fnop",
    ];
    assert_batch_matches_llvm_mc(&mc, "AVX-512/Opmask/AMX/x87", &cases, false);
    // `fclex` expands to `fwait` (0x9B) + `fnclex` (0xDB 0xE2) (2 output lines in llvm-mc).
    assert_eq!(whizzler_assemble_one("fclex", false), vec![0x9B, 0xDB, 0xE2]);
}

#[test]
fn att_syntax_macros_cfi_seh_and_inline_asm_v12_smoke() {
    if let Some(mc) = find_llvm_mc() {
        let att_cases = [
            "vaddps %zmm2, %zmm1, %zmm0{%k1}{z}",
            "tdpbf16ps %tmm2, %tmm1, %tmm0",
            "pdepq %rcx, %rbx, %rax",
            "endbr64",
            "serialize",
            "fldpi",
        ];
        assert_batch_matches_llvm_mc(&mc, "AT&T v1.2", &att_cases, true);
    }

    // GAS macro + DWARF CFI + AVX-512 + AMX in global_asm!
    let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
    let mut m = Module::new(target);
    m.global_asm.push(
        r#"
.macro vadd_masked dst, src1, src2
    vaddph \dst {k1}{z}, \src1, \src2, {rn-sae}
.endm
.text
.globl avx512_amx_fn
avx512_amx_fn:
    .cfi_startproc
    endbr64
    vadd_masked zmm0, zmm1, zmm2
    tdpbf16ps tmm0, tmm1, tmm2
    tilerelease
    ret
    .cfi_endproc
"#
        .to_owned(),
    );
    let ctx = ModuleCtx {
        func_syms: &[],
        data_syms: &[],
        extern_data: &[],
        first_free_sym: 1,
        pic: true,
        emit_debug: false,
        verify_regalloc: true,
        patchable_min_prefix: 0,
    };
    let out = compile_module(&m, &ctx).expect("macro+CFI+AVX512+AMX global_asm failed");
    assert_eq!(out.global_asm_functions.len(), 1);
    assert!(matches!(
        out.global_asm_functions[0].unwind,
        Some(UnwindRecord::DwarfCfi { .. })
    ));

    // inline_asm! end-to-end with concrete v1.2 instructions (AVX-512 FP16 + AMX + x87 + CET)
    let mut t_win = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
    t_win.features = CpuFeatures::X86_64(X86_64Features::x86_64_v4());
    let mut mb = ModuleBuilder::new(t_win);
    let fid = mb.declare_function("inline_v12", vec![], vec![], CallingConv::Win64);
    {
        let mut fb = mb.build_function(fid);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let _ = fb.inline_asm(
            AsmData {
                template: concat!(
                    "endbr64\n",
                    "serialize\n",
                    "vaddph zmm0 {k1}{z}, zmm1, zmm2, {rn-sae}\n",
                    "tdpbf16ps tmm0, tmm1, tmm2\n",
                    "tilerelease\n",
                    "fldpi\n",
                    "fstp st(0)"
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
        fb.finish();
    }
    let m2 = mb.finish();
    verify_module(&m2).unwrap();
    let fsyms = [SymRef(0)];
    let ctx2 = ModuleCtx {
        func_syms: &fsyms,
        data_syms: &[],
        extern_data: &[],
        first_free_sym: 1,
        pic: true,
        emit_debug: false,
        verify_regalloc: true,
        patchable_min_prefix: 0,
    };
    let compiled2 = compile_module(&m2, &ctx2).expect("inline_asm v1.2 compilation failed");
    assert!(!compiled2.functions[0].bytes.is_empty());
}

fn try_whizzler_assemble_one(line: &str, att: bool) -> Result<(Vec<u8>, Vec<wz_obj::Relocation>), String> {
    let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
    let mut m = Module::new(target);
    let dir = if att { ".att_syntax\n" } else { ".intel_syntax noprefix\n" };
    m.global_asm.push(format!(".text\n{dir}probe:\n{line}\n"));
    let ctx = ModuleCtx {
        func_syms: &[],
        data_syms: &[],
        extern_data: &[],
        first_free_sym: 1,
        pic: true,
        emit_debug: false,
        verify_regalloc: true,
        patchable_min_prefix: 0,
    };
    compile_module(&m, &ctx)
        .map(|c| {
            let f = &c.global_asm_functions[0];
            (f.bytes.clone(), f.relocs.clone())
        })
        .map_err(|e| e.to_string())
}

#[test]
fn verifier_regression_evex_bcst_mask_pos_vex_force_ambiguous_mem_and_rip_addend() {
    // Defect 2: fail-closed EVEX broadcast lane count & element width validation.
    assert!(
        try_whizzler_assemble_one("vaddps zmm0 {k1}{z}, zmm1, dword ptr [rax + 4]{1to8}", false)
            .is_err(),
        "mismatched {{1to8}} on zmm f32 must be rejected"
    );
    assert!(
        try_whizzler_assemble_one("vaddps zmm0 {k1}{z}, zmm1, qword ptr [rax + 8]{1to16}", false)
            .is_err(),
        "mismatched qword ptr with {{1to16}} on f32 must be rejected"
    );
    // Defect 2: mask / zeroing decorator only allowed on destination operand.
    assert!(
        try_whizzler_assemble_one("vaddps zmm0, zmm1{k1}, zmm2", false).is_err(),
        "mask on non-destination Intel operand must be rejected"
    );
    assert!(
        try_whizzler_assemble_one("vaddps zmm0, zmm1, zmm2{k1}{z}", false).is_err(),
        "mask/zeroing on src2 Intel operand must be rejected"
    );
    assert!(
        try_whizzler_assemble_one("vaddps %zmm2{%k1}, %zmm1, %zmm0", true).is_err(),
        "mask on non-destination AT&T operand must be rejected"
    );

    // Defect 4a: `{vex}`, `{vex2}`, `{vex3}` prefix enforcement.
    assert!(
        try_whizzler_assemble_one("{vex} vaddph zmm0, zmm1, zmm2", false).is_err(),
        "`{{vex}}` on EVEX-only zmm/FP16 form must fail closed"
    );
    assert!(
        try_whizzler_assemble_one("{vex2} vfmadd213ps xmm0, xmm1, xmm2", false).is_err(),
        "`{{vex2}}` on 0F38 map instruction requiring VEX3 must fail closed"
    );
    assert!(
        try_whizzler_assemble_one("{vex2} vaddps xmm1, xmm2, xmm8", false).is_err(),
        "`{{vex2}}` with high B-bit register requiring VEX3 must fail closed"
    );
    let (vex3_bytes, _) =
        try_whizzler_assemble_one("{vex3} vaddps xmm1, xmm2, xmm3", false)
            .expect("`{vex3} vaddps` must assemble");
    let (vex2_bytes, _) =
        try_whizzler_assemble_one("{vex2} vaddps xmm1, xmm2, xmm3", false)
            .expect("`{vex2} vaddps` must assemble");
    assert_eq!(vex3_bytes[0], 0xC4, "`{{vex3}}` must emit 3-byte 0xC4 prefix");
    assert_eq!(vex2_bytes[0], 0xC5, "`{{vex2}}` must emit 2-byte 0xC5 prefix");
    if let Some(mc) = find_llvm_mc() {
        assert_batch_matches_llvm_mc(
            &mc,
            "VEX2/VEX3 forced prefix",
            &[
                "{vex3} vaddps xmm1, xmm2, xmm3",
                "{vex2} vaddps xmm1, xmm2, xmm3",
            ],
            false,
        );
    }

    // Defect 4b: ambiguous untyped Intel memory operand fails closed.
    assert!(
        try_whizzler_assemble_one("fld [rax]", false).is_err(),
        "untyped `fld [rax]` (ambiguous m32 vs m64) must fail closed"
    );
    assert!(
        try_whizzler_assemble_one("fild [rax]", false).is_err(),
        "untyped `fild [rax]` (ambiguous m16/m32/m64) must fail closed"
    );

    // Defect 4c: AT&T `sym+4(%rip)` and `sym-8(%rip)` preserve addend in relocation.
    let (_, relocs0) = try_whizzler_assemble_one("vaddps ext_vec(%rip), %ymm1, %ymm0", true)
        .expect("AT&T RIP-rel vaddps");
    let (_, relocs_p4) = try_whizzler_assemble_one("vaddps ext_vec+4(%rip), %ymm1, %ymm0", true)
        .expect("AT&T RIP-rel +4 vaddps");
    let (_, relocs_m8) = try_whizzler_assemble_one("vaddps ext_vec-8(%rip), %ymm1, %ymm0", true)
        .expect("AT&T RIP-rel -8 vaddps");
    assert_eq!(relocs0.len(), 1);
    assert_eq!(relocs_p4[0].addend, relocs0[0].addend + 4);
    assert_eq!(relocs_m8[0].addend, relocs0[0].addend - 8);

    // Defect 4d: whitespace-separated unary sign `[rax - -8]` folds cleanly to `+8`.
    let (b_pos, _) =
        try_whizzler_assemble_one("fld dword ptr [rax + 8]", false).expect("fld +8");
    let (b_dbl_neg, _) =
        try_whizzler_assemble_one("fld dword ptr [rax - -8]", false).expect("fld - -8");
    assert_eq!(b_dbl_neg, b_pos);
}

#[test]
fn stack_register_width_survives_both_syntaxes() {
    for (intel, att, expected) in [
        ("push ax", "pushw %ax", &[0x66, 0x50][..]),
        ("pop r9w", "popw %r9w", &[0x66, 0x41, 0x59]),
        ("push r9", "pushq %r9", &[0x41, 0x51]),
        ("pop rax", "popq %rax", &[0x58]),
    ] {
        assert_eq!(whizzler_assemble_one(intel, false), expected);
        assert_eq!(whizzler_assemble_one(att, true), expected);
    }
    assert_eq!(whizzler_assemble_one("pushw $-1", true), [0x66, 0x6a, 0xff]);
    assert_eq!(whizzler_assemble_one("pushw $255", true), [0x66, 0x68, 0xff, 0x00]);
    for line in ["pushq %ax", "popw %r8d", "pushw %rax", "popl %eax"] {
        assert!(try_assemble_one(line, true).is_err(), "accepted {line}");
    }
    for line in ["push eax", "pop al"] {
        assert!(try_assemble_one(line, false).is_err(), "accepted {line}");
    }
}
