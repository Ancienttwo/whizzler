//! Target CPU feature expansion and host Apple Silicon detection for `CodegenBackend::target_config`.

use rustc_data_structures::unord::UnordSet;
use rustc_span::Symbol;

use crate::rustc_compat::{BackendInitSession, target_base_has_feature, target_spec_from_rustc};

/// Returns the rustc target-feature names implied by `-C target-cpu` on x86-64
/// (`"x86-64-v2"`, `"x86-64-v3"`, `"x86-64-v4"`, named Intel/AMD microarchitectures,
/// or `"native"`).
pub fn expand_x86_64_target_cpu(target_cpu: &str) -> Vec<&'static str> {
    const V2: &[&str] = &["cmpxchg16b", "popcnt", "sse3", "ssse3", "sse4.1", "sse4.2"];
    const V3_EXTRA: &[&str] = &[
        "avx", "avx2", "bmi1", "bmi2", "f16c", "fma", "lzcnt", "movbe", "xsave",
    ];
    const V4_EXTRA: &[&str] = &[
        "avx512f",
        "avx512bw",
        "avx512cd",
        "avx512dq",
        "avx512vl",
    ];
    const HASWELL_EXTRA: &[&str] = &["ermsb", "lahfsahf", "pclmulqdq", "rdrand", "xsaveopt"];
    const BROADWELL_EXTRA: &[&str] = &["adx", "prfchw", "rdseed"];
    const SKYLAKE_EXTRA: &[&str] = &["aes", "clflushopt", "xsavec", "xsaves"];
    const CANNONLAKE_EXTRA: &[&str] = &["avx512ifma", "avx512vbmi", "sha"];
    const ICELAKE_EXTRA: &[&str] = &[
        "avx512bitalg",
        "avx512ifma",
        "avx512vbmi",
        "avx512vbmi2",
        "avx512vnni",
        "avx512vpopcntdq",
        "gfni",
        "sha",
        "vaes",
        "vpclmulqdq",
    ];
    const TIGERLAKE_EXTRA: &[&str] = &["avx512vp2intersect", "movdir64b", "movdiri"];
    const ALDERLAKE_BASE_EXTRA: &[&str] = &[
        "adx",
        "aes",
        "avxvnni",
        "clflushopt",
        "gfni",
        "kl",
        "lahfsahf",
        "movdir64b",
        "movdiri",
        "pclmulqdq",
        "prfchw",
        "rdrand",
        "rdseed",
        "sha",
        "vaes",
        "vpclmulqdq",
        "widekl",
        "xsavec",
        "xsaveopt",
        "xsaves",
    ];
    const SPR_EXTRA: &[&str] = &[
        "amx-bf16",
        "amx-int8",
        "amx-tile",
        "avx512bf16",
        "avx512fp16",
        "avxvnni",
        "movdir64b",
        "movdiri",
    ];
    const ZNVER1_EXTRA: &[&str] = &[
        "adx",
        "aes",
        "clflushopt",
        "lahfsahf",
        "pclmulqdq",
        "prfchw",
        "rdrand",
        "rdseed",
        "sha",
        "sse4a",
        "xsavec",
        "xsaveopt",
        "xsaves",
    ];
    const ZNVER3_EXTRA: &[&str] = &["vaes", "vpclmulqdq"];
    const ZNVER4_EXTRA: &[&str] = &[
        "avx512bf16",
        "avx512bitalg",
        "avx512ifma",
        "avx512vbmi",
        "avx512vbmi2",
        "avx512vnni",
        "avx512vpopcntdq",
        "gfni",
    ];
    const ZNVER5_EXTRA: &[&str] = &["avx512vp2intersect", "avxvnni", "movdir64b", "movdiri"];

    let concat = |slices: &[&[&'static str]]| -> Vec<&'static str> {
        let cap: usize = slices.iter().map(|s| s.len()).sum();
        let mut v = Vec::with_capacity(cap);
        for s in slices {
            v.extend_from_slice(s);
        }
        v
    };

    match target_cpu {
        "x86-64-v2" => V2.to_vec(),
        "x86-64-v3" => concat(&[V2, V3_EXTRA]),
        "x86-64-v4" => concat(&[V2, V3_EXTRA, V4_EXTRA]),
        "haswell" => concat(&[V2, V3_EXTRA, HASWELL_EXTRA]),
        "broadwell" => concat(&[V2, V3_EXTRA, HASWELL_EXTRA, BROADWELL_EXTRA]),
        "skylake" => concat(&[V2, V3_EXTRA, HASWELL_EXTRA, BROADWELL_EXTRA, SKYLAKE_EXTRA]),
        "skylake-avx512" => concat(&[
            V2,
            V3_EXTRA,
            HASWELL_EXTRA,
            BROADWELL_EXTRA,
            SKYLAKE_EXTRA,
            V4_EXTRA,
        ]),
        "cascadelake" => concat(&[
            V2,
            V3_EXTRA,
            HASWELL_EXTRA,
            BROADWELL_EXTRA,
            SKYLAKE_EXTRA,
            V4_EXTRA,
            &["avx512vnni"],
        ]),
        "cooperlake" => concat(&[
            V2,
            V3_EXTRA,
            HASWELL_EXTRA,
            BROADWELL_EXTRA,
            SKYLAKE_EXTRA,
            V4_EXTRA,
            &["avx512vnni", "avx512bf16"],
        ]),
        "cannonlake" => concat(&[
            V2,
            V3_EXTRA,
            HASWELL_EXTRA,
            BROADWELL_EXTRA,
            SKYLAKE_EXTRA,
            V4_EXTRA,
            CANNONLAKE_EXTRA,
        ]),
        "icelake-client" | "icelake-server" | "rocketlake" => concat(&[
            V2,
            V3_EXTRA,
            HASWELL_EXTRA,
            BROADWELL_EXTRA,
            SKYLAKE_EXTRA,
            V4_EXTRA,
            ICELAKE_EXTRA,
        ]),
        "tigerlake" => concat(&[
            V2,
            V3_EXTRA,
            HASWELL_EXTRA,
            BROADWELL_EXTRA,
            SKYLAKE_EXTRA,
            V4_EXTRA,
            ICELAKE_EXTRA,
            TIGERLAKE_EXTRA,
        ]),
        "alderlake" | "raptorlake" => concat(&[V2, V3_EXTRA, ALDERLAKE_BASE_EXTRA]),
        "sapphirerapids" | "emeraldrapids" => concat(&[
            V2,
            V3_EXTRA,
            HASWELL_EXTRA,
            BROADWELL_EXTRA,
            SKYLAKE_EXTRA,
            V4_EXTRA,
            ICELAKE_EXTRA,
            SPR_EXTRA,
        ]),
        "graniterapids" => concat(&[
            V2,
            V3_EXTRA,
            HASWELL_EXTRA,
            BROADWELL_EXTRA,
            SKYLAKE_EXTRA,
            V4_EXTRA,
            ICELAKE_EXTRA,
            SPR_EXTRA,
            &["amx-fp16"],
        ]),
        "znver1" | "znver2" => concat(&[V2, V3_EXTRA, ZNVER1_EXTRA]),
        "znver3" => concat(&[V2, V3_EXTRA, ZNVER1_EXTRA, ZNVER3_EXTRA]),
        "znver4" => concat(&[V2, V3_EXTRA, ZNVER1_EXTRA, ZNVER3_EXTRA, V4_EXTRA, ZNVER4_EXTRA]),
        "znver5" => concat(&[
            V2,
            V3_EXTRA,
            ZNVER1_EXTRA,
            ZNVER3_EXTRA,
            V4_EXTRA,
            ZNVER4_EXTRA,
            ZNVER5_EXTRA,
        ]),
        "native" => {
            #[cfg(target_arch = "x86_64")]
            {
                let mut v = Vec::new();
                for &(feat, ok) in &[
                    ("cmpxchg16b", std::arch::is_x86_feature_detected!("cmpxchg16b")),
                    ("sse3", std::arch::is_x86_feature_detected!("sse3")),
                    ("ssse3", std::arch::is_x86_feature_detected!("ssse3")),
                    ("sse4.1", std::arch::is_x86_feature_detected!("sse4.1")),
                    ("sse4.2", std::arch::is_x86_feature_detected!("sse4.2")),
                    ("popcnt", std::arch::is_x86_feature_detected!("popcnt")),
                    ("aes", std::arch::is_x86_feature_detected!("aes")),
                    ("pclmulqdq", std::arch::is_x86_feature_detected!("pclmulqdq")),
                    ("sha", std::arch::is_x86_feature_detected!("sha")),
                    ("adx", std::arch::is_x86_feature_detected!("adx")),
                    ("rdseed", std::arch::is_x86_feature_detected!("rdseed")),
                    ("bmi1", std::arch::is_x86_feature_detected!("bmi1")),
                    ("bmi2", std::arch::is_x86_feature_detected!("bmi2")),
                    ("lzcnt", std::arch::is_x86_feature_detected!("lzcnt")),
                    ("movbe", std::arch::is_x86_feature_detected!("movbe")),
                    ("f16c", std::arch::is_x86_feature_detected!("f16c")),
                    ("xsave", std::arch::is_x86_feature_detected!("xsave")),
                    ("avx", std::arch::is_x86_feature_detected!("avx")),
                    ("avx2", std::arch::is_x86_feature_detected!("avx2")),
                    ("fma", std::arch::is_x86_feature_detected!("fma")),
                    ("avxvnni", std::arch::is_x86_feature_detected!("avxvnni")),
                    ("avx512f", std::arch::is_x86_feature_detected!("avx512f")),
                    ("avx512bw", std::arch::is_x86_feature_detected!("avx512bw")),
                    ("avx512cd", std::arch::is_x86_feature_detected!("avx512cd")),
                    ("avx512dq", std::arch::is_x86_feature_detected!("avx512dq")),
                    ("avx512vl", std::arch::is_x86_feature_detected!("avx512vl")),
                    ("avx512ifma", std::arch::is_x86_feature_detected!("avx512ifma")),
                    ("avx512vbmi", std::arch::is_x86_feature_detected!("avx512vbmi")),
                    ("avx512vbmi2", std::arch::is_x86_feature_detected!("avx512vbmi2")),
                    ("avx512vnni", std::arch::is_x86_feature_detected!("avx512vnni")),
                    ("avx512bitalg", std::arch::is_x86_feature_detected!("avx512bitalg")),
                    ("avx512bf16", std::arch::is_x86_feature_detected!("avx512bf16")),
                    ("avx512fp16", std::arch::is_x86_feature_detected!("avx512fp16")),
                    (
                        "avx512vpopcntdq",
                        std::arch::is_x86_feature_detected!("avx512vpopcntdq"),
                    ),
                    ("vaes", std::arch::is_x86_feature_detected!("vaes")),
                    ("vpclmulqdq", std::arch::is_x86_feature_detected!("vpclmulqdq")),
                    ("gfni", std::arch::is_x86_feature_detected!("gfni")),
                ] {
                    if ok {
                        v.push(feat);
                    }
                }
                v
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                Vec::new()
            }
        }
        _ => Vec::new(),
    }
}

/// Returns the rustc target-feature names implied by `-C target-cpu` (or the target's
/// default CPU, such as `"apple-m1"` on `aarch64-apple-darwin`) on AArch64.
pub fn expand_aarch64_target_cpu(target_cpu: &str) -> Vec<&'static str> {
    const APPLE_A7: &[&str] = &["aes", "neon", "pmuv3", "sha2"];
    const APPLE_A10: &[&str] = &[
        "aes", "crc", "lor", "neon", "pan", "pmuv3", "rdm", "sha2", "vh",
    ];
    const APPLE_A11: &[&str] = &[
        "aes", "crc", "dpb", "fp16", "lor", "lse", "neon", "pan", "pmuv3", "ras", "rdm", "sha2",
        "v8.1a", "v8.2a", "vh",
    ];
    const APPLE_A12: &[&str] = &[
        "aes", "crc", "dpb", "fcma", "fp16", "jsconv", "lor", "lse", "neon", "paca", "pacg", "pan",
        "pmuv3", "ras", "rcpc", "rdm", "sha2", "v8.1a", "v8.2a", "v8.3a", "vh",
    ];
    const APPLE_A13: &[&str] = &[
        "aes", "crc", "dit", "dotprod", "dpb", "fcma", "fhm", "flagm", "fp16", "jsconv", "lor",
        "lse", "lse2", "neon", "paca", "pacg", "pan", "pmuv3", "ras", "rcpc", "rcpc2", "rdm",
        "sha2", "sha3", "v8.1a", "v8.2a", "v8.3a", "v8.4a", "vh",
    ];
    const APPLE_M1: &[&str] = &[
        "aes", "crc", "dit", "dotprod", "dpb", "dpb2", "fcma", "fhm", "flagm", "flagm2", "fp16",
        "frintts", "jsconv", "lor", "lse", "lse2", "neon", "paca", "pacg", "pan", "pmuv3", "ras",
        "rcpc", "rcpc2", "rdm", "sb", "sha2", "sha3", "ssbs", "v8.1a", "v8.2a", "v8.3a", "v8.4a",
        "vh",
    ];
    const APPLE_M2_EXTRA: &[&str] = &["bf16", "bti", "ecv", "i8mm", "v8.5a", "v8.6a"];
    const APPLE_M4_EXTRA: &[&str] = &["sme", "sme-f64f64", "sme-i16i64", "sme2", "v8.7a", "wfxt"];
    const APPLE_M5_EXTRA: &[&str] = &[
        "cssc",
        "hbc",
        "mte",
        "sme-b16b16",
        "sme-f16f16",
        "sme2p1",
        "sve-b16b16",
    ];

    const CORTEX_A53: &[&str] = &["aes", "crc", "neon", "pmuv3", "sha2"];
    const CORTEX_A55: &[&str] = &[
        "aes", "crc", "dotprod", "dpb", "fp16", "lor", "lse", "neon", "pan", "pmuv3", "ras",
        "rcpc", "rdm", "sha2", "v8.1a", "v8.2a", "vh",
    ];
    const NEOVERSE_V1: &[&str] = &[
        "aes", "bf16", "crc", "dit", "dotprod", "dpb", "dpb2", "fcma", "fhm", "flagm", "fp16",
        "i8mm", "jsconv", "lor", "lse", "lse2", "neon", "paca", "pacg", "pan", "pmuv3", "rand",
        "ras", "rcpc", "rcpc2", "rdm", "sha2", "sha3", "sm4", "spe", "ssbs", "sve", "v8.1a",
        "v8.2a", "v8.3a", "v8.4a", "vh",
    ];
    const NEOVERSE_N2: &[&str] = &[
        "bf16", "bti", "crc", "dit", "dotprod", "dpb", "dpb2", "fcma", "fhm", "flagm", "flagm2",
        "fp16", "frintts", "i8mm", "jsconv", "lor", "lse", "lse2", "mte", "neon", "paca", "pacg",
        "pan", "pmuv3", "ras", "rcpc", "rcpc2", "rdm", "sb", "ssbs", "sve", "sve2", "v8.1a",
        "v8.2a", "v8.3a", "v8.4a", "v8.5a", "v9a", "vh",
    ];
    const AMPERE1: &[&str] = &[
        "aes", "bf16", "bti", "crc", "dit", "dotprod", "dpb", "dpb2", "ecv", "fcma", "flagm",
        "flagm2", "fp16", "frintts", "i8mm", "jsconv", "lor", "lse", "lse2", "neon", "paca",
        "pacg", "pan", "pmuv3", "rand", "ras", "rcpc", "rcpc2", "rdm", "sb", "sha2", "sha3",
        "ssbs", "v8.1a", "v8.2a", "v8.3a", "v8.4a", "v8.5a", "v8.6a", "vh",
    ];

    match target_cpu {
        "generic" => Vec::new(),
        "apple-a7" | "apple-a8" | "apple-a9" => APPLE_A7.to_vec(),
        "apple-a10" => APPLE_A10.to_vec(),
        "apple-a11" => APPLE_A11.to_vec(),
        "apple-a12" => APPLE_A12.to_vec(),
        "apple-a13" => APPLE_A13.to_vec(),
        "apple-a14" | "apple-m1" => APPLE_M1.to_vec(),
        "apple-a15" | "apple-a16" | "apple-a17" | "apple-m2" | "apple-m3" => {
            let mut v = Vec::with_capacity(APPLE_M1.len() + APPLE_M2_EXTRA.len());
            v.extend_from_slice(APPLE_M1);
            v.extend_from_slice(APPLE_M2_EXTRA);
            v
        }
        "apple-a18" | "apple-m4" => {
            let mut v =
                Vec::with_capacity(APPLE_M1.len() + APPLE_M2_EXTRA.len() + APPLE_M4_EXTRA.len());
            v.extend_from_slice(APPLE_M1);
            v.extend_from_slice(APPLE_M2_EXTRA);
            v.extend_from_slice(APPLE_M4_EXTRA);
            v
        }
        "apple-m5" => {
            let mut v = Vec::with_capacity(
                APPLE_M1.len() + APPLE_M2_EXTRA.len() + APPLE_M4_EXTRA.len() + APPLE_M5_EXTRA.len(),
            );
            v.extend_from_slice(APPLE_M1);
            v.extend_from_slice(APPLE_M2_EXTRA);
            v.extend_from_slice(APPLE_M4_EXTRA);
            v.extend_from_slice(APPLE_M5_EXTRA);
            v
        }
        "cortex-a53" | "cortex-a57" | "cortex-a72" => CORTEX_A53.to_vec(),
        "cortex-a55" => CORTEX_A55.to_vec(),
        "cortex-a76" => {
            let mut v = Vec::with_capacity(CORTEX_A55.len() + 1);
            v.extend_from_slice(CORTEX_A55);
            v.push("ssbs");
            v
        }
        "cortex-a78" | "neoverse-n1" => {
            let mut v = Vec::with_capacity(CORTEX_A55.len() + 2);
            v.extend_from_slice(CORTEX_A55);
            v.push("ssbs");
            v.push("spe");
            v
        }
        "cortex-x1" => {
            let mut v = Vec::with_capacity(CORTEX_A55.len() + 3);
            v.extend_from_slice(CORTEX_A55);
            v.extend_from_slice(&["lse2", "spe", "ssbs"]);
            v
        }
        "neoverse-v1" => NEOVERSE_V1.to_vec(),
        "neoverse-n2" | "cortex-x2" => NEOVERSE_N2.to_vec(),
        "cortex-x3" => {
            let mut v = Vec::with_capacity(NEOVERSE_N2.len() + 1);
            v.extend_from_slice(NEOVERSE_N2);
            v.push("spe");
            v
        }
        "neoverse-v2" => {
            let mut v = Vec::with_capacity(NEOVERSE_N2.len() + 2);
            v.extend_from_slice(NEOVERSE_N2);
            v.extend_from_slice(&["rand", "spe"]);
            v
        }
        "neoverse-n3" | "cortex-x4" => {
            let mut v = Vec::with_capacity(NEOVERSE_N2.len() + 8);
            v.extend_from_slice(NEOVERSE_N2);
            v.extend_from_slice(&["ecv", "rand", "spe", "v8.6a", "v8.7a", "v9.1a", "v9.2a", "wfxt"]);
            v
        }
        "ampere1" => AMPERE1.to_vec(),
        "ampere1a" => {
            let mut v = Vec::with_capacity(AMPERE1.len() + 2);
            v.extend_from_slice(AMPERE1);
            v.extend_from_slice(&["mte", "sm4"]);
            v
        }
        "ampere1b" => {
            let mut v = Vec::with_capacity(AMPERE1.len() + 4);
            v.extend_from_slice(AMPERE1);
            v.extend_from_slice(&["mte", "sm4", "v8.7a", "wfxt"]);
            v
        }
        "oryon-1" => {
            let mut v = Vec::with_capacity(AMPERE1.len() + 3);
            v.extend_from_slice(AMPERE1);
            v.extend_from_slice(&["fhm", "sm4", "spe"]);
            v
        }
        "grace" => {
            let mut v = Vec::with_capacity(NEOVERSE_N2.len() + 5);
            v.extend_from_slice(NEOVERSE_N2);
            v.extend_from_slice(&["aes", "sha2", "sha3", "sm4", "spe"]);
            v
        }
        "native" => detect_native_aarch64_features(),
        _ => Vec::new(),
    }
}

#[cfg(target_arch = "aarch64")]
fn detect_native_aarch64_features() -> Vec<&'static str> {
    #[cfg(target_os = "macos")]
    {
        if let Some(cpu) = detect_macos_apple_silicon_cpu() {
            return expand_aarch64_target_cpu(cpu);
        }
    }

    let mut v = Vec::new();
    for &(feat, ok) in &[
        ("neon", std::arch::is_aarch64_feature_detected!("neon")),
        ("aes", std::arch::is_aarch64_feature_detected!("aes")),
        ("sha2", std::arch::is_aarch64_feature_detected!("sha2")),
        ("sha3", std::arch::is_aarch64_feature_detected!("sha3")),
        ("sm4", std::arch::is_aarch64_feature_detected!("sm4")),
        ("crc", std::arch::is_aarch64_feature_detected!("crc")),
        ("lse", std::arch::is_aarch64_feature_detected!("lse")),
        ("lse2", std::arch::is_aarch64_feature_detected!("lse2")),
        ("rdm", std::arch::is_aarch64_feature_detected!("rdm")),
        ("rcpc", std::arch::is_aarch64_feature_detected!("rcpc")),
        ("rcpc2", std::arch::is_aarch64_feature_detected!("rcpc2")),
        ("dotprod", std::arch::is_aarch64_feature_detected!("dotprod")),
        ("fp16", std::arch::is_aarch64_feature_detected!("fp16")),
        ("fhm", std::arch::is_aarch64_feature_detected!("fhm")),
        ("dit", std::arch::is_aarch64_feature_detected!("dit")),
        ("flagm", std::arch::is_aarch64_feature_detected!("flagm")),
        ("ssbs", std::arch::is_aarch64_feature_detected!("ssbs")),
        ("sb", std::arch::is_aarch64_feature_detected!("sb")),
        ("paca", std::arch::is_aarch64_feature_detected!("paca")),
        ("pacg", std::arch::is_aarch64_feature_detected!("pacg")),
        ("dpb", std::arch::is_aarch64_feature_detected!("dpb")),
        ("dpb2", std::arch::is_aarch64_feature_detected!("dpb2")),
        ("frintts", std::arch::is_aarch64_feature_detected!("frintts")),
        ("i8mm", std::arch::is_aarch64_feature_detected!("i8mm")),
        ("f32mm", std::arch::is_aarch64_feature_detected!("f32mm")),
        ("f64mm", std::arch::is_aarch64_feature_detected!("f64mm")),
        ("bf16", std::arch::is_aarch64_feature_detected!("bf16")),
        ("rand", std::arch::is_aarch64_feature_detected!("rand")),
        ("bti", std::arch::is_aarch64_feature_detected!("bti")),
        ("mte", std::arch::is_aarch64_feature_detected!("mte")),
        ("jsconv", std::arch::is_aarch64_feature_detected!("jsconv")),
        ("fcma", std::arch::is_aarch64_feature_detected!("fcma")),
        ("sve", std::arch::is_aarch64_feature_detected!("sve")),
        ("sve2", std::arch::is_aarch64_feature_detected!("sve2")),
        ("sve2-aes", std::arch::is_aarch64_feature_detected!("sve2-aes")),
        ("sve2-sm4", std::arch::is_aarch64_feature_detected!("sve2-sm4")),
        ("sve2-sha3", std::arch::is_aarch64_feature_detected!("sve2-sha3")),
        (
            "sve2-bitperm",
            std::arch::is_aarch64_feature_detected!("sve2-bitperm"),
        ),
        ("tme", std::arch::is_aarch64_feature_detected!("tme")),
    ] {
        if ok {
            v.push(feat);
        }
    }
    #[cfg(target_os = "macos")]
    {
        // Unknown future Apple Silicon family: ensure at least the matching M-series
        // baseline ISA features (v8.1a..v8.7a, vh, lor, pan, etc.) are present alongside
        // dynamically probed features.
        let fallback_cpu = if sysctl_u32(c"hw.optional.arm.FEAT_SME").unwrap_or(0) != 0 {
            "apple-m4"
        } else if std::arch::is_aarch64_feature_detected!("bf16")
            && std::arch::is_aarch64_feature_detected!("i8mm")
        {
            "apple-m2"
        } else {
            "apple-m1"
        };
        for feat in expand_aarch64_target_cpu(fallback_cpu) {
            if !v.contains(&feat) {
                v.push(feat);
            }
        }
    }
    v
}

#[cfg(not(target_arch = "aarch64"))]
fn detect_native_aarch64_features() -> Vec<&'static str> {
    Vec::new()
}

#[cfg(all(target_arch = "aarch64", target_os = "macos"))]
fn sysctl_u32(name: &std::ffi::CStr) -> Option<u32> {
    let mut value: u32 = 0;
    let mut size = std::mem::size_of::<u32>();
    // SAFETY: `name` is a valid NUL-terminated C string and `value`/`size` point to valid stack storage.
    let rc = unsafe {
        libc::sysctlbyname(
            name.as_ptr(),
            (&mut value as *mut u32).cast::<libc::c_void>(),
            &mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc == 0 && size == std::mem::size_of::<u32>() {
        Some(value)
    } else {
        None
    }
}

#[cfg(all(target_arch = "aarch64", target_os = "macos"))]
fn detect_macos_apple_silicon_cpu() -> Option<&'static str> {
    // Values from Apple XNU <mach/machine.h> (CPUFAMILY_ARM_*), matching LLVM's Host.cpp.
    match sysctl_u32(c"hw.cpufamily")? {
        0x37a0_9642 => Some("apple-a7"),  // CPUFAMILY_ARM_CYCLONE
        0x2c91_a47e => Some("apple-a8"),  // CPUFAMILY_ARM_TYPHOON
        0x92fb_37c8 => Some("apple-a9"),  // CPUFAMILY_ARM_TWISTER
        0x67ce_ee93 => Some("apple-a10"), // CPUFAMILY_ARM_HURRICANE
        0xe81e_7ef6 => Some("apple-a11"), // CPUFAMILY_ARM_MONSOON_MISTRAL
        0x07d3_4b9f => Some("apple-a12"), // CPUFAMILY_ARM_VORTEX_TEMPEST
        0x4625_04d2 => Some("apple-a13"), // CPUFAMILY_ARM_LIGHTNING_THUNDER
        0x1b58_8bb3 => Some("apple-m1"),  // CPUFAMILY_ARM_FIRESTORM_ICESTORM
        0xda33_d83d => Some("apple-m2"),  // CPUFAMILY_ARM_BLIZZARD_AVALANCHE
        0x8765_edea => Some("apple-a16"), // CPUFAMILY_ARM_EVEREST_SAWTOOTH
        0x2876_f5b5 => Some("apple-a17"), // CPUFAMILY_ARM_COLL
        0xfa33_415e | 0x5f4d_ea93 | 0x7201_5832 => Some("apple-m3"), // IBIZA / LOBOS / PALMA
        0x6f51_29ac | 0x17d5_b93a | 0x1d5a_87e8 | 0x75d4_acb9 | 0x2045_26d0 => Some("apple-m4"), // DONAN / BRAVA / HIDRA / TAHITI / TUPAI
        0xf76c_5b1a | 0xab34_5f09 | 0x01d7_a72b | 0x6d0c_cb0c | 0x7db5_6df1 | 0x3765_2b0c => {
            Some("apple-m5") // SOTRA / THERA / TILOS / KOMODO / BORNEO / NEVIS
        }
        _ => None,
    }
}

fn remove_feature_and_dependents(enabled: &mut UnordSet<Symbol>, feat: &str) {
    const AVX512_ALL: &[&str] = &[
        "avx512f",
        "avx512bw",
        "avx512cd",
        "avx512dq",
        "avx512vl",
        "avx512ifma",
        "avx512vbmi",
        "avx512vbmi2",
        "avx512vnni",
        "avx512bitalg",
        "avx512bf16",
        "avx512fp16",
        "avx512vp2intersect",
        "avx512vpopcntdq",
    ];
    let (base, clear_avx512): (&[&str], bool) = match feat {
        "sse3" => (&["sse3", "ssse3", "sse4.1", "sse4.2", "avx", "avx2", "fma", "f16c", "avxvnni"], true),
        "ssse3" => (&["ssse3", "sse4.1", "sse4.2", "avx", "avx2", "fma", "f16c", "avxvnni"], true),
        "sse4.1" => (&["sse4.1", "sse4.2", "avx", "avx2", "fma", "f16c", "avxvnni"], true),
        "sse4.2" => (&["sse4.2", "avx", "avx2", "fma", "f16c", "avxvnni"], true),
        "xsave" => (&["xsave", "avx", "avx2", "fma", "f16c", "avxvnni"], true),
        "avx" => (&["avx", "avx2", "fma", "f16c", "avxvnni", "vaes", "vpclmulqdq"], true),
        "avx2" => (&["avx2", "avxvnni"], true),
        "avx512f" => (&[], true),
        "aes" => (&["aes", "vaes"], false),
        "pclmulqdq" => (&["pclmulqdq", "vpclmulqdq"], false),
        other => {
            enabled.remove(&Symbol::intern(other));
            return;
        }
    };
    for &d in base {
        enabled.remove(&Symbol::intern(d));
    }
    if clear_avx512 {
        for &d in AVX512_ALL {
            enabled.remove(&Symbol::intern(d));
        }
    }
}

pub(crate) fn compute_enabled_target_features(sess: &BackendInitSession) -> UnordSet<Symbol> {
    let features_map = sess.target.rust_target_features_map();
    let mut enabled: UnordSet<Symbol> = UnordSet::default();
    for &(feat, _, _) in sess.target.rust_target_features() {
        if target_base_has_feature(&sess.target, feat) {
            for implied in sess.target.implied_target_features(feat, &features_map) {
                enabled.insert(Symbol::intern(implied));
            }
        }
    }
    let spec = target_spec_from_rustc(&sess.target);
    let target_cpu = sess
        .opts
        .cg
        .target_cpu
        .as_deref()
        .unwrap_or(sess.target.cpu.as_ref());
    let cpu_features = match spec.arch {
        wz_target::Arch::X86_64 => expand_x86_64_target_cpu(target_cpu),
        wz_target::Arch::AArch64 => expand_aarch64_target_cpu(target_cpu),
        wz_target::Arch::Wasm32 => Vec::new(),
    };
    for feat in cpu_features {
        if features_map.contains_key(feat) {
            for implied in sess.target.implied_target_features(feat, &features_map) {
                enabled.insert(Symbol::intern(implied));
            }
        }
    }
    for entry in sess.opts.cg.target_feature.split(',') {
        let entry = entry.trim();
        if let Some(feat) = entry.strip_prefix('+') {
            if features_map.contains_key(feat) {
                for implied in sess.target.implied_target_features(feat, &features_map) {
                    enabled.insert(Symbol::intern(implied));
                }
            }
        } else if let Some(feat) = entry.strip_prefix('-') {
            remove_feature_and_dependents(&mut enabled, feat);
            // Dynamically remove every enabled target feature whose transitive
            // implications include `feat` (e.g., `-lse` clears `v8.1a`..`v8.4a`,
            // `-fp16` clears `fhm`, `-sha2` clears `sha3`, `-neon` clears `aes`/`sha2`/`dotprod`/...).
            for &(candidate, _, _) in sess.target.rust_target_features() {
                let sym = Symbol::intern(candidate);
                if enabled.contains(&sym)
                    && sess
                        .target
                        .implied_target_features(candidate, &features_map)
                        .into_iter()
                        .any(|implied| implied == feat)
                {
                    enabled.remove(&sym);
                }
            }
        }
    }
    enabled
}

// ---------------------------------------------------------------------------
// Compiler build identity & object cache key
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn named_x86_64_cpus_expand_expected_feature_sets() {
        let haswell = expand_x86_64_target_cpu("haswell");
        assert!(haswell.contains(&"avx2"));
        assert!(haswell.contains(&"fma"));
        assert!(haswell.contains(&"pclmulqdq"));
        assert!(!haswell.contains(&"adx"));
        assert!(!haswell.contains(&"aes"));

        let broadwell = expand_x86_64_target_cpu("broadwell");
        assert!(broadwell.contains(&"adx"));
        assert!(broadwell.contains(&"rdseed"));
        assert!(!broadwell.contains(&"aes"));

        let skylake = expand_x86_64_target_cpu("skylake");
        assert!(skylake.contains(&"aes"));
        assert!(skylake.contains(&"xsavec"));
        assert!(!skylake.contains(&"avx512f"));

        let skx = expand_x86_64_target_cpu("skylake-avx512");
        assert!(skx.contains(&"avx512f"));
        assert!(skx.contains(&"avx512vl"));
        assert!(!skx.contains(&"avx512vnni"));

        let clx = expand_x86_64_target_cpu("cascadelake");
        assert!(clx.contains(&"avx512vnni"));
        assert!(!clx.contains(&"avx512bf16"));

        let cpx = expand_x86_64_target_cpu("cooperlake");
        assert!(cpx.contains(&"avx512bf16"));

        let cnl = expand_x86_64_target_cpu("cannonlake");
        assert!(cnl.contains(&"sha"));
        assert!(cnl.contains(&"avx512ifma"));
        assert!(cnl.contains(&"avx512vbmi"));

        for cpu in ["icelake-client", "icelake-server", "rocketlake"] {
            let f = expand_x86_64_target_cpu(cpu);
            assert!(f.contains(&"avx512vbmi2"), "{cpu}");
            assert!(f.contains(&"avx512bitalg"), "{cpu}");
            assert!(f.contains(&"avx512vpopcntdq"), "{cpu}");
            assert!(f.contains(&"vaes"), "{cpu}");
            assert!(f.contains(&"vpclmulqdq"), "{cpu}");
            assert!(f.contains(&"gfni"), "{cpu}");
        }
        assert!(expand_x86_64_target_cpu("tigerlake").contains(&"avx512vp2intersect"));

        for cpu in ["alderlake", "raptorlake"] {
            let f = expand_x86_64_target_cpu(cpu);
            assert!(f.contains(&"avxvnni"), "{cpu}");
            assert!(f.contains(&"vaes"), "{cpu}");
            assert!(f.contains(&"gfni"), "{cpu}");
            assert!(!f.contains(&"avx512f"), "{cpu} must not enable AVX-512");
        }

        for cpu in ["sapphirerapids", "emeraldrapids", "graniterapids"] {
            let f = expand_x86_64_target_cpu(cpu);
            assert!(f.contains(&"avx512bf16"), "{cpu}");
            assert!(f.contains(&"avx512fp16"), "{cpu}");
            assert!(f.contains(&"avxvnni"), "{cpu}");
            assert!(f.contains(&"amx-tile"), "{cpu}");
        }
        assert!(expand_x86_64_target_cpu("graniterapids").contains(&"amx-fp16"));
        assert!(!expand_x86_64_target_cpu("sapphirerapids").contains(&"amx-fp16"));

        for cpu in ["znver1", "znver2"] {
            let f = expand_x86_64_target_cpu(cpu);
            assert!(f.contains(&"sha"), "{cpu}");
            assert!(f.contains(&"sse4a"), "{cpu}");
            assert!(!f.contains(&"vaes"), "{cpu}");
        }
        let znver3 = expand_x86_64_target_cpu("znver3");
        assert!(znver3.contains(&"vaes"));
        assert!(znver3.contains(&"vpclmulqdq"));
        assert!(!znver3.contains(&"avx512f"));

        let znver4 = expand_x86_64_target_cpu("znver4");
        assert!(znver4.contains(&"avx512f"));
        assert!(znver4.contains(&"avx512bf16"));
        assert!(znver4.contains(&"gfni"));
        assert!(!znver4.contains(&"avxvnni"));

        let znver5 = expand_x86_64_target_cpu("znver5");
        assert!(znver5.contains(&"avxvnni"));
        assert!(znver5.contains(&"avx512vp2intersect"));
    }

    #[test]
    fn named_aarch64_cpus_expand_expected_feature_sets() {
        let a78 = expand_aarch64_target_cpu("cortex-a78");
        assert!(a78.contains(&"dotprod"));
        assert!(a78.contains(&"lse"));
        assert!(a78.contains(&"spe"));
        assert!(a78.contains(&"ssbs"));

        let v2 = expand_aarch64_target_cpu("neoverse-v2");
        assert!(v2.contains(&"sve2"));
        assert!(v2.contains(&"bf16"));
        assert!(v2.contains(&"i8mm"));
        assert!(v2.contains(&"rand"));
        assert!(v2.contains(&"spe"));

        let n3 = expand_aarch64_target_cpu("neoverse-n3");
        assert!(n3.contains(&"sve2"));
        assert!(n3.contains(&"v9.2a"));
        assert!(n3.contains(&"wfxt"));

        let amp1 = expand_aarch64_target_cpu("ampere1");
        assert!(amp1.contains(&"aes"));
        assert!(amp1.contains(&"sha3"));
        assert!(amp1.contains(&"bf16"));
        assert!(!amp1.contains(&"mte"));
        assert!(!amp1.contains(&"sve"));

        let amp1a = expand_aarch64_target_cpu("ampere1a");
        assert!(amp1a.contains(&"mte"));
        assert!(amp1a.contains(&"sm4"));

        let oryon = expand_aarch64_target_cpu("oryon-1");
        assert!(oryon.contains(&"aes"));
        assert!(oryon.contains(&"fhm"));
        assert!(oryon.contains(&"sm4"));
        assert!(oryon.contains(&"spe"));
        assert!(oryon.contains(&"i8mm"));
        assert!(!oryon.contains(&"sve"));

        let grace = expand_aarch64_target_cpu("grace");
        assert!(grace.contains(&"sve2"));
        assert!(grace.contains(&"aes"));
        assert!(grace.contains(&"sha3"));
        assert!(grace.contains(&"sm4"));
        assert!(grace.contains(&"spe"));

        for cpu in [
            "apple-m1",
            "apple-m2",
            "apple-m3",
            "apple-m4",
            "apple-a14",
            "apple-a15",
            "apple-a16",
            "apple-a17",
            "apple-a18",
            "neoverse-v1",
            "neoverse-n2",
            "neoverse-v2",
            "cortex-x1",
            "cortex-x2",
            "cortex-x3",
            "cortex-x4",
            "oryon-1",
            "grace",
            "ampere1",
            "ampere1a",
            "ampere1b",
        ] {
            let expanded = expand_aarch64_target_cpu(cpu);
            assert!(expanded.contains(&"lse2"), "expected lse2 on ARMv8.4+ CPU {cpu}");
        }
        for pre_v84 in ["cortex-a53", "cortex-a55", "apple-a12"] {
            assert!(
                !expand_aarch64_target_cpu(pre_v84).contains(&"lse2"),
                "unexpected lse2 on pre-ARMv8.4 CPU {pre_v84}"
            );
        }
    }
}
