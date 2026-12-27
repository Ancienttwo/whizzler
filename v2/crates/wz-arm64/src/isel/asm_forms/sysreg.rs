use super::super::{CodegenError, SysReg, parse_generic_sysreg};
pub(crate) fn sysreg(tok: &str, write: bool) -> Result<SysReg, CodegenError> {
    let low = tok.trim().to_ascii_lowercase();
    if write
        && (low.starts_with("id_")
            || matches!(
                low.as_str(),
                "currentel"
                    | "midr_el1"
                    | "cntvct_el0"
                    | "cntpct_el0"
                    | "ctr_el0"
                    | "dczid_el0"
                    | "rndr"
                    | "rndrrs"
            ))
    {
        return Err(CodegenError::unsupported(
            "write to read-only system register",
        ));
    }
    match low.as_str() {
        "cntvct_el0" => Ok(SysReg::CntvctEl0),
        "cntfrq_el0" => Ok(SysReg::CntfrqEl0),
        "tpidr_el0" => Ok(SysReg::TpidrEl0),
        "tpidrro_el0" => Ok(SysReg::TpidrroEl0),
        "nzcv" => Ok(SysReg::Nzcv),
        "dit" => Ok(SysReg::Dit),
        "fpcr" => Ok(SysReg::Fpcr),
        "fpsr" => Ok(SysReg::Fpsr),
        "rndr" => Ok(SysReg::Raw {
            op0: 3,
            op1: 3,
            crn: 2,
            crm: 4,
            op2: 0,
        }),
        "rndrrs" => Ok(SysReg::Raw {
            op0: 3,
            op1: 3,
            crn: 2,
            crm: 4,
            op2: 1,
        }),
        "id_aa64pfr0_el1" => Ok(SysReg::Raw {
            op0: 3,
            op1: 0,
            crn: 0,
            crm: 4,
            op2: 0,
        }),
        "id_aa64pfr1_el1" => Ok(SysReg::Raw {
            op0: 3,
            op1: 0,
            crn: 0,
            crm: 4,
            op2: 1,
        }),
        "id_aa64zfr0_el1" => Ok(SysReg::Raw {
            op0: 3,
            op1: 0,
            crn: 0,
            crm: 4,
            op2: 4,
        }),
        "id_aa64isar0_el1" => Ok(SysReg::Raw {
            op0: 3,
            op1: 0,
            crn: 0,
            crm: 6,
            op2: 0,
        }),
        "id_aa64isar1_el1" => Ok(SysReg::Raw {
            op0: 3,
            op1: 0,
            crn: 0,
            crm: 6,
            op2: 1,
        }),
        "id_aa64isar2_el1" => Ok(SysReg::Raw {
            op0: 3,
            op1: 0,
            crn: 0,
            crm: 6,
            op2: 2,
        }),
        "id_aa64mmfr0_el1" => Ok(SysReg::Raw {
            op0: 3,
            op1: 0,
            crn: 0,
            crm: 7,
            op2: 0,
        }),
        "id_aa64mmfr1_el1" => Ok(SysReg::Raw {
            op0: 3,
            op1: 0,
            crn: 0,
            crm: 7,
            op2: 1,
        }),
        "id_aa64mmfr2_el1" => Ok(SysReg::Raw {
            op0: 3,
            op1: 0,
            crn: 0,
            crm: 7,
            op2: 2,
        }),
        "midr_el1" => Ok(SysReg::Raw {
            op0: 3,
            op1: 0,
            crn: 0,
            crm: 0,
            op2: 0,
        }),
        "ctr_el0" => Ok(SysReg::Raw {
            op0: 3,
            op1: 3,
            crn: 0,
            crm: 0,
            op2: 1,
        }),
        "dczid_el0" => Ok(SysReg::Raw {
            op0: 3,
            op1: 3,
            crn: 0,
            crm: 0,
            op2: 7,
        }),
        "cntpct_el0" => Ok(SysReg::Raw {
            op0: 3,
            op1: 3,
            crn: 14,
            crm: 0,
            op2: 1,
        }),
        "pmccntr_el0" => Ok(SysReg::Raw {
            op0: 3,
            op1: 3,
            crn: 9,
            crm: 13,
            op2: 0,
        }),
        "currentel" => Ok(SysReg::Raw {
            op0: 3,
            op1: 0,
            crn: 4,
            crm: 2,
            op2: 2,
        }),
        "daif" => Ok(SysReg::Raw {
            op0: 3,
            op1: 3,
            crn: 4,
            crm: 2,
            op2: 1,
        }),
        other => {
            if let Some(reg) = parse_generic_sysreg(other).or_else(|| named(other, write)) {
                Ok(reg)
            } else {
                Err(CodegenError::unsupported(&format!(
                    "inline asm system register `{other}`"
                )))
            }
        }
    }
}

// Arm A-profile system register fields (op0, op1, CRn, CRm, op2).
// Encoded families use the architectural index rather than a per-name word.
fn named(name: &str, write: bool) -> Option<SysReg> {
    let raw = |op0, op1, crn, crm, op2| {
        Some(SysReg::Raw {
            op0,
            op1,
            crn,
            crm,
            op2,
        })
    };
    let index = |prefix: &str, suffix: &str, max: u8| {
        let text = name.strip_prefix(prefix)?.strip_suffix(suffix)?;
        let n = text.parse::<u8>().ok()?;
        (n <= max && n.to_string() == text).then_some(n)
    };
    for (p, op2) in [("dbgbvr", 4), ("dbgbcr", 5), ("dbgwvr", 6), ("dbgwcr", 7)] {
        if let Some(i) = index(p, "_el1", 15) {
            return raw(2, 0, 0, i, op2);
        }
    }
    for (p, crm) in [("pmevcntr", 8), ("pmevtyper", 12)] {
        if let Some(i) = index(p, "_el0", 30) {
            return raw(3, 3, 14, crm + i / 8, i % 8);
        }
    }
    if !write {
        for (p, crm, op2, max) in [
            ("id_pfr", 1, 0, 1),
            ("id_mmfr", 1, 4, 3),
            ("id_isar", 2, 0, 5),
            ("mvfr", 3, 0, 2),
            ("id_aa64dfr", 5, 0, 2),
            ("id_aa64afr", 5, 4, 1),
            ("id_aa64isar", 6, 0, 3),
            ("id_aa64mmfr", 7, 0, 4),
            ("id_aa64pfr", 4, 0, 2),
        ] {
            if let Some(i) = index(p, "_el1", max) {
                return raw(3, 0, 0, crm, op2 + i);
            }
        }
    }
    if let Some((stem, el)) = name.rsplit_once("_el") {
        let op1 = match el {
            "1" => 0,
            "2" => 4,
            "3" => 6,
            "12" => 5,
            _ => 3,
        };
        if op1 != 3 {
            let fields = match stem {
                "sctlr" => Some((1, 0, 0)),
                "actlr" => Some((1, 0, 1)),
                "sctlr2" => Some((1, 0, 3)),
                "ttbr0" => Some((2, 0, 0)),
                "ttbr1" if el == "1" || el == "12" || el == "2" => Some((2, 0, 1)),
                "tcr" => Some((2, 0, 2)),
                "tcr2" if el != "3" => Some((2, 0, 3)),
                "spsr" => Some((4, 0, 0)),
                "elr" => Some((4, 0, 1)),
                "afsr0" => Some((5, 1, 0)),
                "afsr1" => Some((5, 1, 1)),
                "esr" => Some((5, 2, 0)),
                "far" => Some((6, 0, 0)),
                "mair" => Some((10, 2, 0)),
                "mair2" => Some((10, if el == "2" || el == "3" { 1 } else { 2 }, 1)),
                "amair" => Some((10, 3, 0)),
                "amair2" => Some((10, 3, 1)),
                "pire0" if el != "3" => Some((10, 2, 2)),
                "pir" => Some((10, 2, 3)),
                "por" => Some((10, 2, 4)),
                "vbar" => Some((12, 0, 0)),
                "rvbar" if !write && el != "12" => Some((12, 0, 1)),
                "rmr" if el != "12" => Some((12, 0, 2)),
                "tpidr" if el != "12" => Some((13, 0, if el == "1" { 4 } else { 2 })),
                _ => None,
            };
            if let Some((crn, crm, op2)) = fields {
                return raw(3, op1, crn, crm, op2);
            }
        }
    }
    let debug = match name {
        "osdtrrx_el1" => Some((0, 0, 0, 2)),
        "mdccint_el1" => Some((0, 0, 2, 0)),
        "mdscr_el1" => Some((0, 0, 2, 2)),
        "osdtrtx_el1" => Some((0, 0, 3, 2)),
        "oseccr_el1" => Some((0, 0, 6, 2)),
        "mdrar_el1" if !write => Some((0, 1, 0, 0)),
        "oslar_el1" if write => Some((0, 1, 0, 4)),
        "oslsr_el1" if !write => Some((0, 1, 1, 4)),
        "osdlr_el1" => Some((0, 1, 3, 4)),
        "dbgprcr_el1" => Some((0, 1, 4, 4)),
        "dbgclaimset_el1" => Some((0, 7, 8, 6)),
        "dbgclaimclr_el1" => Some((0, 7, 9, 6)),
        "dbgauthstatus_el1" if !write => Some((0, 7, 14, 6)),
        "teecr32_el1" => Some((2, 0, 0, 0)),
        "teehbr32_el1" => Some((2, 1, 0, 0)),
        "mdccsr_el0" if !write => Some((3, 0, 1, 0)),
        "dbgdtr_el0" => Some((3, 0, 4, 0)),
        "dbgdtrrx_el0" if !write => Some((3, 0, 5, 0)),
        "dbgdtrtx_el0" if write => Some((3, 0, 5, 0)),
        "dbgvcr32_el2" => Some((4, 0, 7, 0)),
        _ => None,
    };
    if let Some((op1, n, m, o)) = debug {
        return raw(2, op1, n, m, o);
    }
    let (op1, n, m, o) = match name {
        "mpidr_el1" if !write => (0, 0, 0, 5),
        "revidr_el1" if !write => (0, 0, 0, 6),
        "id_dfr0_el1" => (0, 0, 1, 2),
        "id_afr0_el1" => (0, 0, 1, 3),
        "id_mmfr4_el1" => (0, 0, 2, 6),
        "id_mmfr5_el1" => (0, 0, 3, 6),
        "id_dfr1_el1" => (0, 0, 3, 5),
        "ccsidr_el1" if !write => (1, 0, 0, 0),
        "clidr_el1" if !write => (1, 0, 0, 1),
        "ccsidr2_el1" if !write => (1, 0, 0, 2),
        "aidr_el1" if !write => (1, 0, 0, 7),
        "csselr_el1" => (2, 0, 0, 0),
        "cpacr_el1" => (0, 1, 0, 2),
        "vpidr_el2" => (4, 0, 0, 0),
        "vmpidr_el2" => (4, 0, 0, 5),
        "hcr_el2" => (4, 1, 1, 0),
        "mdcr_el2" => (4, 1, 1, 1),
        "cptr_el2" => (4, 1, 1, 2),
        "hstr_el2" => (4, 1, 1, 3),
        "hacr_el2" => (4, 1, 1, 7),
        "vttbr_el2" => (4, 2, 1, 0),
        "vtcr_el2" => (4, 2, 1, 2),
        "dacr32_el2" => (4, 3, 0, 0),
        "ifsr32_el2" => (4, 5, 0, 1),
        "fpexc32_el2" => (4, 5, 3, 0),
        "hpfar_el2" => (4, 6, 0, 4),
        "scr_el3" => (6, 1, 1, 0),
        "sder32_el3" => (6, 1, 1, 1),
        "cptr_el3" => (6, 1, 1, 2),
        "mdcr_el3" => (6, 1, 3, 1),
        "sp_el0" => (0, 4, 1, 0),
        "sp_el1" => (4, 4, 1, 0),
        "sp_el2" => (6, 4, 1, 0),
        "spsel" => (0, 4, 2, 0),
        "spsr_irq" => (4, 4, 3, 0),
        "spsr_abt" => (4, 4, 3, 1),
        "spsr_und" => (4, 4, 3, 2),
        "spsr_fiq" => (4, 4, 3, 3),
        "dspsr_el0" => (3, 4, 5, 0),
        "dlr_el0" => (3, 4, 5, 1),
        "par_el1" => (0, 7, 4, 0),
        "pmcr_el0" => (3, 9, 12, 0),
        "pmcntenset_el0" => (3, 9, 12, 1),
        "pmcntenclr_el0" => (3, 9, 12, 2),
        "pmovsclr_el0" => (3, 9, 12, 3),
        "pmswinc_el0" if write => (3, 9, 12, 4),
        "pmselr_el0" => (3, 9, 12, 5),
        "pmceid0_el0" if !write => (3, 9, 12, 6),
        "pmceid1_el0" if !write => (3, 9, 12, 7),
        "pmxevtyper_el0" => (3, 9, 13, 1),
        "pmxevcntr_el0" => (3, 9, 13, 2),
        "pmuserenr_el0" => (3, 9, 14, 0),
        "pmintenset_el1" => (0, 9, 14, 1),
        "pmintenclr_el1" => (0, 9, 14, 2),
        "pmovsset_el0" => (3, 9, 14, 3),
        "pmmir_el1" if !write => (0, 9, 14, 6),
        "pmccfiltr_el0" => (3, 14, 15, 7),
        "por_el0" => (3, 10, 2, 4),
        "s2pir_el2" => (4, 10, 2, 5),
        "s2por_el1" => (0, 10, 2, 5),
        "isr_el1" if !write => (0, 12, 1, 0),
        "contextidr_el1" => (0, 13, 0, 1),
        "cntkctl_el1" => (0, 14, 1, 0),
        "cnthctl_el2" => (4, 14, 1, 0),
        "cntvoff_el2" => (4, 14, 0, 3),
        _ => {
            let (timer, rest) = name.split_once('_')?;
            let (op1, crm, suffix) = match timer {
                "cntp" => (3, 2, "el0"),
                "cntv" => (3, 3, "el0"),
                "cnthp" => (4, 2, "el2"),
                "cntps" => (7, 2, "el1"),
                _ => return None,
            };
            let (kind, el) = rest.split_once('_')?;
            if el != suffix {
                return None;
            }
            (
                op1,
                14,
                crm,
                match kind {
                    "tval" => 0,
                    "ctl" => 1,
                    "cval" => 2,
                    _ => return None,
                },
            )
        }
    };
    raw(3, op1, n, m, o)
}
