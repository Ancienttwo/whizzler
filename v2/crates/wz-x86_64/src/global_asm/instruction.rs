//! Clean-room x86-64 instruction parser (Intel & AT&T syntax) and `Assembler` emitter
//! for module-level `global_asm!` functions.

use rustc_hash::{FxHashMap, FxHashSet};

use crate::CodegenError;
use crate::enc::{
    AluOp, Assembler, Cc, Gpr, GprRm, GprSize, LabelId, Mem, Scale, Segment, ShiftOp, SymRef,
    SymReloc, VecReg, VecRm, VecWidth,
};

use super::data::{
    eval_const_expr, find_matching_open_paren, is_rip_token, parse_branch_target_tok, parse_cc,
    parse_gpr_token, parse_gpr64_token, parse_rip_target_term, parse_vec_token, split_operands,
    split_top_level_additive, strip_leading_segment,
};
use super::{BranchTarget, GlobalAsmExtern, SyntaxMode};

/// One parsed statement inside a `global_asm!` executable function body.
#[derive(Clone, Debug)]
pub(super) enum FuncStmt {
    NumericLabel(u32),
    LocalLabel(String),
    Align {
        align: u32,
        fill: Option<u8>,
        max_skip: Option<u32>,
    },
    RawBytes(Vec<u8>),
    Inst(ParsedInst),
}

#[derive(Clone, Debug)]
pub(super) enum MemExpr {
    Direct(Mem),
    SegDisp {
        seg: Segment,
        disp: u32,
    },
    RipTarget {
        target: BranchTarget,
        reloc: SymReloc,
        addend: i64,
    },
}

#[derive(Clone, Debug)]
enum ParsedOperand {
    Gpr(Gpr, GprSize),
    Vec(VecReg, VecWidth),
    Mem { mem: MemExpr, size: Option<GprSize> },
    Imm(i128),
}

#[derive(Clone, Debug)]
pub(super) enum IndirectOrDirectTarget {
    Direct(BranchTarget),
    Reg(Gpr),
    Mem(MemExpr),
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(super) enum UnaryGprOp {
    Neg,
    Not,
    Inc,
    Dec,
    Mul,
    Imul,
    Div,
    Idiv,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(super) enum BitOp {
    Bt,
    Bts,
    Btr,
    Btc,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(super) enum BitScanOp {
    Bsf,
    Bsr,
    Lzcnt,
    Tzcnt,
    Popcnt,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(super) enum SseMovOp {
    Movaps,
    Movups,
    Movdqa,
    Movdqu,
    Movss,
    Movsd,
    Movq,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(super) enum SseBinOp {
    Pxor,
    Por,
    Pand,
    Pandn,
    Xorps,
    Xorpd,
    Andps,
    Andpd,
    Orps,
    Orpd,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(super) enum AvxMovOp {
    Vmovaps,
    Vmovups,
    Vmovdqa,
    Vmovdqu,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(super) enum AvxBinOp {
    Vpxor,
    Vxorps,
}

#[derive(Clone, Debug)]
pub(super) enum RmExpr {
    Reg(Gpr),
    Mem(MemExpr),
}

#[derive(Clone, Debug)]
pub(super) enum VecRmExpr {
    Reg(VecReg),
    Mem(MemExpr),
}

#[derive(Clone, Debug)]
pub(super) enum ParsedInst {
    /// Fixed-encoding 0-operand instruction (`bytes`, `is_unconditional_terminator`).
    Zero(&'static [u8], bool),
    RetImm(u16),
    Jmp(IndirectOrDirectTarget),
    Jcc(Cc, BranchTarget),
    Call(IndirectOrDirectTarget),
    PushReg(Gpr),
    PushImm(i32),
    PopReg(Gpr),
    MovRR(GprSize, Gpr, Gpr),
    MovRM(GprSize, Gpr, MemExpr),
    MovMR(GprSize, MemExpr, Gpr),
    MovRI(GprSize, Gpr, i128, bool),
    MovMI(GprSize, MemExpr, i32),
    MovExt {
        signed: bool,
        dst_size: GprSize,
        dst: Gpr,
        src_size: GprSize,
        src: RmExpr,
    },
    Lea(GprSize, Gpr, MemExpr),
    Xchg(GprSize, Gpr, RmExpr, bool),
    Cmovcc(Cc, GprSize, Gpr, RmExpr),
    Setcc(Cc, RmExpr),
    AluRR(AluOp, GprSize, Gpr, Gpr),
    AluRM(AluOp, GprSize, Gpr, MemExpr),
    AluMR(AluOp, GprSize, MemExpr, Gpr, bool),
    AluRI(AluOp, GprSize, RmExpr, i32, bool),
    Test(GprSize, RmExpr, Result<Gpr, i32>),
    Imul2(GprSize, Gpr, RmExpr),
    Imul3(GprSize, Gpr, RmExpr, i32),
    Unary(UnaryGprOp, GprSize, RmExpr, bool),
    Shift(ShiftOp, GprSize, RmExpr, Option<u8>),
    DoubleShift(bool, GprSize, RmExpr, Gpr, Option<u8>),
    Bit(BitOp, GprSize, RmExpr, Result<Gpr, u8>, bool),
    BitScan(BitScanOp, GprSize, Gpr, RmExpr),
    Bswap(GprSize, Gpr),
    Cmpxchg(GprSize, RmExpr, Gpr, bool),
    Cmpxchg16b(MemExpr, bool),
    Xadd(GprSize, RmExpr, Gpr, bool),
    SseMovLoad(SseMovOp, VecReg, VecRmExpr),
    SseMovStore(SseMovOp, MemExpr, VecReg),
    SseMovGpr {
        is_64: bool,
        to_xmm: bool,
        xmm: VecReg,
        rm: RmExpr,
    },
    SseBin(SseBinOp, VecReg, VecRmExpr),
    AvxMovLoad(AvxMovOp, VecWidth, VecReg, VecRmExpr),
    AvxMovStore(AvxMovOp, VecWidth, MemExpr, VecReg),
    AvxBin(AvxBinOp, VecWidth, VecReg, VecReg, VecRmExpr),
}

#[inline]
fn fail(what: &str, ctx: &str) -> CodegenError {
    CodegenError::unsupported(&format!("global_asm {what} `{ctx}`"))
}

#[inline]
fn ensure_no_lock(lock: bool, stmt: &str) -> Result<(), CodegenError> {
    if lock {
        Err(fail("invalid `lock` prefix on", stmt))
    } else {
        Ok(())
    }
}

pub(super) fn stmt_emits_code(stmt: &FuncStmt) -> bool {
    matches!(stmt, FuncStmt::Inst(_) | FuncStmt::RawBytes(_))
}

pub(super) fn is_unconditional_terminator(stmt: &FuncStmt) -> bool {
    matches!(
        stmt,
        FuncStmt::Inst(ParsedInst::Zero(_, true) | ParsedInst::RetImm(_) | ParsedInst::Jmp(_))
    )
}

pub(super) fn stmt_branch_target_symbol(stmt: &FuncStmt) -> Option<&str> {
    match stmt {
        FuncStmt::Inst(
            ParsedInst::Jcc(_, BranchTarget::Symbol(name))
            | ParsedInst::Jmp(IndirectOrDirectTarget::Direct(BranchTarget::Symbol(name))),
        ) => Some(name.as_str()),
        _ => None,
    }
}

fn add_signed(acc: &mut i128, sign: i8, v: i128, raw: &str) -> Result<(), CodegenError> {
    let signed = if sign < 0 { v.checked_neg() } else { Some(v) }
        .ok_or_else(|| fail("displacement overflow", raw))?;
    *acc = acc
        .checked_add(signed)
        .ok_or_else(|| fail("displacement overflow", raw))?;
    Ok(())
}

fn build_reg_mem(
    base: Option<Gpr>,
    index: Option<(Gpr, Scale)>,
    disp: i128,
    seg: Option<Segment>,
    raw: &str,
) -> Result<MemExpr, CodegenError> {
    if base.is_none() && index.is_none() {
        let s = seg.ok_or_else(|| fail("absolute memory address without base/rip", raw))?;
        let d = u32::try_from(disp).map_err(|_| fail("segment offset out of u32 range", raw))?;
        return Ok(MemExpr::SegDisp { seg: s, disp: d });
    }
    let disp = i32::try_from(disp).map_err(|_| fail("displacement overflow", raw))?;
    let mem = match (base, index) {
        (Some(base), None) => Mem::Base { base, disp, seg },
        (Some(b), Some((idx, scale))) => {
            let (base, index) = if idx == Gpr::Rsp {
                if scale == Scale::S1 && b != Gpr::Rsp {
                    (idx, b)
                } else {
                    return Err(fail("RSP cannot be SIB index", raw));
                }
            } else {
                (b, idx)
            };
            Mem::BaseIndex {
                base,
                index,
                scale,
                disp,
                seg,
            }
        }
        (None, Some((index, Scale::S1))) => Mem::Base {
            base: index,
            disp,
            seg,
        },
        (None, Some((Gpr::Rsp, _))) => return Err(fail("RSP cannot be SIB index", raw)),
        (None, Some((index, scale))) => Mem::IndexDisp {
            index,
            scale,
            disp,
            seg,
        },
        (None, None) => unreachable!(),
    };
    Ok(MemExpr::Direct(mem))
}

fn parse_intel_mem(
    raw: &str,
    s: &str,
    seg_hint: Option<Segment>,
    syntax: SyntaxMode,
    consts: &FxHashMap<String, i128>,
) -> Result<MemExpr, CodegenError> {
    let lbracket = s.find('[').ok_or_else(|| fail("memory operand", raw))?;
    if !s.ends_with(']') {
        return Err(fail("memory operand", raw));
    }
    let outer = s[..lbracket].trim();
    let (inner_seg, inner) = strip_leading_segment(s[lbracket + 1..s.len() - 1].trim(), syntax);
    let seg = match (seg_hint, inner_seg) {
        (Some(_), Some(_)) => return Err(fail("duplicate segment override in", raw)),
        (a, b) => a.or(b),
    };

    let mut terms = Vec::new();
    if !outer.is_empty() {
        terms.extend(split_top_level_additive(outer)?);
    }
    terms.extend(split_top_level_additive(inner)?);

    let mut has_rip = false;
    let mut base: Option<Gpr> = None;
    let mut index: Option<(Gpr, Scale)> = None;
    let mut disp: i128 = 0;
    let mut sym_ref: Option<(BranchTarget, SymReloc)> = None;

    for (sign, term) in terms {
        if is_rip_token(term, syntax) {
            if sign < 0 || has_rip {
                return Err(fail("invalid RIP addressing", raw));
            }
            has_rip = true;
            continue;
        }
        if let Some((g, sz)) = parse_gpr_token(term, syntax) {
            if sign < 0 || sz != GprSize::B64 {
                return Err(fail("memory register in", raw));
            }
            if base.is_none() {
                base = Some(g);
            } else if index.is_none() {
                index = Some((g, Scale::S1));
            } else {
                return Err(fail("too many registers in", raw));
            }
            continue;
        }
        if let Some((lhs, rhs)) = term.split_once('*') {
            let (lhs, rhs) = (lhs.trim(), rhs.trim());
            let reg_scale = parse_gpr_token(lhs, syntax)
                .map(|(g, sz)| (g, sz, eval_const_expr(rhs, consts)))
                .or_else(|| {
                    parse_gpr_token(rhs, syntax)
                        .map(|(g, sz)| (g, sz, eval_const_expr(lhs, consts)))
                });
            if let Some((g, sz, scale_val)) = reg_scale {
                if sign < 0 || sz != GprSize::B64 {
                    return Err(fail("scaled index in", raw));
                }
                let sc = scale_val
                    .and_then(|v| u8::try_from(v).ok())
                    .and_then(Scale::from_bytes)
                    .ok_or_else(|| fail("invalid SIB scale in", raw))?;
                if index.is_none() {
                    index = Some((g, sc));
                } else if sc == Scale::S1 && base.is_none() {
                    base = Some(g);
                } else {
                    return Err(fail("duplicate SIB index in", raw));
                }
                continue;
            }
        }
        if let Some(v) = eval_const_expr(term, consts) {
            add_signed(&mut disp, sign, v, raw)?;
            continue;
        }
        if sign < 0 || sym_ref.is_some() {
            return Err(fail("memory expression", raw));
        }
        sym_ref = Some(parse_rip_target_term(term, raw)?);
    }

    if has_rip {
        if base.is_some() || index.is_some() || seg.is_some() {
            return Err(fail("invalid RIP-relative address", raw));
        }
        let (target, reloc) = sym_ref.ok_or_else(|| fail("RIP-relative without symbol", raw))?;
        let addend = i64::try_from(disp).map_err(|_| fail("RIP addend overflow", raw))?;
        return Ok(MemExpr::RipTarget {
            target,
            reloc,
            addend,
        });
    }
    if sym_ref.is_some() {
        return Err(fail("non-RIP symbol memory operand", raw));
    }
    build_reg_mem(base, index, disp, seg, raw)
}

fn parse_att_mem(
    raw: &str,
    s: &str,
    seg: Option<Segment>,
    syntax: SyntaxMode,
    consts: &FxHashMap<String, i128>,
) -> Result<MemExpr, CodegenError> {
    if let Some(lparen) = find_matching_open_paren(s) {
        let disp_str = s[..lparen].trim();
        let parts: Vec<&str> = s[lparen + 1..s.len() - 1]
            .trim()
            .split(',')
            .map(str::trim)
            .collect();
        if parts.is_empty() || parts.len() > 3 {
            return Err(fail("AT&T memory operand", raw));
        }
        if parts.len() == 1 && is_rip_token(parts[0], syntax) {
            if seg.is_some() {
                return Err(fail("segment override with RIP", raw));
            }
            let mut sym_ref: Option<(BranchTarget, SymReloc)> = None;
            let mut addend: i128 = 0;
            for (sign, piece) in split_top_level_additive(disp_str)? {
                if let Some(v) = eval_const_expr(piece, consts) {
                    add_signed(&mut addend, sign, v, raw)?;
                } else {
                    if sign < 0 || sym_ref.is_some() {
                        return Err(fail("RIP-relative expression", raw));
                    }
                    sym_ref = Some(parse_rip_target_term(piece, raw)?);
                }
            }
            let (target, reloc) = sym_ref.ok_or_else(|| fail("RIP-relative missing symbol", raw))?;
            let addend = i64::try_from(addend).map_err(|_| fail("RIP addend overflow", raw))?;
            return Ok(MemExpr::RipTarget {
                target,
                reloc,
                addend,
            });
        }

        let base = if !parts[0].is_empty() {
            Some(parse_gpr64_token(parts[0], syntax, "AT&T base register in", raw)?)
        } else {
            None
        };
        let index = if let Some(&idx_s) = parts.get(1)
            && !idx_s.is_empty()
        {
            let g = parse_gpr64_token(idx_s, syntax, "AT&T index register in", raw)?;
            let sc = if let Some(&sc_s) = parts.get(2)
                && !sc_s.is_empty()
            {
                eval_const_expr(sc_s, consts)
                    .and_then(|v| u8::try_from(v).ok())
                    .and_then(Scale::from_bytes)
                    .ok_or_else(|| fail("invalid AT&T scale in", raw))?
            } else {
                Scale::S1
            };
            Some((g, sc))
        } else {
            if parts.get(2).is_some_and(|s| !s.is_empty()) {
                return Err(fail("AT&T scale without index in", raw));
            }
            None
        };
        let disp = if disp_str.is_empty() {
            0i128
        } else {
            eval_const_expr(disp_str, consts).ok_or_else(|| fail("AT&T displacement in", raw))?
        };
        return build_reg_mem(base, index, disp, seg, raw);
    }

    if let Some(seg) = seg
        && let Some(v) = eval_const_expr(s, consts)
        && let Ok(disp) = u32::try_from(v)
    {
        return Ok(MemExpr::SegDisp { seg, disp });
    }
    Err(fail("AT&T memory operand", raw))
}

fn parse_operand(
    raw: &str,
    syntax: SyntaxMode,
    consts: &FxHashMap<String, i128>,
) -> Result<ParsedOperand, CodegenError> {
    let mut s = raw.trim();
    if s.is_empty() {
        return Err(CodegenError::unsupported("global_asm empty operand"));
    }

    let mut mem_size_hint: Option<GprSize> = None;
    let mut had_ptr_qual = false;
    if !syntax.is_att() {
        let lower = s.to_ascii_lowercase();
        for (prefix, sz) in [
            ("xmmword ptr", None),
            ("ymmword ptr", None),
            ("oword ptr", None),
            ("qword ptr", Some(GprSize::B64)),
            ("dword ptr", Some(GprSize::B32)),
            ("word ptr", Some(GprSize::B16)),
            ("byte ptr", Some(GprSize::B8)),
        ] {
            if lower.starts_with(prefix) {
                let after = &s[prefix.len()..];
                if after.starts_with(char::is_whitespace) || after.starts_with('[') {
                    mem_size_hint = sz;
                    had_ptr_qual = true;
                    s = after.trim();
                    break;
                }
            }
        }
    }

    if !had_ptr_qual && let Some(imm_s) = s.strip_prefix('$') {
        let v = eval_const_expr(imm_s.trim(), consts)
            .ok_or_else(|| fail("immediate operand", raw))?;
        return Ok(ParsedOperand::Imm(v));
    }

    let (seg, after_seg) = strip_leading_segment(s, syntax);
    if !syntax.is_att() {
        if had_ptr_qual || after_seg.contains('[') {
            return Ok(ParsedOperand::Mem {
                mem: parse_intel_mem(raw, after_seg, seg, syntax, consts)?,
                size: mem_size_hint,
            });
        }
    } else if seg.is_some() || find_matching_open_paren(after_seg).is_some() {
        return Ok(ParsedOperand::Mem {
            mem: parse_att_mem(raw, after_seg, seg, syntax, consts)?,
            size: None,
        });
    }

    if let Some((g, sz)) = parse_gpr_token(s, syntax) {
        return Ok(ParsedOperand::Gpr(g, sz));
    }
    if let Some((v, w)) = parse_vec_token(s, syntax) {
        return Ok(ParsedOperand::Vec(v, w));
    }
    if !syntax.is_att()
        && let Some(v) = eval_const_expr(s, consts)
    {
        return Ok(ParsedOperand::Imm(v));
    }
    Err(fail("operand", raw))
}

fn imm_for_size(v: i128, size: GprSize, stmt: &str) -> Result<i32, CodegenError> {
    match size {
        GprSize::B8 if (i128::from(i8::MIN)..=i128::from(u8::MAX)).contains(&v) => {
            Ok(v as i8 as i32)
        }
        GprSize::B16 if (i128::from(i16::MIN)..=i128::from(u16::MAX)).contains(&v) => {
            Ok(v as i16 as i32)
        }
        GprSize::B32 if (i128::from(i32::MIN)..=i128::from(u32::MAX)).contains(&v) => {
            Ok(v as u32 as i32)
        }
        GprSize::B64 if (i128::from(i32::MIN)..=i128::from(i32::MAX)).contains(&v) => Ok(v as i32),
        GprSize::B64 if v >= 0 && v <= i128::from(u64::MAX) => {
            i32::try_from((v as u64) as i64).map_err(|_| fail("64-bit immediate out of i32", stmt))
        }
        _ => Err(fail("immediate out of range in", stmt)),
    }
}

fn operand_gpr_size(op: &ParsedOperand) -> Option<GprSize> {
    match *op {
        ParsedOperand::Gpr(_, sz) => Some(sz),
        ParsedOperand::Mem { size, .. } => size,
        ParsedOperand::Vec(..) | ParsedOperand::Imm(_) => None,
    }
}

fn resolve_gpr_size(
    att: Option<GprSize>,
    a: &ParsedOperand,
    b: &ParsedOperand,
    stmt: &str,
) -> Result<GprSize, CodegenError> {
    let mut resolved = att;
    for sz in [operand_gpr_size(a), operand_gpr_size(b)].into_iter().flatten() {
        if let Some(prev) = resolved {
            if prev != sz {
                return Err(fail("operand size mismatch in", stmt));
            }
        } else {
            resolved = Some(sz);
        }
    }
    resolved.ok_or_else(|| fail("ambiguous operand size in", stmt))
}

fn as_rm_sized(
    op: ParsedOperand,
    att_size: Option<GprSize>,
    stmt: &str,
) -> Result<(RmExpr, GprSize), CodegenError> {
    match op {
        ParsedOperand::Gpr(g, sz) => {
            if att_size.is_some_and(|a| a != sz) {
                return Err(fail("operand size mismatch in", stmt));
            }
            Ok((RmExpr::Reg(g), att_size.unwrap_or(sz)))
        }
        ParsedOperand::Mem { mem, size } => Ok((
            RmExpr::Mem(mem),
            att_size
                .or(size)
                .ok_or_else(|| fail("ambiguous memory operand size in", stmt))?,
        )),
        _ => Err(fail("expected register or memory operand in", stmt)),
    }
}

fn as_rm_unsized(op: ParsedOperand, stmt: &str) -> Result<RmExpr, CodegenError> {
    match op {
        ParsedOperand::Gpr(g, _) => Ok(RmExpr::Reg(g)),
        ParsedOperand::Mem { mem, .. } => Ok(RmExpr::Mem(mem)),
        _ => Err(fail("expected register or memory operand in", stmt)),
    }
}

fn order_2op<'a>(raw0: &'a str, raw1: &'a str, syntax: SyntaxMode) -> (&'a str, &'a str) {
    if syntax.is_att() {
        (raw1, raw0)
    } else {
        (raw0, raw1)
    }
}

fn strip_att_scalar_suffix(mnem: &str) -> (&str, Option<GprSize>) {
    const EXACT: &[&str] = &[
        "mov", "add", "sub", "adc", "sbb", "and", "or", "xor", "cmp", "test", "imul", "mul", "div",
        "idiv", "neg", "not", "inc", "dec", "shl", "sal", "shr", "sar", "rol", "ror", "shld",
        "shrd", "bt", "bts", "btr", "btc", "bsf", "bsr", "lzcnt", "tzcnt", "popcnt", "bswap",
        "xchg", "xadd", "cmpxchg", "lea", "push", "pop", "movabs", "int",
    ];
    if EXACT.contains(&mnem) {
        return (mnem, None);
    }
    if let Some((stem, last)) = mnem.split_at_checked(mnem.len().saturating_sub(1)) {
        let sz = match last {
            "b" => Some(GprSize::B8),
            "w" => Some(GprSize::B16),
            "l" => Some(GprSize::B32),
            "q" => Some(GprSize::B64),
            _ => None,
        };
        if sz.is_some() && EXACT.contains(&stem) {
            return (stem, sz);
        }
    }
    (mnem, None)
}

fn parse_cmov_mnemonic(mnem: &str, is_att: bool) -> Option<(Cc, Option<GprSize>)> {
    let rest = mnem.strip_prefix("cmov")?;
    if let Some(cc) = parse_cc(rest) {
        return Some((cc, None));
    }
    if is_att && let Some((stem, last)) = rest.split_at_checked(rest.len().saturating_sub(1)) {
        let sz = match last {
            "w" => Some(GprSize::B16),
            "l" => Some(GprSize::B32),
            "q" => Some(GprSize::B64),
            _ => None,
        };
        if let (Some(sz), Some(cc)) = (sz, parse_cc(stem)) {
            return Some((cc, Some(sz)));
        }
    }
    None
}

fn parse_indirect_or_direct_target(
    raw: &str,
    syntax: SyntaxMode,
    consts: &FxHashMap<String, i128>,
) -> Result<IndirectOrDirectTarget, CodegenError> {
    let t = raw.trim();
    if syntax.is_att() {
        if let Some(ind) = t.strip_prefix('*') {
            return match parse_operand(ind.trim(), syntax, consts)? {
                ParsedOperand::Gpr(g, GprSize::B64) => Ok(IndirectOrDirectTarget::Reg(g)),
                ParsedOperand::Mem { mem, .. } => Ok(IndirectOrDirectTarget::Mem(mem)),
                _ => Err(fail("indirect branch/call operand", raw)),
            };
        }
        return Ok(IndirectOrDirectTarget::Direct(parse_branch_target_tok(t)?));
    }
    if let Some((g, GprSize::B64)) = parse_gpr_token(t, syntax) {
        return Ok(IndirectOrDirectTarget::Reg(g));
    }
    if t.contains('[') || t.to_ascii_lowercase().contains(" ptr") {
        let ParsedOperand::Mem { mem, .. } = parse_operand(t, syntax, consts)? else {
            return Err(fail("indirect branch/call operand", raw));
        };
        return Ok(IndirectOrDirectTarget::Mem(mem));
    }
    Ok(IndirectOrDirectTarget::Direct(parse_branch_target_tok(t)?))
}

fn lookup_zero_inst(rep: bool, mnem: &str) -> Option<(&'static [u8], bool)> {
    Some(match (rep, mnem) {
        (false, "ret" | "retq") => (&[0xC3], true),
        (true, "ret" | "retq") => (&[0xF3, 0xC3], true),
        (false, "ud2") => (&[0x0F, 0x0B], true),
        (false, "hlt") => (&[0xF4], true),
        (false, "int3") => (&[0xCC], false),
        (false, "nop") => (&[0x90], false),
        (true, "nop") | (false, "pause") => (&[0xF3, 0x90], false),
        (false, "endbr64") => (&[0xF3, 0x0F, 0x1E, 0xFA], false),
        (false, "syscall") => (&[0x0F, 0x05], false),
        (false, "cpuid") => (&[0x0F, 0xA2], false),
        (false, "xgetbv") => (&[0x0F, 0x01, 0xD0], false),
        (false, "rdtsc") => (&[0x0F, 0x31], false),
        (false, "rdtscp") => (&[0x0F, 0x01, 0xF9], false),
        (false, "mfence") => (&[0x0F, 0xAE, 0xF0], false),
        (false, "lfence") => (&[0x0F, 0xAE, 0xE8], false),
        (false, "sfence") => (&[0x0F, 0xAE, 0xF8], false),
        (false, "cld") => (&[0xFC], false),
        (false, "std") => (&[0xFD], false),
        (false, "clc") => (&[0xF8], false),
        (false, "stc") => (&[0xF9], false),
        (false, "vzeroupper") => (&[0xC5, 0xF8, 0x77], false),
        (false, "cbw" | "cbtw") => (&[0x66, 0x98], false),
        (false, "cwde" | "cwtl") => (&[0x98], false),
        (false, "cdqe" | "cltq") => (&[0x48, 0x98], false),
        (false, "cdq" | "cltd") => (&[0x99], false),
        (false, "cqo" | "cqto") => (&[0x48, 0x99], false),
        (false, "pushf" | "pushfq") => (&[0x9C], false),
        (false, "popf" | "popfq") => (&[0x9D], false),
        (false, "leave" | "leaveq") => (&[0xC9], false),
        (false, "movsb") => (&[0xA4], false),
        (true, "movsb") => (&[0xF3, 0xA4], false),
        (false, "movsw") => (&[0x66, 0xA5], false),
        (true, "movsw") => (&[0xF3, 0x66, 0xA5], false),
        (false, "movsd") => (&[0xA5], false),
        (true, "movsd") => (&[0xF3, 0xA5], false),
        (false, "movsq") => (&[0x48, 0xA5], false),
        (true, "movsq") => (&[0xF3, 0x48, 0xA5], false),
        (false, "stosb") => (&[0xAA], false),
        (true, "stosb") => (&[0xF3, 0xAA], false),
        (false, "stosw") => (&[0x66, 0xAB], false),
        (true, "stosw") => (&[0xF3, 0x66, 0xAB], false),
        (false, "stosd") => (&[0xAB], false),
        (true, "stosd") => (&[0xF3, 0xAB], false),
        (false, "stosq") => (&[0x48, 0xAB], false),
        (true, "stosq") => (&[0xF3, 0x48, 0xAB], false),
        _ => return None,
    })
}

/// Parses one x86-64 assembly instruction statement (Intel or AT&T syntax).
pub(super) fn parse_inst_stmt(
    stmt: &str,
    syntax: SyntaxMode,
    pending_lock: bool,
    consts: &FxHashMap<String, i128>,
) -> Result<FuncStmt, CodegenError> {
    let mut rest_stmt = stmt.trim();
    let mut lock = pending_lock;
    let mut rep = false;

    loop {
        let split_at = rest_stmt
            .find(char::is_whitespace)
            .unwrap_or(rest_stmt.len());
        match rest_stmt[..split_at].to_ascii_lowercase().as_str() {
            "lock" => {
                lock = true;
                rest_stmt = rest_stmt[split_at..].trim_start();
            }
            "rep" | "repe" | "repz" => {
                rep = true;
                rest_stmt = rest_stmt[split_at..].trim_start();
            }
            _ => break,
        }
        if rest_stmt.is_empty() {
            return Err(fail("dangling prefix", stmt));
        }
    }

    let split_at = rest_stmt
        .find(char::is_whitespace)
        .unwrap_or(rest_stmt.len());
    let lower_mnem = rest_stmt[..split_at].to_ascii_lowercase();
    let ops_str = rest_stmt[split_at..].trim();

    if ops_str.is_empty() {
        ensure_no_lock(lock, stmt)?;
        let (bytes, is_term) =
            lookup_zero_inst(rep, &lower_mnem).ok_or_else(|| fail("instruction", stmt))?;
        return Ok(FuncStmt::Inst(ParsedInst::Zero(bytes, is_term)));
    }
    if rep {
        return Err(fail("`rep` prefix on instruction", stmt));
    }

    let raw_ops = split_operands(ops_str);

    // Control flow, `setcc`, `cmpxchg16b`.
    if raw_ops.len() == 1 {
        if matches!(lower_mnem.as_str(), "ret" | "retq") {
            ensure_no_lock(lock, stmt)?;
            let ParsedOperand::Imm(v) = parse_operand(raw_ops[0], syntax, consts)? else {
                return Err(fail("`ret` operand", stmt));
            };
            let imm16 = u16::try_from(v).map_err(|_| fail("`ret` imm16 overflow", stmt))?;
            return Ok(FuncStmt::Inst(ParsedInst::RetImm(imm16)));
        }
        if matches!(lower_mnem.as_str(), "jmp" | "jmpq") {
            ensure_no_lock(lock, stmt)?;
            return Ok(FuncStmt::Inst(ParsedInst::Jmp(
                parse_indirect_or_direct_target(raw_ops[0], syntax, consts)?,
            )));
        }
        if matches!(lower_mnem.as_str(), "call" | "callq") {
            ensure_no_lock(lock, stmt)?;
            return Ok(FuncStmt::Inst(ParsedInst::Call(
                parse_indirect_or_direct_target(raw_ops[0], syntax, consts)?,
            )));
        }
        if let Some(cc) = lower_mnem.strip_prefix('j').and_then(parse_cc) {
            ensure_no_lock(lock, stmt)?;
            return Ok(FuncStmt::Inst(ParsedInst::Jcc(
                cc,
                parse_branch_target_tok(raw_ops[0])?,
            )));
        }
        if let Some(cc) = lower_mnem.strip_prefix("set").and_then(parse_cc) {
            ensure_no_lock(lock, stmt)?;
            let dst = match parse_operand(raw_ops[0], syntax, consts)? {
                ParsedOperand::Gpr(g, GprSize::B8) => RmExpr::Reg(g),
                ParsedOperand::Mem { mem, size } if size.is_none_or(|s| s == GprSize::B8) => {
                    RmExpr::Mem(mem)
                }
                _ => return Err(fail("`setcc` operand", stmt)),
            };
            return Ok(FuncStmt::Inst(ParsedInst::Setcc(cc, dst)));
        }
        if lower_mnem == "cmpxchg16b" {
            let ParsedOperand::Mem { mem, .. } = parse_operand(raw_ops[0], syntax, consts)? else {
                return Err(fail("`cmpxchg16b` requires memory operand", stmt));
            };
            return Ok(FuncStmt::Inst(ParsedInst::Cmpxchg16b(mem, lock)));
        }
    }

    // Zero/sign extend moves (`movzx`, `movsx`, `movsxd`, AT&T `movzbl`/`movsbq`/`movslq`...).
    if let Some((signed, src_hint, dst_hint)) = match lower_mnem.as_str() {
        "movzbl" => Some((false, Some(GprSize::B8), Some(GprSize::B32))),
        "movzbq" => Some((false, Some(GprSize::B8), Some(GprSize::B64))),
        "movzbw" => Some((false, Some(GprSize::B8), Some(GprSize::B16))),
        "movzwl" => Some((false, Some(GprSize::B16), Some(GprSize::B32))),
        "movzwq" => Some((false, Some(GprSize::B16), Some(GprSize::B64))),
        "movsbl" => Some((true, Some(GprSize::B8), Some(GprSize::B32))),
        "movsbq" => Some((true, Some(GprSize::B8), Some(GprSize::B64))),
        "movsbw" => Some((true, Some(GprSize::B8), Some(GprSize::B16))),
        "movswl" => Some((true, Some(GprSize::B16), Some(GprSize::B32))),
        "movswq" => Some((true, Some(GprSize::B16), Some(GprSize::B64))),
        "movslq" | "movsxd" => Some((true, Some(GprSize::B32), Some(GprSize::B64))),
        "movzx" => Some((false, None, None)),
        "movsx" => Some((true, None, None)),
        _ => None,
    } {
        ensure_no_lock(lock, stmt)?;
        if raw_ops.len() != 2 {
            return Err(fail("extend instruction", stmt));
        }
        let (dst_s, src_s) = order_2op(raw_ops[0], raw_ops[1], syntax);
        let ParsedOperand::Gpr(dst, dsz) = parse_operand(dst_s, syntax, consts)? else {
            return Err(fail("extend requires GPR dst", stmt));
        };
        let (src, src_size) = as_rm_sized(parse_operand(src_s, syntax, consts)?, src_hint, stmt)?;
        return Ok(FuncStmt::Inst(ParsedInst::MovExt {
            signed,
            dst_size: dst_hint.unwrap_or(dsz),
            dst,
            src_size,
            src,
        }));
    }

    // Conditional move (`cmovcc[w|l|q]`).
    if let Some((cc, att_sz)) = parse_cmov_mnemonic(&lower_mnem, syntax.is_att()) {
        ensure_no_lock(lock, stmt)?;
        if raw_ops.len() != 2 {
            return Err(fail("`cmovcc`", stmt));
        }
        let (dst_s, src_s) = order_2op(raw_ops[0], raw_ops[1], syntax);
        let ParsedOperand::Gpr(dst, dsz) = parse_operand(dst_s, syntax, consts)? else {
            return Err(fail("`cmovcc` requires GPR dst", stmt));
        };
        let src = as_rm_unsized(parse_operand(src_s, syntax, consts)?, stmt)?;
        return Ok(FuncStmt::Inst(ParsedInst::Cmovcc(
            cc,
            att_sz.unwrap_or(dsz),
            dst,
            src,
        )));
    }

    // 3-operand AVX (`vpxor`, `vxorps`).
    if raw_ops.len() == 3
        && let Some(avx_op) = match lower_mnem.as_str() {
            "vpxor" => Some(AvxBinOp::Vpxor),
            "vxorps" => Some(AvxBinOp::Vxorps),
            _ => None,
        }
    {
        ensure_no_lock(lock, stmt)?;
        let (dst_s, src1_s, src2_s) = if syntax.is_att() {
            (raw_ops[2], raw_ops[1], raw_ops[0])
        } else {
            (raw_ops[0], raw_ops[1], raw_ops[2])
        };
        let ParsedOperand::Vec(dst, dw) = parse_operand(dst_s, syntax, consts)? else {
            return Err(fail("AVX requires vector dst", stmt));
        };
        let ParsedOperand::Vec(src1, sw1) = parse_operand(src1_s, syntax, consts)? else {
            return Err(fail("AVX requires vector src1", stmt));
        };
        if dw != sw1 {
            return Err(fail("AVX vector width mismatch", stmt));
        }
        let src2 = match parse_operand(src2_s, syntax, consts)? {
            ParsedOperand::Vec(v, sw2) if sw2 == dw => VecRmExpr::Reg(v),
            ParsedOperand::Mem { mem, .. } => VecRmExpr::Mem(mem),
            _ => return Err(fail("AVX src2 operand", stmt)),
        };
        return Ok(FuncStmt::Inst(ParsedInst::AvxBin(
            avx_op, dw, dst, src1, src2,
        )));
    }

    // 2-operand SSE/AVX moves & logicals.
    if raw_ops.len() == 2 {
        let (dst_s, src_s) = order_2op(raw_ops[0], raw_ops[1], syntax);
        if let Some(inst) =
            try_parse_vec_2op(&lower_mnem, dst_s, src_s, lock, syntax, consts, stmt)?
        {
            return Ok(FuncStmt::Inst(inst));
        }
    }

    let (mnem, att_size) = if syntax.is_att() {
        strip_att_scalar_suffix(&lower_mnem)
    } else {
        (lower_mnem.as_str(), None)
    };
    match raw_ops.len() {
        1 => parse_scalar_1op(mnem, att_size, raw_ops[0], lock, syntax, consts, stmt),
        2 => parse_scalar_2op(
            mnem, att_size, raw_ops[0], raw_ops[1], lock, syntax, consts, stmt,
        ),
        3 => parse_scalar_3op(
            mnem, att_size, raw_ops[0], raw_ops[1], raw_ops[2], lock, syntax, consts, stmt,
        ),
        _ => Err(fail("instruction", stmt)),
    }
}

fn try_parse_vec_2op(
    mnem: &str,
    dst_s: &str,
    src_s: &str,
    lock: bool,
    syntax: SyntaxMode,
    consts: &FxHashMap<String, i128>,
    stmt: &str,
) -> Result<Option<ParsedInst>, CodegenError> {
    let sse_mov = match mnem {
        "movaps" => Some(SseMovOp::Movaps),
        "movups" => Some(SseMovOp::Movups),
        "movdqa" => Some(SseMovOp::Movdqa),
        "movdqu" => Some(SseMovOp::Movdqu),
        "movss" => Some(SseMovOp::Movss),
        "movsd" => Some(SseMovOp::Movsd),
        _ => None,
    };
    let avx_mov = match mnem {
        "vmovaps" => Some(AvxMovOp::Vmovaps),
        "vmovups" => Some(AvxMovOp::Vmovups),
        "vmovdqa" => Some(AvxMovOp::Vmovdqa),
        "vmovdqu" => Some(AvxMovOp::Vmovdqu),
        _ => None,
    };
    let sse_bin = match mnem {
        "pxor" => Some(SseBinOp::Pxor),
        "por" => Some(SseBinOp::Por),
        "pand" => Some(SseBinOp::Pand),
        "pandn" => Some(SseBinOp::Pandn),
        "xorps" => Some(SseBinOp::Xorps),
        "xorpd" => Some(SseBinOp::Xorpd),
        "andps" => Some(SseBinOp::Andps),
        "andpd" => Some(SseBinOp::Andpd),
        "orps" => Some(SseBinOp::Orps),
        "orpd" => Some(SseBinOp::Orpd),
        _ => None,
    };
    let is_movdq = matches!(mnem, "movd" | "movq");
    if sse_mov.is_none() && avx_mov.is_none() && sse_bin.is_none() && !is_movdq {
        return Ok(None);
    }

    let dst = parse_operand(dst_s, syntax, consts)?;
    let src = parse_operand(src_s, syntax, consts)?;

    if let Some(op) = sse_mov {
        ensure_no_lock(lock, stmt)?;
        return match (dst, src) {
            (ParsedOperand::Vec(d, VecWidth::V128), ParsedOperand::Vec(s, VecWidth::V128)) => {
                Ok(Some(ParsedInst::SseMovLoad(op, d, VecRmExpr::Reg(s))))
            }
            (ParsedOperand::Vec(d, VecWidth::V128), ParsedOperand::Mem { mem, .. }) => {
                Ok(Some(ParsedInst::SseMovLoad(op, d, VecRmExpr::Mem(mem))))
            }
            (ParsedOperand::Mem { mem, .. }, ParsedOperand::Vec(s, VecWidth::V128)) => {
                Ok(Some(ParsedInst::SseMovStore(op, mem, s)))
            }
            _ => Err(fail("SSE move operands", stmt)),
        };
    }
    if let Some(op) = avx_mov {
        ensure_no_lock(lock, stmt)?;
        return match (dst, src) {
            (ParsedOperand::Vec(d, dw), ParsedOperand::Vec(s, sw)) if dw == sw => {
                Ok(Some(ParsedInst::AvxMovLoad(op, dw, d, VecRmExpr::Reg(s))))
            }
            (ParsedOperand::Vec(d, dw), ParsedOperand::Mem { mem, .. }) => {
                Ok(Some(ParsedInst::AvxMovLoad(op, dw, d, VecRmExpr::Mem(mem))))
            }
            (ParsedOperand::Mem { mem, .. }, ParsedOperand::Vec(s, sw)) => {
                Ok(Some(ParsedInst::AvxMovStore(op, sw, mem, s)))
            }
            _ => Err(fail("AVX move operands", stmt)),
        };
    }
    if let Some(op) = sse_bin {
        ensure_no_lock(lock, stmt)?;
        return match (dst, src) {
            (ParsedOperand::Vec(d, VecWidth::V128), ParsedOperand::Vec(s, VecWidth::V128)) => {
                Ok(Some(ParsedInst::SseBin(op, d, VecRmExpr::Reg(s))))
            }
            (ParsedOperand::Vec(d, VecWidth::V128), ParsedOperand::Mem { mem, .. }) => {
                Ok(Some(ParsedInst::SseBin(op, d, VecRmExpr::Mem(mem))))
            }
            _ => Err(fail("SSE binary operands", stmt)),
        };
    }

    let is_64 = mnem == "movq";
    if is_64 && !matches!(dst, ParsedOperand::Vec(..)) && !matches!(src, ParsedOperand::Vec(..)) {
        return Ok(None);
    }
    ensure_no_lock(lock, stmt)?;
    let want_gpr = if is_64 { GprSize::B64 } else { GprSize::B32 };
    match (dst, src) {
        (ParsedOperand::Vec(d, VecWidth::V128), ParsedOperand::Vec(s, VecWidth::V128)) if is_64 => {
            Ok(Some(ParsedInst::SseMovLoad(
                SseMovOp::Movq,
                d,
                VecRmExpr::Reg(s),
            )))
        }
        (ParsedOperand::Vec(d, VecWidth::V128), ParsedOperand::Mem { mem, .. }) if is_64 => Ok(
            Some(ParsedInst::SseMovLoad(SseMovOp::Movq, d, VecRmExpr::Mem(mem))),
        ),
        (ParsedOperand::Mem { mem, .. }, ParsedOperand::Vec(s, VecWidth::V128)) if is_64 => {
            Ok(Some(ParsedInst::SseMovStore(SseMovOp::Movq, mem, s)))
        }
        (ParsedOperand::Vec(xmm, VecWidth::V128), ParsedOperand::Gpr(g, sz)) if sz == want_gpr => {
            Ok(Some(ParsedInst::SseMovGpr {
                is_64,
                to_xmm: true,
                xmm,
                rm: RmExpr::Reg(g),
            }))
        }
        (ParsedOperand::Vec(xmm, VecWidth::V128), ParsedOperand::Mem { mem, .. }) => {
            Ok(Some(ParsedInst::SseMovGpr {
                is_64,
                to_xmm: true,
                xmm,
                rm: RmExpr::Mem(mem),
            }))
        }
        (ParsedOperand::Gpr(g, sz), ParsedOperand::Vec(xmm, VecWidth::V128)) if sz == want_gpr => {
            Ok(Some(ParsedInst::SseMovGpr {
                is_64,
                to_xmm: false,
                xmm,
                rm: RmExpr::Reg(g),
            }))
        }
        (ParsedOperand::Mem { mem, .. }, ParsedOperand::Vec(xmm, VecWidth::V128)) => {
            Ok(Some(ParsedInst::SseMovGpr {
                is_64,
                to_xmm: false,
                xmm,
                rm: RmExpr::Mem(mem),
            }))
        }
        _ => Err(fail("SSE movd/movq operands", stmt)),
    }
}

fn parse_scalar_1op(
    mnem: &str,
    att_size: Option<GprSize>,
    op_raw: &str,
    lock: bool,
    syntax: SyntaxMode,
    consts: &FxHashMap<String, i128>,
    stmt: &str,
) -> Result<FuncStmt, CodegenError> {
    let op = parse_operand(op_raw, syntax, consts)?;
    match mnem {
        "int" => {
            ensure_no_lock(lock, stmt)?;
            let ParsedOperand::Imm(v) = op else {
                return Err(fail("`int` operand", stmt));
            };
            let imm8 = u8::try_from(v).map_err(|_| fail("`int` vector overflow", stmt))?;
            Ok(FuncStmt::RawBytes(vec![0xCD, imm8]))
        }
        "push" => {
            ensure_no_lock(lock, stmt)?;
            match op {
                ParsedOperand::Gpr(g, sz) if att_size.unwrap_or(sz) == GprSize::B64 => {
                    Ok(FuncStmt::Inst(ParsedInst::PushReg(g)))
                }
                ParsedOperand::Imm(v) => Ok(FuncStmt::Inst(ParsedInst::PushImm(imm_for_size(
                    v,
                    GprSize::B64,
                    stmt,
                )?))),
                _ => Err(fail("`push` operand", stmt)),
            }
        }
        "pop" => {
            ensure_no_lock(lock, stmt)?;
            match op {
                ParsedOperand::Gpr(g, sz) if att_size.unwrap_or(sz) == GprSize::B64 => {
                    Ok(FuncStmt::Inst(ParsedInst::PopReg(g)))
                }
                _ => Err(fail("`pop` operand", stmt)),
            }
        }
        "bswap" => {
            ensure_no_lock(lock, stmt)?;
            let ParsedOperand::Gpr(reg, sz) = op else {
                return Err(fail("`bswap` requires GPR", stmt));
            };
            Ok(FuncStmt::Inst(ParsedInst::Bswap(
                att_size.unwrap_or(sz),
                reg,
            )))
        }
        "shl" | "sal" | "shr" | "sar" | "rol" | "ror" => {
            ensure_no_lock(lock, stmt)?;
            let sh_op = match mnem {
                "shl" | "sal" => ShiftOp::Shl,
                "shr" => ShiftOp::Shr,
                "sar" => ShiftOp::Sar,
                "rol" => ShiftOp::Rol,
                _ => ShiftOp::Ror,
            };
            let (dst, size) = as_rm_sized(op, att_size, stmt)?;
            Ok(FuncStmt::Inst(ParsedInst::Shift(sh_op, size, dst, Some(1))))
        }
        "neg" | "not" | "inc" | "dec" | "mul" | "imul" | "div" | "idiv" => {
            let un_op = match mnem {
                "neg" => UnaryGprOp::Neg,
                "not" => UnaryGprOp::Not,
                "inc" => UnaryGprOp::Inc,
                "dec" => UnaryGprOp::Dec,
                "mul" => UnaryGprOp::Mul,
                "imul" => UnaryGprOp::Imul,
                "div" => UnaryGprOp::Div,
                _ => UnaryGprOp::Idiv,
            };
            let (dst, size) = as_rm_sized(op, att_size, stmt)?;
            let lockable = matches!(
                un_op,
                UnaryGprOp::Neg | UnaryGprOp::Not | UnaryGprOp::Inc | UnaryGprOp::Dec
            );
            if lock && (!lockable || !matches!(dst, RmExpr::Mem(_))) {
                return Err(fail("invalid `lock` prefix on", stmt));
            }
            Ok(FuncStmt::Inst(ParsedInst::Unary(un_op, size, dst, lock)))
        }
        _ => Err(fail("1-operand instruction", stmt)),
    }
}

#[allow(clippy::too_many_arguments)]
fn parse_scalar_2op(
    mnem: &str,
    att_size: Option<GprSize>,
    raw0: &str,
    raw1: &str,
    lock: bool,
    syntax: SyntaxMode,
    consts: &FxHashMap<String, i128>,
    stmt: &str,
) -> Result<FuncStmt, CodegenError> {
    let (dst_raw, src_raw) = order_2op(raw0, raw1, syntax);
    let dst = parse_operand(dst_raw, syntax, consts)?;
    let src = parse_operand(src_raw, syntax, consts)?;
    if matches!(dst, ParsedOperand::Vec(..)) || matches!(src, ParsedOperand::Vec(..)) {
        return Err(fail("vector operand in scalar instruction", stmt));
    }

    match mnem {
        "movabs" => {
            ensure_no_lock(lock, stmt)?;
            let (ParsedOperand::Gpr(d, GprSize::B64), ParsedOperand::Imm(imm)) = (dst, src) else {
                return Err(fail("`movabs` requires (r64, imm64)", stmt));
            };
            Ok(FuncStmt::Inst(ParsedInst::MovRI(GprSize::B64, d, imm, true)))
        }
        "lea" => {
            ensure_no_lock(lock, stmt)?;
            let (ParsedOperand::Gpr(d, dsz), ParsedOperand::Mem { mem, .. }) = (dst, src) else {
                return Err(fail("`lea` requires (gpr, mem)", stmt));
            };
            Ok(FuncStmt::Inst(ParsedInst::Lea(
                att_size.unwrap_or(dsz),
                d,
                mem,
            )))
        }
        "mov" => {
            ensure_no_lock(lock, stmt)?;
            let size = resolve_gpr_size(att_size, &dst, &src, stmt)?;
            match (dst, src) {
                (ParsedOperand::Gpr(d, _), ParsedOperand::Gpr(s, _)) => {
                    Ok(FuncStmt::Inst(ParsedInst::MovRR(size, d, s)))
                }
                (ParsedOperand::Gpr(d, _), ParsedOperand::Mem { mem, .. }) => {
                    Ok(FuncStmt::Inst(ParsedInst::MovRM(size, d, mem)))
                }
                (ParsedOperand::Mem { mem, .. }, ParsedOperand::Gpr(s, _)) => {
                    Ok(FuncStmt::Inst(ParsedInst::MovMR(size, mem, s)))
                }
                (ParsedOperand::Gpr(d, _), ParsedOperand::Imm(imm)) => {
                    Ok(FuncStmt::Inst(ParsedInst::MovRI(size, d, imm, false)))
                }
                (ParsedOperand::Mem { mem, .. }, ParsedOperand::Imm(imm)) => {
                    Ok(FuncStmt::Inst(ParsedInst::MovMI(
                        size,
                        mem,
                        imm_for_size(imm, size, stmt)?,
                    )))
                }
                _ => Err(fail("`mov` operands", stmt)),
            }
        }
        "xchg" => {
            let size = resolve_gpr_size(att_size, &dst, &src, stmt)?;
            match (dst, src) {
                (ParsedOperand::Gpr(a, _), ParsedOperand::Gpr(b, _)) => {
                    ensure_no_lock(lock, stmt)?;
                    Ok(FuncStmt::Inst(ParsedInst::Xchg(
                        size,
                        a,
                        RmExpr::Reg(b),
                        false,
                    )))
                }
                (ParsedOperand::Gpr(reg, _), ParsedOperand::Mem { mem, .. })
                | (ParsedOperand::Mem { mem, .. }, ParsedOperand::Gpr(reg, _)) => Ok(
                    FuncStmt::Inst(ParsedInst::Xchg(size, reg, RmExpr::Mem(mem), lock)),
                ),
                _ => Err(fail("`xchg` operands", stmt)),
            }
        }
        "cmpxchg" | "xadd" => {
            let size = resolve_gpr_size(att_size, &dst, &src, stmt)?;
            let ParsedOperand::Gpr(src_r, _) = src else {
                return Err(fail("atomic instruction requires GPR source", stmt));
            };
            let dst_rm = match dst {
                ParsedOperand::Gpr(g, _) if !lock => RmExpr::Reg(g),
                ParsedOperand::Mem { mem, .. } => RmExpr::Mem(mem),
                _ => return Err(fail("atomic destination", stmt)),
            };
            Ok(FuncStmt::Inst(if mnem == "cmpxchg" {
                ParsedInst::Cmpxchg(size, dst_rm, src_r, lock)
            } else {
                ParsedInst::Xadd(size, dst_rm, src_r, lock)
            }))
        }
        "test" => {
            ensure_no_lock(lock, stmt)?;
            let size = resolve_gpr_size(att_size, &dst, &src, stmt)?;
            match (dst, src) {
                (ParsedOperand::Gpr(a, _), ParsedOperand::Gpr(b, _)) => {
                    Ok(FuncStmt::Inst(ParsedInst::Test(size, RmExpr::Reg(a), Ok(b))))
                }
                (ParsedOperand::Mem { mem, .. }, ParsedOperand::Gpr(r, _))
                | (ParsedOperand::Gpr(r, _), ParsedOperand::Mem { mem, .. }) => Ok(
                    FuncStmt::Inst(ParsedInst::Test(size, RmExpr::Mem(mem), Ok(r))),
                ),
                (op, ParsedOperand::Imm(imm)) => Ok(FuncStmt::Inst(ParsedInst::Test(
                    size,
                    as_rm_unsized(op, stmt)?,
                    Err(imm_for_size(imm, size, stmt)?),
                ))),
                _ => Err(fail("`test` operands", stmt)),
            }
        }
        "imul" => {
            ensure_no_lock(lock, stmt)?;
            let ParsedOperand::Gpr(d, dsz) = dst else {
                return Err(fail("`imul` requires GPR dst", stmt));
            };
            let size = att_size.unwrap_or(dsz);
            match src {
                ParsedOperand::Imm(imm) => Ok(FuncStmt::Inst(ParsedInst::Imul3(
                    size,
                    d,
                    RmExpr::Reg(d),
                    imm_for_size(imm, size, stmt)?,
                ))),
                other => Ok(FuncStmt::Inst(ParsedInst::Imul2(
                    size,
                    d,
                    as_rm_unsized(other, stmt)?,
                ))),
            }
        }
        "add" | "or" | "adc" | "sbb" | "and" | "sub" | "xor" | "cmp" => {
            let op = match mnem {
                "add" => AluOp::Add,
                "or" => AluOp::Or,
                "adc" => AluOp::Adc,
                "sbb" => AluOp::Sbb,
                "and" => AluOp::And,
                "sub" => AluOp::Sub,
                "xor" => AluOp::Xor,
                _ => AluOp::Cmp,
            };
            if lock && (op == AluOp::Cmp || !matches!(dst, ParsedOperand::Mem { .. })) {
                return Err(fail("invalid `lock` on", stmt));
            }
            let size = resolve_gpr_size(att_size, &dst, &src, stmt)?;
            match (dst, src) {
                (ParsedOperand::Gpr(d, _), ParsedOperand::Gpr(s, _)) => {
                    Ok(FuncStmt::Inst(ParsedInst::AluRR(op, size, d, s)))
                }
                (ParsedOperand::Gpr(d, _), ParsedOperand::Mem { mem, .. }) => {
                    Ok(FuncStmt::Inst(ParsedInst::AluRM(op, size, d, mem)))
                }
                (ParsedOperand::Mem { mem, .. }, ParsedOperand::Gpr(s, _)) => {
                    Ok(FuncStmt::Inst(ParsedInst::AluMR(op, size, mem, s, lock)))
                }
                (op_dst, ParsedOperand::Imm(imm)) => {
                    let is_mem = matches!(op_dst, ParsedOperand::Mem { .. });
                    Ok(FuncStmt::Inst(ParsedInst::AluRI(
                        op,
                        size,
                        as_rm_unsized(op_dst, stmt)?,
                        imm_for_size(imm, size, stmt)?,
                        lock && is_mem,
                    )))
                }
                _ => Err(fail("ALU operands", stmt)),
            }
        }
        "shl" | "sal" | "shr" | "sar" | "rol" | "ror" => {
            ensure_no_lock(lock, stmt)?;
            let sh_op = match mnem {
                "shl" | "sal" => ShiftOp::Shl,
                "shr" => ShiftOp::Shr,
                "sar" => ShiftOp::Sar,
                "rol" => ShiftOp::Rol,
                _ => ShiftOp::Ror,
            };
            let (dst_rm, size) = as_rm_sized(dst, att_size, stmt)?;
            let count = match src {
                ParsedOperand::Gpr(Gpr::Rcx, GprSize::B8) => None,
                ParsedOperand::Imm(imm) => {
                    Some(u8::try_from(imm).map_err(|_| fail("shift count out of u8", stmt))?)
                }
                _ => return Err(fail("shift count", stmt)),
            };
            Ok(FuncStmt::Inst(ParsedInst::Shift(sh_op, size, dst_rm, count)))
        }
        "bt" | "bts" | "btr" | "btc" => {
            let bit_op = match mnem {
                "bt" => BitOp::Bt,
                "bts" => BitOp::Bts,
                "btr" => BitOp::Btr,
                _ => BitOp::Btc,
            };
            if lock && (bit_op == BitOp::Bt || !matches!(dst, ParsedOperand::Mem { .. })) {
                return Err(fail("invalid `lock` on", stmt));
            }
            let size = resolve_gpr_size(att_size, &dst, &src, stmt)?;
            let base = as_rm_unsized(dst, stmt)?;
            let bit = match src {
                ParsedOperand::Gpr(b, _) => Ok(b),
                ParsedOperand::Imm(imm) => {
                    Err(u8::try_from(imm).map_err(|_| fail("bit index out of u8", stmt))?)
                }
                _ => return Err(fail("bit operand", stmt)),
            };
            Ok(FuncStmt::Inst(ParsedInst::Bit(
                bit_op, size, base, bit, lock,
            )))
        }
        "bsf" | "bsr" | "lzcnt" | "tzcnt" | "popcnt" => {
            ensure_no_lock(lock, stmt)?;
            let scan_op = match mnem {
                "bsf" => BitScanOp::Bsf,
                "bsr" => BitScanOp::Bsr,
                "lzcnt" => BitScanOp::Lzcnt,
                "tzcnt" => BitScanOp::Tzcnt,
                _ => BitScanOp::Popcnt,
            };
            let ParsedOperand::Gpr(d, dsz) = dst else {
                return Err(fail("bit-scan requires GPR dst", stmt));
            };
            Ok(FuncStmt::Inst(ParsedInst::BitScan(
                scan_op,
                att_size.unwrap_or(dsz),
                d,
                as_rm_unsized(src, stmt)?,
            )))
        }
        _ => Err(fail("instruction", stmt)),
    }
}

#[allow(clippy::too_many_arguments)]
fn parse_scalar_3op(
    mnem: &str,
    att_size: Option<GprSize>,
    raw0: &str,
    raw1: &str,
    raw2: &str,
    lock: bool,
    syntax: SyntaxMode,
    consts: &FxHashMap<String, i128>,
    stmt: &str,
) -> Result<FuncStmt, CodegenError> {
    ensure_no_lock(lock, stmt)?;
    let (op0, op1, op2) = if syntax.is_att() {
        (raw2, raw1, raw0)
    } else {
        (raw0, raw1, raw2)
    };
    let a = parse_operand(op0, syntax, consts)?;
    let b = parse_operand(op1, syntax, consts)?;
    let c = parse_operand(op2, syntax, consts)?;

    match mnem {
        "imul" => {
            let ParsedOperand::Gpr(dst, dsz) = a else {
                return Err(fail("3-op `imul` requires GPR dst", stmt));
            };
            let src = as_rm_unsized(b, stmt)?;
            let ParsedOperand::Imm(imm) = c else {
                return Err(fail("3-op `imul` requires immediate", stmt));
            };
            let size = att_size.unwrap_or(dsz);
            Ok(FuncStmt::Inst(ParsedInst::Imul3(
                size,
                dst,
                src,
                imm_for_size(imm, size, stmt)?,
            )))
        }
        "shld" | "shrd" => {
            let ParsedOperand::Gpr(src, ssz) = b else {
                return Err(fail("double-shift requires GPR src", stmt));
            };
            let dst = as_rm_unsized(a, stmt)?;
            let count = match c {
                ParsedOperand::Gpr(Gpr::Rcx, GprSize::B8) => None,
                ParsedOperand::Imm(imm) => {
                    Some(u8::try_from(imm).map_err(|_| fail("double-shift imm8 overflow", stmt))?)
                }
                _ => return Err(fail("double-shift count", stmt)),
            };
            Ok(FuncStmt::Inst(ParsedInst::DoubleShift(
                mnem == "shrd",
                att_size.unwrap_or(ssz),
                dst,
                src,
                count,
            )))
        }
        _ => Err(fail("3-operand instruction", stmt)),
    }
}

/// Resolution context passed while emitting parsed instructions into [`Assembler`].
pub(super) struct EmitInstCtx<'a> {
    pub func_name: &'a str,
    pub numeric_defs: &'a [(u32, usize, LabelId)],
    pub local_defs: &'a FxHashMap<String, LabelId>,
    pub all_syms: &'a mut FxHashMap<String, SymRef>,
    pub next_sym: &'a mut u32,
    pub extra_externs: &'a mut Vec<GlobalAsmExtern>,
    pub weaks: &'a FxHashSet<String>,
}

impl EmitInstCtx<'_> {
    fn find_numeric(&self, num: u32, forward: bool, pos: usize) -> Result<LabelId, CodegenError> {
        let found = if forward {
            self.numeric_defs
                .iter()
                .find(|&&(n, p, _)| n == num && p > pos)
                .map(|&(_, _, l)| l)
        } else {
            self.numeric_defs
                .iter()
                .rev()
                .find(|&&(n, p, _)| n == num && p < pos)
                .map(|&(_, _, l)| l)
        };
        found.ok_or_else(|| {
            let dir = if forward { 'f' } else { 'b' };
            CodegenError::unsupported(&format!(
                "global_asm undefined numeric label `{num}{dir}` in `{}`",
                self.func_name
            ))
        })
    }

    fn resolve_symbol(&mut self, sym_name: &str) -> SymRef {
        if let Some(&sym) = self.all_syms.get(sym_name) {
            return sym;
        }
        let sym = SymRef(*self.next_sym);
        *self.next_sym += 1;
        self.all_syms.insert(sym_name.to_owned(), sym);
        self.extra_externs.push(GlobalAsmExtern {
            sym,
            name: sym_name.to_owned(),
            weak_import: self.weaks.contains(sym_name),
        });
        sym
    }

    fn resolve_mem(&mut self, expr: &MemExpr, pos: usize) -> Result<Mem, CodegenError> {
        match expr {
            MemExpr::Direct(m) => Ok(*m),
            MemExpr::SegDisp { .. } => Err(CodegenError::unsupported(
                "global_asm segment-relative absolute offset only supported in `mov`",
            )),
            MemExpr::RipTarget {
                target,
                reloc,
                addend,
            } => match target {
                BranchTarget::Numeric { num, forward } => {
                    if *reloc != SymReloc::PcRel {
                        return Err(CodegenError::unsupported(
                            "global_asm relocation modifier on numeric local label",
                        ));
                    }
                    let label = self.find_numeric(*num, *forward, pos)?;
                    let a32 = i32::try_from(*addend).map_err(|_| {
                        CodegenError::unsupported("global_asm local label addend overflow")
                    })?;
                    Ok(Mem::RipLabel { label, addend: a32 })
                }
                BranchTarget::Symbol(name) => {
                    if *reloc == SymReloc::PcRel
                        && let Some(&label) = self.local_defs.get(name)
                    {
                        let a32 = i32::try_from(*addend).map_err(|_| {
                            CodegenError::unsupported("global_asm local label addend overflow")
                        })?;
                        return Ok(Mem::RipLabel { label, addend: a32 });
                    }
                    Ok(Mem::RipSym {
                        sym: self.resolve_symbol(name),
                        reloc: *reloc,
                        addend: *addend,
                    })
                }
            },
        }
    }

    fn resolve_rm(&mut self, rm: &RmExpr, pos: usize) -> Result<GprRm, CodegenError> {
        match rm {
            RmExpr::Reg(g) => Ok(GprRm::Reg(*g)),
            RmExpr::Mem(m) => Ok(GprRm::Mem(self.resolve_mem(m, pos)?)),
        }
    }

    fn resolve_vec_rm(&mut self, rm: &VecRmExpr, pos: usize) -> Result<VecRm, CodegenError> {
        match rm {
            VecRmExpr::Reg(v) => Ok(VecRm::Reg(*v)),
            VecRmExpr::Mem(m) => Ok(VecRm::Mem(self.resolve_mem(m, pos)?)),
        }
    }
}

fn emit_mov_seg_disp(
    a: &mut Assembler,
    size: GprSize,
    reg: Gpr,
    seg: Segment,
    disp: u32,
    store: bool,
) {
    a.emit_raw(&[seg as u8]);
    if size == GprSize::B16 {
        a.emit_raw(&[0x66]);
    }
    let rex_w = size == GprSize::B64;
    let force_rex = size == GprSize::B8 && reg.needs_rex_for_byte();
    if rex_w || reg.high_bit() || force_rex {
        a.emit_raw(&[0x40 | (u8::from(rex_w) << 3) | (u8::from(reg.high_bit()) << 2)]);
    }
    let op = match (store, size) {
        (false, GprSize::B8) => 0x8A,
        (false, _) => 0x8B,
        (true, GprSize::B8) => 0x88,
        (true, _) => 0x89,
    };
    let d = disp.to_le_bytes();
    a.emit_raw(&[op, (reg.low3() << 3) | 0x04, 0x25, d[0], d[1], d[2], d[3]]);
}

/// Emits one [`ParsedInst`] into `a`, resolving labels and symbols via `ctx`.
pub(super) fn emit_parsed_inst(
    a: &mut Assembler,
    inst: &ParsedInst,
    pos: usize,
    ctx: &mut EmitInstCtx<'_>,
) -> Result<(), CodegenError> {
    match inst {
        ParsedInst::Zero(bytes, _) => a.emit_raw(bytes),
        ParsedInst::RetImm(imm16) => {
            let [lo, hi] = imm16.to_le_bytes();
            a.emit_raw(&[0xC2, lo, hi]);
        }
        ParsedInst::Jmp(target) => match target {
            IndirectOrDirectTarget::Direct(BranchTarget::Numeric { num, forward }) => {
                a.jmp_label(ctx.find_numeric(*num, *forward, pos)?);
            }
            IndirectOrDirectTarget::Direct(BranchTarget::Symbol(name)) => {
                if let Some(&lbl) = ctx.local_defs.get(name) {
                    a.jmp_label(lbl);
                } else {
                    let sym = ctx.resolve_symbol(name);
                    a.jmp_sym(sym);
                }
            }
            IndirectOrDirectTarget::Reg(r) => a.jmp_reg(*r),
            IndirectOrDirectTarget::Mem(m) => a.jmp_mem(ctx.resolve_mem(m, pos)?)?,
        },
        ParsedInst::Jcc(cc, target) => {
            let lbl = match target {
                BranchTarget::Numeric { num, forward } => ctx.find_numeric(*num, *forward, pos)?,
                BranchTarget::Symbol(name) => *ctx
                    .local_defs
                    .get(name)
                    .ok_or_else(|| fail("conditional branch to non-local symbol", name))?,
            };
            a.jcc_label(*cc, lbl);
        }
        ParsedInst::Call(target) => match target {
            IndirectOrDirectTarget::Direct(BranchTarget::Numeric { num, forward }) => {
                a.call_label(ctx.find_numeric(*num, *forward, pos)?);
            }
            IndirectOrDirectTarget::Direct(BranchTarget::Symbol(name)) => {
                if let Some(&lbl) = ctx.local_defs.get(name) {
                    a.call_label(lbl);
                } else {
                    let sym = ctx.resolve_symbol(name);
                    a.call_sym(sym);
                }
            }
            IndirectOrDirectTarget::Reg(r) => a.call_reg(*r),
            IndirectOrDirectTarget::Mem(m) => a.call_mem(ctx.resolve_mem(m, pos)?)?,
        },
        ParsedInst::PushReg(g) => a.push(*g),
        ParsedInst::PushImm(imm) => a.push_imm32(*imm),
        ParsedInst::PopReg(g) => a.pop(*g),
        ParsedInst::MovRR(sz, d, s) => a.mov_rr(*sz, *d, *s)?,
        ParsedInst::MovRM(sz, d, mem) => {
            if let MemExpr::SegDisp { seg, disp } = *mem {
                emit_mov_seg_disp(a, *sz, *d, seg, disp, false);
            } else {
                let m = ctx.resolve_mem(mem, pos)?;
                a.mov_rm(*sz, *d, m)?;
            }
        }
        ParsedInst::MovMR(sz, mem, s) => {
            if let MemExpr::SegDisp { seg, disp } = *mem {
                emit_mov_seg_disp(a, *sz, *s, seg, disp, true);
            } else {
                let m = ctx.resolve_mem(mem, pos)?;
                a.mov_mr(*sz, m, *s)?;
            }
        }
        ParsedInst::MovRI(sz, d, imm, force64) => {
            if *sz == GprSize::B64 {
                if *force64 || !(i128::from(i32::MIN)..=i128::from(i32::MAX)).contains(imm) {
                    if *imm < i128::from(i64::MIN) || *imm > i128::from(u64::MAX) {
                        return Err(CodegenError::unsupported(
                            "global_asm 64-bit immediate out of range",
                        ));
                    }
                    a.mov_ri64(*d, *imm as u64);
                } else {
                    a.mov_ri32(GprSize::B64, *d, *imm as i32);
                }
            } else {
                a.mov_ri32(*sz, *d, imm_for_size(*imm, *sz, "mov")?);
            }
        }
        ParsedInst::MovMI(sz, mem, imm) => a.mov_mi(*sz, ctx.resolve_mem(mem, pos)?, *imm)?,
        ParsedInst::MovExt {
            signed,
            dst_size,
            dst,
            src_size,
            src,
        } => {
            let rm = ctx.resolve_rm(src, pos)?;
            if *signed && *src_size == GprSize::B32 && *dst_size == GprSize::B64 {
                a.movsxd(*dst, rm)?;
            } else if *signed {
                a.movsx(*dst_size, *dst, *src_size, rm)?;
            } else {
                a.movzx(*dst_size, *dst, *src_size, rm)?;
            }
        }
        ParsedInst::Lea(sz, d, mem) => a.lea(*sz, *d, ctx.resolve_mem(mem, pos)?)?,
        ParsedInst::Xchg(sz, reg, rm, lock) => {
            let rm = ctx.resolve_rm(rm, pos)?;
            a.xchg_rm_prefixed(*sz, *reg, rm, *lock, None)?;
        }
        ParsedInst::Cmovcc(cc, sz, d, src) => a.cmovcc(*cc, *sz, *d, ctx.resolve_rm(src, pos)?)?,
        ParsedInst::Setcc(cc, dst) => a.setcc(*cc, ctx.resolve_rm(dst, pos)?)?,
        ParsedInst::AluRR(op, sz, d, s) => a.alu_rr(*op, *sz, *d, *s)?,
        ParsedInst::AluRM(op, sz, d, mem) => a.alu_rm(*op, *sz, *d, ctx.resolve_mem(mem, pos)?)?,
        ParsedInst::AluMR(op, sz, mem, s, lock) => {
            let m = ctx.resolve_mem(mem, pos)?;
            a.alu_mr_prefixed(*op, *sz, m, *s, *lock, None)?;
        }
        ParsedInst::AluRI(op, sz, dst, imm, lock) => {
            let rm = ctx.resolve_rm(dst, pos)?;
            a.alu_ri_prefixed(*op, *sz, rm, *imm, *lock, None)?;
        }
        ParsedInst::Test(sz, dst, src) => {
            let rm = ctx.resolve_rm(dst, pos)?;
            match *src {
                Ok(r) => a.test_rm(*sz, rm, r)?,
                Err(imm) => a.test_ri(*sz, rm, imm)?,
            }
        }
        ParsedInst::Imul2(sz, d, src) => a.imul_rr(*sz, *d, ctx.resolve_rm(src, pos)?)?,
        ParsedInst::Imul3(sz, d, src, imm) => a.imul_rri(*sz, *d, ctx.resolve_rm(src, pos)?, *imm)?,
        ParsedInst::Unary(op, sz, dst, lock) => {
            let rm = ctx.resolve_rm(dst, pos)?;
            match *op {
                UnaryGprOp::Neg => a.neg_prefixed(*sz, rm, *lock, None)?,
                UnaryGprOp::Not => a.not_prefixed(*sz, rm, *lock, None)?,
                UnaryGprOp::Inc => a.inc_rm_prefixed(*sz, rm, *lock, None)?,
                UnaryGprOp::Dec => a.dec_rm_prefixed(*sz, rm, *lock, None)?,
                UnaryGprOp::Mul => a.mul_r(*sz, rm)?,
                UnaryGprOp::Imul => a.imul_r(*sz, rm)?,
                UnaryGprOp::Div => a.div_r(*sz, rm)?,
                UnaryGprOp::Idiv => a.idiv_r(*sz, rm)?,
            }
        }
        ParsedInst::Shift(op, sz, dst, count) => {
            let rm = ctx.resolve_rm(dst, pos)?;
            match *count {
                None => a.shift_cl(*op, *sz, rm)?,
                Some(imm) => a.shift_imm(*op, *sz, rm, imm)?,
            }
        }
        ParsedInst::DoubleShift(right, sz, dst, src, count) => {
            let rm = ctx.resolve_rm(dst, pos)?;
            match (*right, *count) {
                (false, None) => a.shld_cl(*sz, rm, *src)?,
                (true, None) => a.shrd_cl(*sz, rm, *src)?,
                (false, Some(imm)) => a.shld_imm(*sz, rm, *src, imm)?,
                (true, Some(imm)) => a.shrd_imm(*sz, rm, *src, imm)?,
            }
        }
        ParsedInst::Bit(op, sz, base, bit, lock) => {
            let rm = ctx.resolve_rm(base, pos)?;
            match (*op, *bit) {
                (BitOp::Bt, Ok(r)) => a.bt_rr(*sz, rm, r)?,
                (BitOp::Bts, Ok(r)) => a.bts_rr_prefixed(*sz, rm, r, *lock, None)?,
                (BitOp::Btr, Ok(r)) => a.btr_rr_prefixed(*sz, rm, r, *lock, None)?,
                (BitOp::Btc, Ok(r)) => a.btc_rr_prefixed(*sz, rm, r, *lock, None)?,
                (BitOp::Bt, Err(i)) => a.bt_ri(*sz, rm, i)?,
                (BitOp::Bts, Err(i)) => a.bts_ri_prefixed(*sz, rm, i, *lock, None)?,
                (BitOp::Btr, Err(i)) => a.btr_ri_prefixed(*sz, rm, i, *lock, None)?,
                (BitOp::Btc, Err(i)) => a.btc_ri_prefixed(*sz, rm, i, *lock, None)?,
            }
        }
        ParsedInst::BitScan(op, sz, dst, src) => {
            let rm = ctx.resolve_rm(src, pos)?;
            match *op {
                BitScanOp::Bsf => a.bsf(*sz, *dst, rm)?,
                BitScanOp::Bsr => a.bsr(*sz, *dst, rm)?,
                BitScanOp::Lzcnt => a.lzcnt(*sz, *dst, rm)?,
                BitScanOp::Tzcnt => a.tzcnt(*sz, *dst, rm)?,
                BitScanOp::Popcnt => a.popcnt(*sz, *dst, rm)?,
            }
        }
        ParsedInst::Bswap(sz, reg) => a.bswap(*sz, *reg)?,
        ParsedInst::Cmpxchg(sz, dst, src, lock) => {
            let rm = ctx.resolve_rm(dst, pos)?;
            a.cmpxchg(*sz, rm, *src, *lock)?;
        }
        ParsedInst::Cmpxchg16b(mem, lock) => a.cmpxchg16b(ctx.resolve_mem(mem, pos)?, *lock)?,
        ParsedInst::Xadd(sz, dst, src, lock) => {
            let rm = ctx.resolve_rm(dst, pos)?;
            a.xadd_prefixed(*sz, rm, *src, *lock, None)?;
        }
        ParsedInst::SseMovLoad(op, d, src) => {
            let rm = ctx.resolve_vec_rm(src, pos)?;
            match *op {
                SseMovOp::Movaps => a.movaps_rm(*d, rm)?,
                SseMovOp::Movups => a.movups_rm(*d, rm)?,
                SseMovOp::Movdqa => a.movdqa_rm(*d, rm)?,
                SseMovOp::Movdqu => a.movdqu_rm(*d, rm)?,
                SseMovOp::Movss => a.movss_rm(*d, rm)?,
                SseMovOp::Movsd => a.movsd_rm(*d, rm)?,
                SseMovOp::Movq => a.movq_xmm_rm(*d, rm)?,
            }
        }
        ParsedInst::SseMovStore(op, dst, s) => {
            let m = ctx.resolve_mem(dst, pos)?;
            match *op {
                SseMovOp::Movaps => a.movaps_mr(m, *s)?,
                SseMovOp::Movups => a.movups_mr(m, *s)?,
                SseMovOp::Movdqa => a.movdqa_mr(m, *s)?,
                SseMovOp::Movdqu => a.movdqu_mr(m, *s)?,
                SseMovOp::Movss => a.movss_mr(m, *s)?,
                SseMovOp::Movsd => a.movsd_mr(m, *s)?,
                SseMovOp::Movq => a.movq_xmm_mr(m, *s)?,
            }
        }
        ParsedInst::SseMovGpr {
            is_64,
            to_xmm,
            xmm,
            rm,
        } => {
            let rm = ctx.resolve_rm(rm, pos)?;
            match (*is_64, *to_xmm) {
                (true, true) => a.movq_to_xmm(*xmm, rm)?,
                (true, false) => a.movq_from_xmm(rm, *xmm)?,
                (false, true) => a.movd_to_xmm(*xmm, rm)?,
                (false, false) => a.movd_from_xmm(rm, *xmm)?,
            }
        }
        ParsedInst::SseBin(op, d, src) => {
            let rm = ctx.resolve_vec_rm(src, pos)?;
            match *op {
                SseBinOp::Pxor => a.pxor(*d, rm)?,
                SseBinOp::Por => a.por(*d, rm)?,
                SseBinOp::Pand => a.pand(*d, rm)?,
                SseBinOp::Pandn => a.pandn(*d, rm)?,
                SseBinOp::Xorps => a.xorps(*d, rm)?,
                SseBinOp::Xorpd => a.xorpd(*d, rm)?,
                SseBinOp::Andps => a.andps(*d, rm)?,
                SseBinOp::Andpd => a.andpd(*d, rm)?,
                SseBinOp::Orps => a.orps(*d, rm)?,
                SseBinOp::Orpd => a.orpd(*d, rm)?,
            }
        }
        ParsedInst::AvxMovLoad(op, w, d, src) => {
            let rm = ctx.resolve_vec_rm(src, pos)?;
            match *op {
                AvxMovOp::Vmovaps => a.vmovaps_rm(*w, *d, rm)?,
                AvxMovOp::Vmovups => a.vmovups_rm(*w, *d, rm)?,
                AvxMovOp::Vmovdqa => a.vmovdqa_rm(*w, *d, rm)?,
                AvxMovOp::Vmovdqu => a.vmovdqu_rm(*w, *d, rm)?,
            }
        }
        ParsedInst::AvxMovStore(op, w, dst, s) => {
            let m = ctx.resolve_mem(dst, pos)?;
            match *op {
                AvxMovOp::Vmovaps => a.vmovaps_mr(*w, m, *s)?,
                AvxMovOp::Vmovups => a.vmovups_mr(*w, m, *s)?,
                AvxMovOp::Vmovdqa => a.vmovdqa_mr(*w, m, *s)?,
                AvxMovOp::Vmovdqu => a.vmovdqu_mr(*w, m, *s)?,
            }
        }
        ParsedInst::AvxBin(op, w, d, s1, s2) => {
            let rm = ctx.resolve_vec_rm(s2, pos)?;
            match *op {
                AvxBinOp::Vpxor => a.vpxor(*w, *d, *s1, rm)?,
                AvxBinOp::Vxorps => a.vxorps(*w, *d, *s1, rm)?,
            }
        }
    }
    Ok(())
}
