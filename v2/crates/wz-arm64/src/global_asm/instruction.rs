use super::*;
use crate::isel::asm::forms::relative;

pub(super) fn parse_inst_stmt(stmt: &str) -> Result<FuncStmt, CodegenError> {
    let mut split = stmt.splitn(2, |c: char| c.is_ascii_whitespace());
    let mnemonic = split.next().unwrap_or("").to_ascii_lowercase();
    let rest = split.next().unwrap_or("").trim();
    let ops = if rest.is_empty() {
        Vec::new()
    } else {
        split_asm_operands(rest)
    };

    let m = mnemonic.as_str();
    if let Some(word) = relative::immediate(m, &ops) {
        return Ok(FuncStmt::Step(AsmStep::Raw(A64Inst::RawWord(word))));
    }
    if matches!(m, "tbz" | "tbnz") && ops.len() == 3 {
        let (rt, bit) = relative::test_bit(ops[0], ops[1])
            .ok_or_else(|| CodegenError::unsupported("invalid test bit register or index"))?;
        return Ok(FuncStmt::TestBit {
            rt,
            bit,
            nonzero: m == "tbnz",
            target: parse_branch_target(ops[2])?,
        });
    }
    if m == "adrp" && ops.len() == 2 {
        let (rd, sz) = parse_fixed_gpr(ops[0])?;
        if sz == Size::X
            && !rd.is_sp()
            && let BranchTarget::Symbol(name) = parse_branch_target(ops[1])?
        {
            return Ok(FuncStmt::Page(rd, name));
        }
        return Err(CodegenError::unsupported(
            "invalid adrp destination or symbol",
        ));
    }
    if let Some(reloc_stmt) = coff::try_parse_reloc_inst(m, &ops)? {
        return Ok(reloc_stmt);
    }
    if matches!(m, "ldr" | "ldrsw" | "prfm")
        && ops.len() == 2
        && !ops[1].starts_with('[')
        && let Some(word) = relative::literal(m, ops[0])
    {
        return Ok(FuncStmt::Literal(word, parse_branch_target(ops[1])?));
    }
    if mnemonic == "b" && ops.len() == 1 {
        return Ok(FuncStmt::Branch {
            cond: None,
            target: parse_branch_target(ops[0])?,
        });
    }
    if mnemonic == "bl" && ops.len() == 1 {
        return Ok(FuncStmt::Bl {
            target: parse_branch_target(ops[0])?,
        });
    }
    if ops.len() == 1
        && let Some(cond_s) = mnemonic.strip_prefix("b.").or_else(|| {
            (mnemonic.len() == 3 && mnemonic.starts_with('b')).then_some(&mnemonic[1..])
        })
        && let Some(cond) = parse_cond_code(cond_s)
    {
        return Ok(FuncStmt::Branch {
            cond: Some(cond),
            target: parse_branch_target(ops[0])?,
        });
    }
    if matches!(mnemonic.as_str(), "cbz" | "cbnz") && ops.len() == 2 {
        let (rt, size) = parse_fixed_gpr(ops[0])?;
        if rt.is_sp() {
            return Err(CodegenError::unsupported("cbz/cbnz register cannot be SP"));
        }
        return Ok(FuncStmt::Cbz {
            size,
            nonzero: mnemonic == "cbnz",
            rt,
            target: parse_branch_target(ops[1])?,
        });
    }
    if mnemonic == "adr" && ops.len() == 2 {
        let (rd, size) = parse_fixed_gpr(ops[0])?;
        if size != Size::X || rd.is_sp() {
            return Err(CodegenError::unsupported(
                "global_asm `adr` requires 64-bit destination register",
            ));
        }
        return Ok(FuncStmt::Adr {
            rd,
            target: parse_branch_target(ops[1])?,
        });
    }

    let step = parse_fixed_asm_statement(stmt)?;
    Ok(FuncStmt::Step(step))
}
