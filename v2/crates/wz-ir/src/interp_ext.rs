//! WZIR v3 interpreter dispatch for target-specific opcodes (`MemSize`, `MemGrow`,
//! `AtomicWait`, `AtomicNotify`, `WasmSimd`, `SveOp`, `VaStart`).

use super::*;

pub(super) fn exec_v3_op(inst: &Inst) -> Result<Option<InterpValue>, InterpError> {
    match inst.op {
        Opcode::MemSize
        | Opcode::MemGrow
        | Opcode::AtomicWait
        | Opcode::AtomicNotify
        | Opcode::WasmSimd
        | Opcode::SveOp
        | Opcode::VaStart => Err(InterpError::InvalidRuntimeState(format!(
            "unsupported target-specific opcode {} in reference interpreter",
            inst.op
        ))),
        _ => Err(InterpError::InvalidRuntimeState(format!(
            "unexpected opcode {} in non-terminator executor",
            inst.op
        ))),
    }
}
