//! Local PC-relative references are fixed up after branch relaxation.
use super::{A64Inst, AsmError, Assembler, Gpr, Item, Label, try_encode};

#[derive(Clone, Copy, Debug)]
pub(in crate::enc) enum PcRelative {
    Adr(Gpr),
    /// LDR (literal), LDRSW or PRFM with an empty imm19.
    Literal(u32),
}
impl PcRelative {
    pub(super) fn encode(self, displacement: i64, offset: u32) -> Result<u32, AsmError> {
        let invalid = |what| AsmError::OutOfRange {
            what,
            offset,
            displacement,
        };
        match self {
            Self::Adr(rd) => try_encode(&A64Inst::Adr {
                rd,
                offset: displacement.try_into().map_err(|_| invalid("adr"))?,
            })
            .map_err(|_| invalid("adr")),
            Self::Literal(word) => {
                if displacement % 4 != 0 || !(-1048576..1048576).contains(&displacement) {
                    return Err(invalid("literal load"));
                }
                Ok(word | ((displacement / 4) as u32 & 0x7ffff) << 5)
            }
        }
    }
}

impl Assembler {
    /// Emit an ADR to a local label within ±1 MiB.
    pub fn adr(&mut self, rd: Gpr, target: Label) {
        self.push(
            Item::PcRel {
                dst: PcRelative::Adr(rd),
                target,
            },
            4,
        );
        self.check_pool_hard();
    }
    pub(crate) fn literal_label(&mut self, word: u32, target: Label) {
        debug_assert_eq!(word & (0x7ffff << 5), 0);
        self.push(
            Item::PcRel {
                dst: PcRelative::Literal(word),
                target,
            },
            4,
        );
        self.check_pool_hard();
    }
}
