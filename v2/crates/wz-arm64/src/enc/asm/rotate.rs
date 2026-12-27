//! In guarded store loops, skip edges often jump to the latch and then
//! immediately take the backedge. Put the latch before the header, so
//! they need only one taken branch. Invert the guard of the first update
//! and let that update fall through to the latch, too.
//!
//! ```text
//!     head:    tests; b.fail other       b head
//!     update:  ...; b latch         update: ...
//!     other:   tests; ...           latch:  step; b.done exit
//!     latch:   step; b.more head    head:   tests; b.pass update
//!     exit:                         other:  tests; ...; b latch
//!                                   exit:
//! ```
use super::{Assembler, BranchKind, Item, Label};

struct Layout {
    head: usize,
    guard: usize,
    jump: usize,
    latch: usize,
    back: usize,
    start: Label,
    resume: Label,
}
fn invert(item: &Item, target: Label) -> Option<Item> {
    let Item::Branch {
        kind: BranchKind::BCond(c),
        ..
    } = *item
    else {
        return None;
    };
    if c.enc() >= 14 {
        return None;
    }
    Some(Item::Branch {
        kind: BranchKind::BCond(c.invert()),
        target,
    })
}
fn find(items: &[Item], back: usize) -> Option<Layout> {
    let Item::Branch {
        kind: BranchKind::BCond(_),
        target: start,
    } = items[back]
    else {
        return None;
    };
    let lower = back.saturating_sub(64);
    let head = lower
        + items[lower..back]
            .iter()
            .rposition(|i| matches!(i,Item::Bind(l) if *l==start))?;
    if back - head < 14 {
        return None;
    }
    let mut jump = None;
    for (j, i) in items[head..back].iter().enumerate() {
        match *i {
            // Raw PC-relative words cannot move. Branches emitted by
            // the compiler are symbolic and get new displacements later.
            Item::Word(w)
                if w & 0x1f00_0000 == 0x1000_0000
                    || w & 0x3b00_0000 == 0x1800_0000
                    || w & 0x7c00_0000 == 0x1400_0000
                    || w & 0x7c00_0000 == 0x3400_0000
                    || w & 0xff00_0000 == 0x5400_0000 =>
            {
                return None;
            }
            Item::Word(_)
            | Item::Bind(_)
            | Item::Branch {
                kind: BranchKind::BCond(_),
                ..
            } => (),
            Item::Branch {
                kind: BranchKind::B,
                target,
            } if jump.is_none() => jump = Some((head + j, target)),
            _ => return None,
        }
    }
    let (jump, resume) = jump?;
    let latch = jump
        + 1
        + items[jump + 1..back]
            .iter()
            .position(|i| matches!(i,Item::Bind(l) if *l==resume))?;
    if !(2..=6).contains(&(back - latch))
        || !items[latch + 1..back]
            .iter()
            .all(|i| matches!(i, Item::Word(_) | Item::Bind(_)))
    {
        return None;
    }
    let guard = head
        + items[head..jump]
            .iter()
            .rposition(|i| matches!(i, Item::Branch { .. }))?;
    let Item::Branch { target: other, .. } = items[guard] else {
        return None;
    };
    if !items[jump + 1..latch]
        .iter()
        .take_while(|i| matches!(i, Item::Bind(_)))
        .any(|i| matches!(i,Item::Bind(l) if *l==other))
    {
        return None;
    }
    if items[jump + 1..latch]
        .iter()
        .filter(|i| matches!(i,Item::Branch{target,..} if *target==resume))
        .count()
        < 2
    {
        return None;
    }
    let writes = |slice: &[Item]| {
        slice
            .iter()
            .filter(|i| matches!(i,Item::Word(w) if w & 0x3fc0_0000==0x3800_0000))
            .count()
    };
    if writes(&items[guard + 1..jump]) < 2 || writes(&items[jump + 1..latch]) < 2 {
        return None;
    }
    invert(&items[back], start)?;
    invert(&items[guard], start)?;
    Some(Layout {
        head,
        guard,
        jump,
        latch,
        back,
        start,
        resume,
    })
}

pub(super) fn run(a: &mut Assembler) {
    if !(16..=4096).contains(&a.items.len()) {
        return;
    }
    let Some(Layout {
        head,
        guard,
        jump,
        latch,
        back,
        start,
        resume,
    }) = (14..a.items.len()).find_map(|i| find(&a.items, i))
    else {
        return;
    };
    if !a.entries.is_empty() || a.pool_islands != 0 {
        return;
    }
    let update = a.new_label();
    let exit = a.new_label();
    a.bound[update.index() as usize] = true;
    a.bound[exit.index() as usize] = true;
    let old = &a.items;
    let mut seq = Vec::with_capacity(back - head + 4);
    seq.push(Item::Branch {
        kind: BranchKind::B,
        target: start,
    });
    seq.push(Item::Bind(update));
    seq.extend_from_slice(&old[guard + 1..jump]);
    let l = head + seq.len();
    seq.extend_from_slice(&old[latch..back]);
    seq.push(invert(&old[back], exit).unwrap());
    let h = head + seq.len();
    seq.extend_from_slice(&old[head..guard]);
    seq.push(invert(&old[guard], update).unwrap());
    let o = head + seq.len();
    seq.extend_from_slice(&old[jump + 1..latch]);
    seq.push(Item::Branch {
        kind: BranchKind::B,
        target: resume,
    });
    seq.push(Item::Bind(exit));
    let delta = seq.len() - (back - head + 1);
    a.items.splice(head..=back, seq);
    for (idx, _) in &mut a.debug_anchors {
        let i = *idx as usize;
        *idx = if i < head {
            i
        } else if i <= guard {
            h + i - head
        } else if i <= jump {
            head + 2 + i - guard - 1
        } else if i < latch {
            o + i - jump - 1
        } else if i <= back {
            l + i - latch
        } else {
            i + delta
        } as u32;
    }
    a.debug_anchors.sort_by_key(|v| v.0);
    a.nominal += 4;
}

#[cfg(test)]
mod tests {
    use super::super::Cond;
    use super::*;

    fn stores() -> Assembler {
        let mut a = Assembler::new();
        let [head, other, latch] = std::array::from_fn(|_| a.new_label());
        a.bind(head);
        a.push(Item::Word(0xf100001f), 4);
        a.b_cond(Cond::Eq, other);
        a.push(Item::Word(0xf100003f), 4);
        a.b_cond(Cond::Eq, other);
        a.push(Item::Word(0xf8206801), 4);
        a.push(Item::Word(0xf8206802), 4);
        a.b(latch);
        a.bind(other);
        a.push(Item::Word(0xf100005f), 4);
        a.b_cond(Cond::Eq, latch);
        a.push(Item::Word(0xf100007f), 4);
        a.b_cond(Cond::Eq, latch);
        a.push(Item::Word(0xf8206803), 4);
        a.push(Item::Word(0xf8206804), 4);
        a.bind(latch);
        a.push(Item::Word(0x91000400), 4);
        a.push(Item::Word(0xf101001f), 4);
        a.b_cond(Cond::Ne, head);
        a.debug_anchors = vec![(1, 100), (5, 110), (9, 120), (16, 130), (18, 140)];
        a
    }
    // Compare executed instructions across two iterations with different
    // guard outcomes. EQ and NE consume the same input decision.
    fn trace(a: &Assembler, mask: u32) -> Vec<u32> {
        let mut pc = 0;
        let mut rounds = 0;
        let mut bits = mask;
        let mut words = vec![];
        for _ in 0..80 {
            let Some(item) = a.items.get(pc) else {
                return words;
            };
            pc += 1;
            match *item {
                Item::Word(w) => words.push(w),
                Item::Bind(_) => (),
                Item::Branch { kind, target } => {
                    let taken = match kind {
                        BranchKind::B => true,
                        BranchKind::BCond(c) => {
                            let eq = if words.last() == Some(&0xf101001f) {
                                rounds += 1;
                                rounds == 2
                            } else {
                                let x = bits & 1 != 0;
                                bits >>= 1;
                                x
                            };
                            eq == (c == Cond::Eq)
                        }
                        _ => unreachable!(),
                    };
                    if taken {
                        pc = a
                            .items
                            .iter()
                            .position(|i| matches!(i, Item::Bind(l) if *l==target))
                            .unwrap();
                    }
                }
                _ => unreachable!(),
            }
        }
        panic!("did not exit")
    }
    #[test]
    fn both_store_paths_and_both_skip_edges_keep_their_effects() {
        let a = stores();
        let mut b = a.clone();
        run(&mut b);
        assert_eq!(b.labels, a.labels + 2);
        for mask in 0..256 {
            assert_eq!(trace(&a, mask), trace(&b, mask))
        }
        for &(old, line) in &a.debug_anchors {
            let new = b.debug_anchors.iter().find(|x| x.1 == line).unwrap().0;
            if let Item::Branch {
                kind: BranchKind::BCond(c),
                ..
            } = a.items[old as usize]
            {
                assert!(
                    matches!(b.items[new as usize],Item::Branch{kind:BranchKind::BCond(d),..} if d==c.invert())
                );
                continue;
            }
            assert!(
                matches!((&a.items[old as usize],&b.items[new as usize]),(Item::Word(x),Item::Word(y)) if x==y)
            );
        }
        assert!(b.finish().is_ok());
    }
    #[test]
    fn no_rotation_with_pinned_or_pc_relative_instructions() {
        for item in [
            Item::PinnedWord(0xd503201f),
            Item::Word(0x14000001),
            Item::Word(0x58000000),
        ] {
            let mut a = stores();
            a.items[1] = item;
            run(&mut a);
            assert_eq!(a.labels, 3);
        }
    }
}
