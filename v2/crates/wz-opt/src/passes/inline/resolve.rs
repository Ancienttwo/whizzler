//! Direct calls through immutable function tables exposed by inlining.
use crate::passes::util::resolve_rodata_ptr;
use wz_ir::{
    CallTarget, DataRelocKind, DataSection, FuncId, Function, GlobalRef, Inst, InstFlags, Linkage,
    Module, Opcode, TypeId, ValueFlags, ValueId,
};

fn def(f: &Function, v: ValueId) -> Option<&Inst> {
    let m = f.value_meta(v)?;
    if m.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    f.insts.get(m.def as usize)
}

fn target(module: &Module, f: &Function, call: &Inst) -> Option<FuncId> {
    let CallTarget::Indirect(sig) = &f.aux_calls.get(call.aux as usize)?.target else {
        return None;
    };
    let ptr = ValueId::new(*f.inst_raw_operands(call).first()?);
    let load = def(f, ptr)?;
    if load.op != Opcode::Load
        || load.flags.contains(InstFlags::VOLATILE)
        || f.value_type(ptr) != Some(TypeId::PTR)
    {
        return None;
    }
    let addr = ValueId::new(*f.inst_raw_operands(load).first()?);
    let (id, offset) = resolve_rodata_ptr(f, addr)?;
    let width = module.target.pointer_bytes() as u64;
    let start = offset as u64;
    let end = start.checked_add(width)?;
    let data = module.data_object(id)?;
    if end > data.bytes.len() as u64
        || data.writable
        || data.section != DataSection::Rodata
        || !matches!(data.linkage, Linkage::Internal | Linkage::Private)
        || data.relocs.len() > 128
    {
        return None;
    }
    // The entire load must be covered by one absolute pointer relocation.
    let mut overlaps = data.relocs.iter().filter(|r| {
        let pos = u64::from(r.offset);
        pos < end && pos + r.kind.byte_width(width) > start
    });
    let reloc = overlaps.next()?;
    if u64::from(reloc.offset) != start || overlaps.next().is_some() {
        return None;
    }
    let GlobalRef::Func(fid) = reloc.target else {
        return None;
    };
    let callee = module.defined_func(fid)?;
    if reloc.kind != DataRelocKind::AbsPtr
        || reloc.addend != 0
        || callee.sig != *sig
        || !matches!(callee.meta.linkage, Linkage::Internal | Linkage::Private)
    {
        return None;
    }
    Some(fid)
}

/// Inspect only newly cloned instructions. Leave the load to normal dead-code elimination.
pub(super) fn resolve_calls(module: &mut Module, ci: usize, start: usize) {
    for i in start..module.functions[ci].insts.len() {
        let f = &module.functions[ci];
        let inst = &f.insts[i];
        if inst.op != Opcode::IndirectCall
            || matches!(inst.ops_len, 0 | u16::MAX)
            || f.aux_calls.len() >= u16::MAX as usize
        {
            continue;
        }
        let Some(fid) = target(module, f, inst) else {
            continue;
        };
        let mut cd = f.aux_calls[inst.aux as usize].clone();
        cd.target = CallTarget::Direct(fid);
        let f = &mut module.functions[ci];
        let call = &mut f.insts[i];
        call.op = Opcode::Call;
        call.aux = f.aux_calls.len() as u16;
        f.aux_calls.push(cd);
        call.ops_start += 1;
        call.ops_len -= 1;
    }
}

#[test]
fn direct_only_for_exact_immutable_slot() {
    use wz_ir::{CallingConv, DataReloc, ModuleBuilder, Signature, TargetSpec, verify_module};
    let mut mb = ModuleBuilder::new(TargetSpec::host());
    let id = mb.declare_function("entry", vec![], vec![TypeId::I64], CallingConv::Rust);
    let callback = mb.declare_function(
        "identity",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    let mut b = mb.build_function(callback);
    let bb = b.create_block();
    b.switch_to_block(bb);
    let arg = b.param(0);
    b.ret(&[arg]);
    b.finish();
    let data = mb
        .module_mut()
        .add_data_object("table", 8, DataSection::Rodata, vec![0; 16]);
    let table = &mut mb.module_mut().data_objects[data.index()];
    table.linkage = Linkage::Internal;
    table
        .relocs
        .push(DataReloc::abs_ptr(8, GlobalRef::Func(callback), 0));
    let mut b = mb.build_function(id);
    let bb = b.create_block();
    b.switch_to_block(bb);
    let ptr = b.addr_of_data(data);
    let offset = b.const_int(TypeId::I64, 8);
    let addr = b.ptr_offset(ptr, offset);
    let loaded = b.load(addr, TypeId::PTR, 8);
    let sig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust);
    let result = b.indirect_call(loaded, sig, &[offset], None, None).unwrap();
    b.ret(&[result]);
    b.finish();
    let mut m = mb.finish();
    m.defined_func_mut(callback).unwrap().meta.linkage = Linkage::Internal;
    let ci = m.functions.iter().position(|f| f.id == id).unwrap();
    let index = m.functions[ci].value_meta(result).unwrap().def as usize;
    let relocs = &mut m.data_objects[data.index()].relocs;
    relocs.push(DataReloc::abs_ptr(7, GlobalRef::Func(callback), 0));
    resolve_calls(&mut m, ci, 0);
    assert_eq!(m.functions[ci].insts[index].op, Opcode::IndirectCall);
    m.data_objects[data.index()].relocs.pop();
    for (writable, addend, expected) in [(true, 0, false), (false, 1, false), (false, 0, true)] {
        let table = &mut m.data_objects[data.index()];
        table.writable = writable;
        table.relocs[0].addend = addend;
        resolve_calls(&mut m, ci, 0);
        let f = &m.functions[ci];
        assert_eq!(f.insts[index].op == Opcode::Call, expected);
    }
    m.functions[ci].compact_aux_tables();
    verify_module(&m).unwrap();
}
