//! End-to-end WebAssembly Exception Handling (`+exception-handling`) tests:
//! - Binary encoding of `ValType::ExnRef (0x69)`, Section 13 (`SEC_TAG`),
//!   `IMPORT_KIND_TAG (0x04)`, `SYMTAB_EVENT (4)`, `R_WASM_TAG_INDEX_LEB (10)`,
//!   `try_table` (`0x1F`), `throw` (`0x08`), and `throw_ref` (`0x0A`),
//! - `rust-lld -flavor wasm` single- and multi-object tag linking (weak defined
//!   tags + imported tags + cross-object throw/catch),
//! - Live Node v24 / V8 execution of `Invoke` + `LandingPad` + `Resume` (`throw_ref`),
//!   nested invokes inside cleanup, shadow-stack `$sp` restoration across unwinds,
//!   indirect invokes, and fail-closed checks when `-exception-handling`.

use std::path::{Path, PathBuf};
use std::process::Command;

use wz_ir::{
    CallingConv, CpuFeatures, DataSection, EhClause, ICmpPred, ModuleBuilder, Opcode, Signature,
    TargetSpec, TypeId, WasmFeatures, verify_module,
};
use wz_target::OptLevel;
use wz_wasm::encode::{
    CatchClause, EhOp, EncodedFunction, R_WASM_TAG_INDEX_LEB, SEC_CODE, SEC_CUSTOM, SEC_FUNCTION,
    SEC_IMPORT, SEC_TAG, SYMTAB_EVENT, ValType, WASM_MAGIC_VERSION, WASM_SYM_UNDEFINED,
    WASM_SYMBOL_TABLE, WasmBlockType, WasmFuncType, WasmObjectBuilder, WasmOp, WasmSymbol,
    WasmTagImport,
};
use wz_wasm::leb128::read_uleb128_u32;
use wz_wasm::{WasmError, compile_module};

fn eh_target() -> TargetSpec {
    TargetSpec::parse("wasm32-unknown-unknown")
        .unwrap()
        .with_features(CpuFeatures::Wasm32(WasmFeatures {
            exception_handling: true,
            ..WasmFeatures::baseline()
        }))
        .unwrap()
}

fn baseline_target() -> TargetSpec {
    TargetSpec::parse("wasm32-unknown-unknown").unwrap()
}

fn discover_rust_lld() -> PathBuf {
    if let Ok(out) = Command::new("rustc").args(["--print", "sysroot"]).output()
        && out.status.success()
    {
        let sysroot = String::from_utf8_lossy(&out.stdout).trim().to_owned();
        if let Some(found) = find_rust_lld_in_sysroot(Path::new(&sysroot)) {
            return found;
        }
    }
    if let Some(home) = std::env::var_os("HOME") {
        let toolchains = PathBuf::from(home).join(".rustup").join("toolchains");
        if let Ok(entries) = std::fs::read_dir(&toolchains) {
            let mut dirs: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
            dirs.sort();
            for tc in dirs.into_iter().rev() {
                if let Some(found) = find_rust_lld_in_sysroot(&tc) {
                    return found;
                }
            }
        }
    }
    panic!("rust-lld not found; required for live Wasm EH E2E tests");
}

fn find_rust_lld_in_sysroot(sysroot: &Path) -> Option<PathBuf> {
    let lib_dir = sysroot.join("lib").join("rustlib");
    let entries = std::fs::read_dir(&lib_dir).ok()?;
    for entry in entries.flatten() {
        let candidate = entry.path().join("bin").join("rust-lld");
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

fn discover_node() -> PathBuf {
    if let Ok(out) = Command::new("node").arg("--version").output()
        && out.status.success()
    {
        return PathBuf::from("node");
    }
    if let Some(home) = std::env::var_os("HOME") {
        let nvm_dir = PathBuf::from(home).join(".nvm").join("versions").join("node");
        if let Ok(entries) = std::fs::read_dir(&nvm_dir) {
            let mut dirs: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
            dirs.sort();
            for ver in dirs.into_iter().rev() {
                let candidate = ver.join("bin").join("node");
                if candidate.is_file() {
                    return candidate;
                }
            }
        }
    }
    panic!("node not found; required for live Wasm EH E2E tests");
}

fn parse_wasm_sections(bytes: &[u8]) -> Vec<(u8, Option<String>, &[u8])> {
    assert!(bytes.len() >= 8);
    assert_eq!(&bytes[0..8], &WASM_MAGIC_VERSION);
    let mut pos = 8;
    let mut out = Vec::new();
    while pos < bytes.len() {
        let id = bytes[pos];
        pos += 1;
        let len = read_uleb128_u32(bytes, &mut pos).expect("section length") as usize;
        let payload = &bytes[pos..pos + len];
        pos += len;
        if id == SEC_CUSTOM {
            let mut cpos = 0;
            let nlen = read_uleb128_u32(payload, &mut cpos).expect("custom name len") as usize;
            let name = std::str::from_utf8(&payload[cpos..cpos + nlen])
                .expect("utf8 custom name")
                .to_owned();
            out.push((id, Some(name), &payload[cpos + nlen..]));
        } else {
            out.push((id, None, payload));
        }
    }
    assert_eq!(pos, bytes.len());
    out
}

fn link_and_run_objects(
    rust_lld: &Path,
    node: &Path,
    objs: &[(&str, &[u8])],
    tag: &str,
    js_driver: &str,
) -> String {
    let dir = std::env::temp_dir().join(format!("wz_wasm_eh_{}_{}", std::process::id(), tag));
    let _ = std::fs::create_dir_all(&dir);
    let wasm_path = dir.join("linked.wasm");

    let mut cmd = Command::new(rust_lld);
    cmd.args(["-flavor", "wasm", "--no-entry", "--export-all", "-o"])
        .arg(&wasm_path);
    for (name, bytes) in objs {
        let p = dir.join(name);
        std::fs::write(&p, bytes).expect("write .o");
        cmd.arg(&p);
    }

    let link_out = cmd.output().expect("invoke rust-lld");
    assert!(
        link_out.status.success(),
        "rust-lld failed for {tag}:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&link_out.stdout),
        String::from_utf8_lossy(&link_out.stderr)
    );

    let run_out = Command::new(node)
        .arg("-e")
        .arg(js_driver)
        .arg(&wasm_path)
        .output()
        .expect("invoke node");
    let _ = std::fs::remove_dir_all(&dir);
    assert!(
        run_out.status.success(),
        "node failed for {tag}:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&run_out.stdout),
        String::from_utf8_lossy(&run_out.stderr)
    );
    String::from_utf8_lossy(&run_out.stdout).trim().to_owned()
}

// ===========================================================================
// 1. Throw + Catch via `try_table (catch_ref __cpp_exception ...)` in Node/V8
// ===========================================================================

#[test]
fn e2e_wasm_eh_throw_and_catch_try_table_in_node() {
    let rust_lld = discover_rust_lld();
    let node = discover_node();

    let mut mb = ModuleBuilder::new(eh_target());
    let throw_fn = mb.declare_extern(
        "__wz_wasm_throw",
        Signature::new(vec![TypeId::I32, TypeId::PTR], vec![], CallingConv::Wasm),
    );
    let personality = mb.declare_extern(
        "rust_eh_personality",
        Signature::new(vec![], vec![TypeId::I32], CallingConv::Wasm),
    );

    // callee(should_throw: i32, payload: i32) -> i32
    let callee_id = mb.declare_function(
        "callee",
        vec![TypeId::I32, TypeId::I32],
        vec![TypeId::I32],
        CallingConv::Wasm,
    );
    {
        let mut fb = mb.build_function(callee_id);
        let entry = fb.create_block();
        let throw_bb = fb.create_block();
        let ok_bb = fb.create_block();
        fb.switch_to_block(entry);
        let should_throw = fb.param(0);
        let payload = fb.param(1);
        let zero = fb.const_int(TypeId::I32, 0);
        let cond = fb.icmp(ICmpPred::Ne, should_throw, zero);
        fb.branch(cond, throw_bb, ok_bb);

        fb.switch_to_block(throw_bb);
        let ptr = fb.cast(Opcode::IntToPtr, payload, TypeId::PTR);
        fb.call(throw_fn, &[zero, ptr], TypeId::VOID, None, None);
        fb.unreachable();

        fb.switch_to_block(ok_bb);
        let two = fb.const_int(TypeId::I32, 2);
        let one = fb.const_int(TypeId::I32, 1);
        let doubled = fb.mul(payload, two);
        let res = fb.add(doubled, one);
        fb.ret(&[res]);
        fb.finish();
    }

    // caller(should_throw: i32, payload: i32) -> i32
    let caller_id = mb.declare_function(
        "caller",
        vec![TypeId::I32, TypeId::I32],
        vec![TypeId::I32],
        CallingConv::Wasm,
    );
    {
        let mut fb = mb.build_function(caller_id);
        let entry = fb.create_block();
        let normal_bb = fb.create_block();
        let unwind_bb = fb.create_block();
        let join_bb = fb.create_block();
        fb.switch_to_block(entry);
        let should_throw = fb.param(0);
        let payload = fb.param(1);
        let (_, invoke_res) = fb.invoke(
            callee_id,
            &[should_throw, payload],
            TypeId::I32,
            normal_bb,
            unwind_bb,
            None,
            None,
        );
        let invoke_val = invoke_res.expect("i32 invoke return");

        fb.switch_to_block(normal_bb);
        fb.jump(join_bb);

        fb.switch_to_block(unwind_bb);
        let lp_ty = TypeId::pair(TypeId::PTR, TypeId::I32).unwrap();
        let (_, lp) = fb.landingpad(lp_ty, personality, false, vec![EhClause::CatchAll]);
        let exn_ptr = fb.extract_result(lp, 0);
        let sel = fb.extract_result(lp, 1);
        let exn_i32 = fb.cast(Opcode::PtrToInt, exn_ptr, TypeId::I32);
        let k1000 = fb.const_int(TypeId::I32, 1000);
        let sel_scaled = fb.mul(sel, k1000);
        let recovered = fb.add(exn_i32, sel_scaled);
        fb.jump(join_bb);

        fb.switch_to_block(join_bb);
        let (_, final_val) = fb.phi(TypeId::I32, &[(normal_bb, invoke_val), (unwind_bb, recovered)]);
        fb.ret(&[final_val]);
        fb.finish();
    }

    let module = mb.finish();
    verify_module(&module).expect("throw/catch EH IR valid");

    let js = r#"
const fs = require('fs');
const bytes = fs.readFileSync(process.argv[1]);
(async () => {
  const { instance } = await WebAssembly.instantiate(bytes);
  const e = instance.exports;
  console.log(`${e.caller(0, 20)},${e.caller(1, 0x1234)},${e.caller(0, 100)},${e.caller(1, 77)}`);
})().catch(err => { console.error(err); process.exit(1); });
"#;

    for (tag, opt) in [
        ("throw_catch_o0", OptLevel::None),
        ("throw_catch_o2", OptLevel::Default),
        ("throw_catch_oz", OptLevel::MinSize),
    ] {
        let obj = compile_module(&module, false, opt).expect("compile throw/catch module");

        // Verify binary section ordering, Tag section (13), SYMTAB_EVENT (4), R_WASM_TAG_INDEX_LEB (10),
        // `+exception-handling` target feature, and ZERO `__wz_wasm_throw` imports.
        let secs = parse_wasm_sections(&obj);
        let func_pos = secs.iter().position(|s| s.0 == SEC_FUNCTION).unwrap();
        let tag_pos = secs.iter().position(|s| s.0 == SEC_TAG).expect("SEC_TAG(13)");
        let code_pos = secs.iter().position(|s| s.0 == SEC_CODE).unwrap();
        assert!(
            func_pos < tag_pos && tag_pos < code_pos,
            "SEC_TAG(13) must sit between Function(3) and Code(10)"
        );

        let import_sec = secs.iter().find(|s| s.0 == SEC_IMPORT).unwrap().2;
        assert!(
            !import_sec
                .windows(b"__wz_wasm_throw".len())
                .any(|w| w == b"__wz_wasm_throw"),
            "__wz_wasm_throw must NOT be imported as an external function"
        );

        let tf_sec = secs
            .iter()
            .find(|s| s.1.as_deref() == Some("target_features"))
            .expect("target_features section")
            .2;
        assert!(
            tf_sec
                .windows(b"exception-handling".len())
                .any(|w| w == b"exception-handling"),
            "target_features must include +exception-handling"
        );

        // Verify reloc.CODE contains R_WASM_TAG_INDEX_LEB (10).
        let reloc_code = secs
            .iter()
            .find(|s| s.1.as_deref() == Some("reloc.CODE"))
            .expect("reloc.CODE section")
            .2;
        let mut rp = 0;
        let _sec_idx = read_uleb128_u32(reloc_code, &mut rp).unwrap();
        let rcount = read_uleb128_u32(reloc_code, &mut rp).unwrap();
        let mut saw_tag_reloc = false;
        for _ in 0..rcount {
            let rtype = reloc_code[rp];
            rp += 1;
            let _off = read_uleb128_u32(reloc_code, &mut rp).unwrap();
            let _idx = read_uleb128_u32(reloc_code, &mut rp).unwrap();
            if rtype == R_WASM_TAG_INDEX_LEB {
                saw_tag_reloc = true;
            }
        }
        assert!(saw_tag_reloc, "expected R_WASM_TAG_INDEX_LEB(10) in reloc.CODE");

        // Verify linking symbol table contains SYMTAB_EVENT (4) named "__cpp_exception".
        let linking = secs
            .iter()
            .find(|s| s.1.as_deref() == Some("linking"))
            .expect("linking section")
            .2;
        let mut lp = 0;
        assert_eq!(read_uleb128_u32(linking, &mut lp).unwrap(), 2);
        let mut saw_cpp_event = false;
        while lp < linking.len() {
            let sub_id = linking[lp];
            lp += 1;
            let sub_len = read_uleb128_u32(linking, &mut lp).unwrap() as usize;
            let sub = &linking[lp..lp + sub_len];
            lp += sub_len;
            if sub_id == WASM_SYMBOL_TABLE {
                let mut sp = 0;
                let scount = read_uleb128_u32(sub, &mut sp).unwrap();
                for _ in 0..scount {
                    let kind = sub[sp];
                    sp += 1;
                    let flags = read_uleb128_u32(sub, &mut sp).unwrap();
                    let _idx = read_uleb128_u32(sub, &mut sp).unwrap();
                    let mut name = String::new();
                    if (flags & WASM_SYM_UNDEFINED) == 0 || (flags & 0x40) != 0 {
                        let nlen = read_uleb128_u32(sub, &mut sp).unwrap() as usize;
                        name = String::from_utf8(sub[sp..sp + nlen].to_vec()).unwrap();
                        sp += nlen;
                    }
                    if kind == SYMTAB_EVENT && name == "__cpp_exception" {
                        saw_cpp_event = true;
                    }
                }
            }
        }
        assert!(saw_cpp_event, "expected SYMTAB_EVENT(4) __cpp_exception");

        let out = link_and_run_objects(&rust_lld, &node, &[("mod.o", &obj)], tag, js);
        let expected = format!("{},{},{},{}", 41, 0x1234 + 1000, 201, 77 + 1000);
        assert_eq!(out, expected, "Node V8 output mismatch for {tag}");
    }
}

// ===========================================================================
// 2. Cleanup + Nested Inner Catch + `Resume` (`throw_ref`) + Shadow SP Restore
// ===========================================================================

#[test]
fn e2e_wasm_eh_cleanup_and_rethrow_throw_ref_in_node() {
    let rust_lld = discover_rust_lld();
    let node = discover_node();

    let mut mb = ModuleBuilder::new(eh_target());
    let cleanup_counter = mb.add_data(
        "cleanup_counter",
        4,
        DataSection::Data,
        0u32.to_le_bytes().to_vec(),
    );
    let throw_fn = mb.declare_extern(
        "__wz_wasm_throw",
        Signature::new(vec![TypeId::I32, TypeId::PTR], vec![], CallingConv::Wasm),
    );
    let personality = mb.declare_extern(
        "rust_eh_personality",
        Signature::new(vec![], vec![TypeId::I32], CallingConv::Wasm),
    );

    // leaf(should_throw, payload) -> i32 (allocates a 32-byte shadow stack slot to test SP restore!)
    let leaf_id = mb.declare_function(
        "leaf",
        vec![TypeId::I32, TypeId::I32],
        vec![TypeId::I32],
        CallingConv::Wasm,
    );
    {
        let mut fb = mb.build_function(leaf_id);
        let entry = fb.create_block();
        let throw_bb = fb.create_block();
        let ok_bb = fb.create_block();
        fb.switch_to_block(entry);
        let should_throw = fb.param(0);
        let payload = fb.param(1);
        let slot = fb.create_slot(32, 8);
        let sp = fb.addr_of_slot(slot);
        fb.store(sp, payload, 4);
        let loaded = fb.load(sp, TypeId::I32, 4);
        let zero = fb.const_int(TypeId::I32, 0);
        let cond = fb.icmp(ICmpPred::Ne, should_throw, zero);
        fb.branch(cond, throw_bb, ok_bb);

        fb.switch_to_block(throw_bb);
        let ptr = fb.cast(Opcode::IntToPtr, loaded, TypeId::PTR);
        fb.call(throw_fn, &[zero, ptr], TypeId::VOID, None, None);
        fb.unreachable();

        fb.switch_to_block(ok_bb);
        let seven = fb.const_int(TypeId::I32, 7);
        let res = fb.add(loaded, seven);
        fb.ret(&[res]);
        fb.finish();
    }

    // inner_drop_that_throws() -> i32 (always throws a DIFFERENT payload 0xDEAD to verify
    // outer LandingPad's `exnref` is preserved across nested catches!)
    let inner_drop_id = mb.declare_function(
        "inner_drop_that_throws",
        vec![],
        vec![TypeId::I32],
        CallingConv::Wasm,
    );
    {
        let mut fb = mb.build_function(inner_drop_id);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        let zero = fb.const_int(TypeId::I32, 0);
        let dead = fb.const_int(TypeId::I32, 0xDEAD);
        let ptr = fb.cast(Opcode::IntToPtr, dead, TypeId::PTR);
        fb.call(throw_fn, &[zero, ptr], TypeId::VOID, None, None);
        fb.unreachable();
        fb.finish();
    }

    // middle(should_throw, payload) -> i32:
    //   invokes `leaf`; on unwind:
    //     1. runs cleanup (`*cleanup_counter += 1`, plus `+100` if selector == 0),
    //     2. invokes `inner_drop_that_throws()` and catches+swallows its 0xDEAD exception,
    //     3. executes `Opcode::Resume(outer_exn0)` (`throw_ref`!) to rethrow ORIGINAL payload!
    let middle_id = mb.declare_function(
        "middle",
        vec![TypeId::I32, TypeId::I32],
        vec![TypeId::I32],
        CallingConv::Wasm,
    );
    {
        let mut fb = mb.build_function(middle_id);
        let entry = fb.create_block();
        let normal_bb = fb.create_block();
        let cleanup_bb = fb.create_block();
        let inner_ok_bb = fb.create_block();
        let inner_catch_bb = fb.create_block();
        let resume_bb = fb.create_block();

        fb.switch_to_block(entry);
        let should_throw = fb.param(0);
        let payload = fb.param(1);
        let slot = fb.create_slot(16, 4);
        let slot_ptr = fb.addr_of_slot(slot);
        fb.store(slot_ptr, payload, 4);
        let (_, leaf_res) = fb.invoke(
            leaf_id,
            &[should_throw, payload],
            TypeId::I32,
            normal_bb,
            cleanup_bb,
            None,
            None,
        );
        let leaf_val = leaf_res.unwrap();

        fb.switch_to_block(normal_bb);
        let ten = fb.const_int(TypeId::I32, 10);
        let sum = fb.add(leaf_val, ten);
        fb.ret(&[sum]);

        fb.switch_to_block(cleanup_bb);
        let lp_ty = TypeId::pair(TypeId::PTR, TypeId::I32).unwrap();
        let (_, outer_lp) = fb.landingpad(lp_ty, personality, true, Vec::new());
        let outer_exn0 = fb.extract_result(outer_lp, 0);
        let outer_sel = fb.extract_result(outer_lp, 1);
        let cptr = fb.addr_of_data(cleanup_counter);
        let old = fb.load(cptr, TypeId::I32, 4);
        let one = fb.const_int(TypeId::I32, 1);
        let hundred = fb.const_int(TypeId::I32, 100);
        let zero = fb.const_int(TypeId::I32, 0);
        let is_cleanup_sel = fb.icmp(ICmpPred::Eq, outer_sel, zero);
        let bonus = fb.select(is_cleanup_sel, hundred, zero);
        let inc1 = fb.add(old, one);
        let inc2 = fb.add(inc1, bonus);
        fb.store(cptr, inc2, 4);
        // Nested invoke inside cleanup that throws 0xDEAD and gets caught!
        let _ = fb.invoke(
            inner_drop_id,
            &[],
            TypeId::I32,
            inner_ok_bb,
            inner_catch_bb,
            None,
            None,
        );

        fb.switch_to_block(inner_ok_bb);
        fb.jump(resume_bb);

        fb.switch_to_block(inner_catch_bb);
        let (_, _inner_lp) = fb.landingpad(lp_ty, personality, false, vec![EhClause::CatchAll]);
        fb.jump(resume_bb);

        fb.switch_to_block(resume_bb);
        // Rethrow outer exception via `ExtractResult(outer_lp, 0)` (exactly like `wz-mir`!)
        fb.resume(outer_exn0);
        fb.finish();
    }

    // outer(should_throw, payload) -> i32
    let outer_id = mb.declare_function(
        "outer",
        vec![TypeId::I32, TypeId::I32],
        vec![TypeId::I32],
        CallingConv::Wasm,
    );
    {
        let mut fb = mb.build_function(outer_id);
        let entry = fb.create_block();
        let normal_bb = fb.create_block();
        let catch_bb = fb.create_block();
        fb.switch_to_block(entry);
        let should_throw = fb.param(0);
        let payload = fb.param(1);
        let (_, mid_res) = fb.invoke(
            middle_id,
            &[should_throw, payload],
            TypeId::I32,
            normal_bb,
            catch_bb,
            None,
            None,
        );
        let mid_val = mid_res.unwrap();

        fb.switch_to_block(normal_bb);
        fb.ret(&[mid_val]);

        fb.switch_to_block(catch_bb);
        let lp_ty = TypeId::pair(TypeId::PTR, TypeId::I32).unwrap();
        let (_, lp) = fb.landingpad(lp_ty, personality, false, vec![EhClause::CatchAll]);
        let exn_ptr = fb.extract_result(lp, 0);
        let exn_i32 = fb.cast(Opcode::PtrToInt, exn_ptr, TypeId::I32);
        fb.ret(&[exn_i32]);
        fb.finish();
    }

    // get_cleanup_counter() -> i32
    let get_cnt_id = mb.declare_function(
        "get_cleanup_counter",
        vec![],
        vec![TypeId::I32],
        CallingConv::Wasm,
    );
    {
        let mut fb = mb.build_function(get_cnt_id);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        let p = fb.addr_of_data(cleanup_counter);
        let v = fb.load(p, TypeId::I32, 4);
        fb.ret(&[v]);
        fb.finish();
    }

    let module = mb.finish();
    verify_module(&module).expect("cleanup/rethrow EH IR valid");

    let js = r#"
const fs = require('fs');
const bytes = fs.readFileSync(process.argv[1]);
(async () => {
  const { instance } = await WebAssembly.instantiate(bytes);
  const e = instance.exports;
  const r0 = e.outer(0, 5);
  const c0 = e.get_cleanup_counter();
  const r1 = e.outer(1, 0x4242);
  const c1 = e.get_cleanup_counter();
  // Stress 500 repeated throws to verify shadow __stack_pointer never leaks/overflows!
  let last = 0;
  for (let i = 0; i < 500; i++) {
    last = e.outer(1, 0x1000 + i);
  }
  const c2 = e.get_cleanup_counter();
  console.log(`${r0},${c0},${r1},${c1},${last},${c2}`);
})().catch(err => { console.error(err); process.exit(1); });
"#;

    for (tag, opt) in [
        ("rethrow_o0", OptLevel::None),
        ("rethrow_o2", OptLevel::Default),
        ("rethrow_oz", OptLevel::MinSize),
    ] {
        let obj = compile_module(&module, false, opt).expect("compile cleanup/rethrow module");
        let out = link_and_run_objects(&rust_lld, &node, &[("mod.o", &obj)], tag, js);
        let expected = format!(
            "{},{},{},{},{},{}",
            22,
            0,
            0x4242,
            101,
            0x1000 + 499,
            101 * 501
        );
        assert_eq!(out, expected, "Node V8 cleanup/rethrow mismatch at {tag}");
    }
}

// ===========================================================================
// 3. Fail-Closed Without `+exception-handling` (and on non-zero throw tag)
// ===========================================================================

#[test]
fn e2e_wasm_eh_fail_closed_without_feature() {
    // Case A: Invoke + LandingPad without `+exception-handling`.
    {
        let mut mb = ModuleBuilder::new(baseline_target());
        let personality = mb.declare_extern(
            "rust_eh_personality",
            Signature::new(vec![], vec![TypeId::I32], CallingConv::Wasm),
        );
        let callee = mb.declare_extern(
            "may_throw",
            Signature::new(vec![], vec![], CallingConv::Wasm),
        );
        let f = mb.declare_function("f_invoke", vec![], vec![TypeId::I32], CallingConv::Wasm);
        {
            let mut fb = mb.build_function(f);
            let entry = fb.create_block();
            let norm = fb.create_block();
            let uw = fb.create_block();
            fb.switch_to_block(entry);
            fb.invoke(callee, &[], TypeId::VOID, norm, uw, None, None);
            fb.switch_to_block(norm);
            let c0 = fb.const_int(TypeId::I32, 0);
            fb.ret(&[c0]);
            fb.switch_to_block(uw);
            let lp_ty = TypeId::pair(TypeId::PTR, TypeId::I32).unwrap();
            let (_, lp) = fb.landingpad(lp_ty, personality, true, Vec::new());
            fb.resume(lp);
            fb.finish();
        }
        let m = mb.finish();
        verify_module(&m).expect("valid IR");
        let err = compile_module(&m, false, OptLevel::Default).unwrap_err();
        assert!(
            matches!(err, WasmError::Unsupported(_)),
            "expected Unsupported without +exception-handling, got {err:?}"
        );
    }

    // Case B: Direct `__wz_wasm_throw` without `+exception-handling`.
    {
        let mut mb = ModuleBuilder::new(baseline_target());
        let throw_fn = mb.declare_extern(
            "__wz_wasm_throw",
            Signature::new(vec![TypeId::I32, TypeId::PTR], vec![], CallingConv::Wasm),
        );
        let f = mb.declare_function("f_throw", vec![TypeId::PTR], vec![], CallingConv::Wasm);
        {
            let mut fb = mb.build_function(f);
            let entry = fb.create_block();
            fb.switch_to_block(entry);
            let p = fb.param(0);
            let zero = fb.const_int(TypeId::I32, 0);
            fb.call(throw_fn, &[zero, p], TypeId::VOID, None, None);
            fb.unreachable();
            fb.finish();
        }
        let m = mb.finish();
        verify_module(&m).expect("valid IR");
        let err = compile_module(&m, false, OptLevel::Default).unwrap_err();
        assert!(
            matches!(err, WasmError::Unsupported(_)),
            "expected Unsupported for __wz_wasm_throw without +exception-handling, got {err:?}"
        );
    }

    // Case C: Unsupported non-zero tag (tag = 1) fails closed even WITH `+exception-handling`.
    {
        let mut mb = ModuleBuilder::new(eh_target());
        let throw_fn = mb.declare_extern(
            "__wz_wasm_throw",
            Signature::new(vec![TypeId::I32, TypeId::PTR], vec![], CallingConv::Wasm),
        );
        let f = mb.declare_function("f_bad_tag", vec![TypeId::PTR], vec![], CallingConv::Wasm);
        {
            let mut fb = mb.build_function(f);
            let entry = fb.create_block();
            fb.switch_to_block(entry);
            let p = fb.param(0);
            let one = fb.const_int(TypeId::I32, 1);
            fb.call(throw_fn, &[one, p], TypeId::VOID, None, None);
            fb.unreachable();
            fb.finish();
        }
        let m = mb.finish();
        verify_module(&m).expect("valid IR");
        let err = compile_module(&m, false, OptLevel::Default).unwrap_err();
        assert!(
            matches!(err, WasmError::Unsupported(_)),
            "expected Unsupported for tag != 0, got {err:?}"
        );
    }
}

// ===========================================================================
// 4. Multi-Object `rust-lld` Linking: Weak Defined Tags + Imported Tag + Cross-Obj Throw
// ===========================================================================

#[test]
fn e2e_wasm_eh_multi_object_rust_lld_defined_and_imported_tags_in_node() {
    let rust_lld = discover_rust_lld();
    let node = discover_node();

    // Object A: defines `throw_from_a(payload: i32) -> i32` (weak `__cpp_exception` tag).
    let mut mb_a = ModuleBuilder::new(eh_target());
    let throw_a = mb_a.declare_extern(
        "__wz_wasm_throw",
        Signature::new(vec![TypeId::I32, TypeId::PTR], vec![], CallingConv::Wasm),
    );
    let f_a = mb_a.declare_function(
        "throw_from_a",
        vec![TypeId::I32],
        vec![TypeId::I32],
        CallingConv::Wasm,
    );
    {
        let mut fb = mb_a.build_function(f_a);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        let payload = fb.param(0);
        let zero = fb.const_int(TypeId::I32, 0);
        let ptr = fb.cast(Opcode::IntToPtr, payload, TypeId::PTR);
        fb.call(throw_a, &[zero, ptr], TypeId::VOID, None, None);
        fb.unreachable();
        fb.finish();
    }
    let obj_a = compile_module(&mb_a.finish(), false, OptLevel::Default).expect("compile obj A");

    // Object B: invokes extern `throw_from_a` and catches `__cpp_exception` (weak defined tag).
    let mut mb_b = ModuleBuilder::new(eh_target());
    let ext_throw_a = mb_b.declare_extern(
        "throw_from_a",
        Signature::new(vec![TypeId::I32], vec![TypeId::I32], CallingConv::Wasm),
    );
    let pers_b = mb_b.declare_extern(
        "rust_eh_personality",
        Signature::new(vec![], vec![TypeId::I32], CallingConv::Wasm),
    );
    let f_b = mb_b.declare_function(
        "catch_in_b",
        vec![TypeId::I32],
        vec![TypeId::I32],
        CallingConv::Wasm,
    );
    {
        let mut fb = mb_b.build_function(f_b);
        let entry = fb.create_block();
        let norm = fb.create_block();
        let uw = fb.create_block();
        fb.switch_to_block(entry);
        let p = fb.param(0);
        let (_, r) = fb.invoke(ext_throw_a, &[p], TypeId::I32, norm, uw, None, None);
        let rv = r.unwrap();
        fb.switch_to_block(norm);
        fb.ret(&[rv]);
        fb.switch_to_block(uw);
        let lp_ty = TypeId::pair(TypeId::PTR, TypeId::I32).unwrap();
        let (_, lp) = fb.landingpad(lp_ty, pers_b, false, vec![EhClause::CatchAll]);
        let exn_ptr = fb.extract_result(lp, 0);
        let exn_i32 = fb.cast(Opcode::PtrToInt, exn_ptr, TypeId::I32);
        let ten = fb.const_int(TypeId::I32, 10);
        let out = fb.add(exn_i32, ten);
        fb.ret(&[out]);
        fb.finish();
    }
    let obj_b = compile_module(&mb_b.finish(), false, OptLevel::Default).expect("compile obj B");

    // Object C: uses `WasmObjectBuilder` with an IMPORTED tag (`ImportKind::Tag = 0x04`) +
    // `try_table (catch __cpp_exception 0)` + `throw` to verify imported tag linking!
    let mut b_c = WasmObjectBuilder::new(WasmFeatures {
        exception_handling: true,
        ..WasmFeatures::baseline()
    });
    let tag_ty = b_c.intern_type(WasmFuncType {
        params: vec![ValType::I32],
        results: Vec::new(),
    });
    let fn_ty = b_c.intern_type(WasmFuncType {
        params: vec![ValType::I32],
        results: vec![ValType::I32],
    });
    b_c.tag_imports.push(WasmTagImport {
        module: "env".to_owned(),
        name: "__cpp_exception".to_owned(),
        type_idx: tag_ty,
    });
    let fn_sym = b_c.symbols.len() as u32;
    b_c.symbols.push(WasmSymbol::Function {
        flags: 0,
        func_idx: 0,
        name: Some("imported_tag_catch".to_owned()),
    });
    let _ = fn_sym;
    let tag_sym = b_c.symbols.len() as u32;
    b_c.symbols.push(WasmSymbol::Event {
        flags: WASM_SYM_UNDEFINED,
        event_idx: 0,
        name: None,
    });
    b_c.defined_funcs.push(EncodedFunction {
        type_idx: fn_ty,
        locals: Vec::new(),
        ops: vec![
            WasmOp::BlockTyped(WasmBlockType::Val(ValType::I32)),
            WasmOp::Eh(EhOp::TryTable {
                block_type: WasmBlockType::Empty,
                clauses: vec![CatchClause::Catch {
                    tag_idx: 0,
                    tag_sym_idx: tag_sym,
                    label: 0,
                }],
            }),
            WasmOp::LocalGet(0),
            WasmOp::Eh(EhOp::Throw {
                tag_idx: 0,
                tag_sym_idx: tag_sym,
            }),
            WasmOp::End,
            WasmOp::Unreachable,
            WasmOp::End,
            WasmOp::I32Const(5),
            WasmOp::I32Add,
        ],
    });
    let obj_c = b_c.finish();

    let js = r#"
const fs = require('fs');
const bytes = fs.readFileSync(process.argv[1]);
(async () => {
  const { instance } = await WebAssembly.instantiate(bytes);
  const e = instance.exports;
  console.log(`${e.catch_in_b(0x4567)},${e.imported_tag_catch(37)}`);
})().catch(err => { console.error(err); process.exit(1); });
"#;

    let out = link_and_run_objects(
        &rust_lld,
        &node,
        &[("a.o", &obj_a), ("b.o", &obj_b), ("c.o", &obj_c)],
        "multi_obj_tags",
        js,
    );
    assert_eq!(out, format!("{},{}", 0x4567 + 10, 42));
}

// ===========================================================================
// 5. Indirect `Invoke` Through Function Table + Loop-Enclosed `try_table`
// ===========================================================================

#[test]
fn e2e_wasm_eh_indirect_invoke_in_loop_in_node() {
    let rust_lld = discover_rust_lld();
    let node = discover_node();

    let mut mb = ModuleBuilder::new(eh_target());
    let throw_fn = mb.declare_extern(
        "__wz_wasm_throw",
        Signature::new(vec![TypeId::I32, TypeId::PTR], vec![], CallingConv::Wasm),
    );
    let pers = mb.declare_extern(
        "rust_eh_personality",
        Signature::new(vec![], vec![TypeId::I32], CallingConv::Wasm),
    );

    // step_fn(i: i32) -> i32: throws `(i * 100)` when `i == 3`, else returns `i * 2`.
    let step_id = mb.declare_function(
        "step_fn",
        vec![TypeId::I32],
        vec![TypeId::I32],
        CallingConv::Wasm,
    );
    {
        let mut fb = mb.build_function(step_id);
        let entry = fb.create_block();
        let throw_bb = fb.create_block();
        let ok_bb = fb.create_block();
        fb.switch_to_block(entry);
        let i = fb.param(0);
        let c3 = fb.const_int(TypeId::I32, 3);
        let cond = fb.icmp(ICmpPred::Eq, i, c3);
        fb.branch(cond, throw_bb, ok_bb);

        fb.switch_to_block(throw_bb);
        let zero = fb.const_int(TypeId::I32, 0);
        let c100 = fb.const_int(TypeId::I32, 100);
        let payload = fb.mul(i, c100);
        let ptr = fb.cast(Opcode::IntToPtr, payload, TypeId::PTR);
        fb.call(throw_fn, &[zero, ptr], TypeId::VOID, None, None);
        fb.unreachable();

        fb.switch_to_block(ok_bb);
        let two = fb.const_int(TypeId::I32, 2);
        let res = fb.mul(i, two);
        fb.ret(&[res]);
        fb.finish();
    }

    // sum_loop(n: i32) -> i32: loops i = 0..n, indirectly invoking `step_fn(i)`.
    // On throw, adds the caught payload to `acc` and continues looping!
    let loop_id = mb.declare_function(
        "sum_loop",
        vec![TypeId::I32],
        vec![TypeId::I32],
        CallingConv::Wasm,
    );
    {
        let mut fb = mb.build_function(loop_id);
        let entry = fb.create_block();
        let hdr = fb.create_block();
        let body = fb.create_block();
        let norm = fb.create_block();
        let uw = fb.create_block();
        let latch = fb.create_block();
        let exit = fb.create_block();

        fb.switch_to_block(entry);
        let n = fb.param(0);
        let zero = fb.const_int(TypeId::I32, 0);
        let fn_ptr = fb.addr_of_func(step_id);
        fb.jump(hdr);

        fb.switch_to_block(hdr);
        let (phi_i_inst, i_val) = fb.phi(TypeId::I32, &[(entry, zero)]);
        let (phi_acc_inst, acc_val) = fb.phi(TypeId::I32, &[(entry, zero)]);
        let cond = fb.icmp(ICmpPred::Slt, i_val, n);
        fb.branch(cond, body, exit);

        fb.switch_to_block(body);
        let sig = Signature::new(vec![TypeId::I32], vec![TypeId::I32], CallingConv::Wasm);
        let (_, r) = fb.indirect_invoke(fn_ptr, sig, &[i_val], norm, uw, None, None);
        let rv = r.unwrap();

        fb.switch_to_block(norm);
        fb.jump(latch);

        fb.switch_to_block(uw);
        let lp_ty = TypeId::pair(TypeId::PTR, TypeId::I32).unwrap();
        let (_, lp) = fb.landingpad(lp_ty, pers, false, vec![EhClause::CatchAll]);
        let exn_ptr = fb.extract_result(lp, 0);
        let exn_i32 = fb.cast(Opcode::PtrToInt, exn_ptr, TypeId::I32);
        fb.jump(latch);

        fb.switch_to_block(latch);
        let (_, delta) = fb.phi(TypeId::I32, &[(norm, rv), (uw, exn_i32)]);
        let next_acc = fb.add(acc_val, delta);
        let one = fb.const_int(TypeId::I32, 1);
        let next_i = fb.add(i_val, one);
        fb.add_phi_incoming(phi_i_inst, latch, next_i);
        fb.add_phi_incoming(phi_acc_inst, latch, next_acc);
        fb.jump(hdr);

        fb.switch_to_block(exit);
        fb.ret(&[acc_val]);
        fb.finish();
    }

    let module = mb.finish();
    verify_module(&module).expect("indirect invoke loop IR valid");

    // Expected for n = 5: i=0 (0) + i=1 (2) + i=2 (4) + i=3 (throws 300) + i=4 (8) = 314.
    let js = r#"
const fs = require('fs');
const bytes = fs.readFileSync(process.argv[1]);
(async () => {
  const { instance } = await WebAssembly.instantiate(bytes);
  console.log(`${instance.exports.sum_loop(5)},${instance.exports.sum_loop(3)}`);
})().catch(err => { console.error(err); process.exit(1); });
"#;

    let obj = compile_module(&module, false, OptLevel::Default).expect("compile indirect loop");
    let out = link_and_run_objects(&rust_lld, &node, &[("mod.o", &obj)], "indirect_loop", js);
    assert_eq!(out, "314,6");
}

// ===========================================================================
// 6. Cross-TU Framed Thrower -> Frameless Catcher Shadow-Stack SP Restoration
// ===========================================================================

#[test]
fn e2e_wasm_eh_cross_tu_frameless_catcher_restores_sp_in_node() {
    let rust_lld = discover_rust_lld();
    let node = discover_node();

    // Object A: framed `framed_throw_from_a` allocates a 4096-byte stack frame,
    // records its frame pointer in `last_sp_addr`, writes to the frame, and calls
    // `leaf_throw` (unwinding straight through `framed_throw_from_a` without
    // popping its 4096-byte frame!).
    let mut mb_a = ModuleBuilder::new(eh_target());
    let last_sp_addr = mb_a.add_data(
        "last_sp_addr",
        4,
        DataSection::Data,
        0u32.to_le_bytes().to_vec(),
    );
    let throw_a = mb_a.declare_extern(
        "__wz_wasm_throw",
        Signature::new(vec![TypeId::I32, TypeId::PTR], vec![], CallingConv::Wasm),
    );
    let leaf_throw = mb_a.declare_function(
        "leaf_throw",
        vec![TypeId::I32],
        vec![TypeId::I32],
        CallingConv::Wasm,
    );
    {
        let mut fb = mb_a.build_function(leaf_throw);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        let payload = fb.param(0);
        let zero = fb.const_int(TypeId::I32, 0);
        let ptr = fb.cast(Opcode::IntToPtr, payload, TypeId::PTR);
        fb.call(throw_a, &[zero, ptr], TypeId::VOID, None, None);
        fb.unreachable();
        fb.finish();
    }
    let framed_throw = mb_a.declare_function(
        "framed_throw_from_a",
        vec![TypeId::I32],
        vec![TypeId::I32],
        CallingConv::Wasm,
    );
    {
        let mut fb = mb_a.build_function(framed_throw);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        let payload = fb.param(0);
        let big_slot = fb.create_slot(4096, 16);
        let sp = fb.addr_of_slot(big_slot);
        let sp_i32 = fb.cast(Opcode::PtrToInt, sp, TypeId::I32);
        let last_ptr = fb.addr_of_data(last_sp_addr);
        fb.store(last_ptr, sp_i32, 4);
        fb.store(sp, payload, 4);
        let reloaded = fb.load(sp, TypeId::I32, 4);
        let r = fb.call(leaf_throw, &[reloaded], TypeId::I32, None, None);
        fb.ret(&[r.unwrap()]);
        fb.finish();
    }
    let get_last_sp = mb_a.declare_function(
        "get_last_sp_addr",
        vec![],
        vec![TypeId::I32],
        CallingConv::Wasm,
    );
    {
        let mut fb = mb_a.build_function(get_last_sp);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        let p = fb.addr_of_data(last_sp_addr);
        let v = fb.load(p, TypeId::I32, 4);
        fb.ret(&[v]);
        fb.finish();
    }
    let mod_a = mb_a.finish();
    verify_module(&mod_a).expect("framed thrower IR valid");
    let obj_a = compile_module(&mod_a, false, OptLevel::Default).expect("compile obj A");

    // Object B: strictly FRAMELESS module (zero stack slots, zero variadic calls)
    // containing only `catch_in_b` which invokes extern `framed_throw_from_a`.
    let mut mb_b = ModuleBuilder::new(eh_target());
    let ext_framed = mb_b.declare_extern(
        "framed_throw_from_a",
        Signature::new(vec![TypeId::I32], vec![TypeId::I32], CallingConv::Wasm),
    );
    let pers_b = mb_b.declare_extern(
        "rust_eh_personality",
        Signature::new(vec![], vec![TypeId::I32], CallingConv::Wasm),
    );
    let catch_b = mb_b.declare_function(
        "catch_in_b",
        vec![TypeId::I32],
        vec![TypeId::I32],
        CallingConv::Wasm,
    );
    {
        let mut fb = mb_b.build_function(catch_b);
        let entry = fb.create_block();
        let norm = fb.create_block();
        let uw = fb.create_block();
        fb.switch_to_block(entry);
        let p = fb.param(0);
        let (_, r) = fb.invoke(ext_framed, &[p], TypeId::I32, norm, uw, None, None);
        let rv = r.unwrap();
        fb.switch_to_block(norm);
        fb.ret(&[rv]);
        fb.switch_to_block(uw);
        let lp_ty = TypeId::pair(TypeId::PTR, TypeId::I32).unwrap();
        let (_, lp) = fb.landingpad(lp_ty, pers_b, false, vec![EhClause::CatchAll]);
        let exn_ptr = fb.extract_result(lp, 0);
        let exn_i32 = fb.cast(Opcode::PtrToInt, exn_ptr, TypeId::I32);
        fb.ret(&[exn_i32]);
        fb.finish();
    }
    let mod_b = mb_b.finish();
    verify_module(&mod_b).expect("frameless catcher IR valid");

    for (tag, opt) in [
        ("cross_tu_sp_o0", OptLevel::None),
        ("cross_tu_sp_o2", OptLevel::Default),
        ("cross_tu_sp_oz", OptLevel::MinSize),
    ] {
        let obj_b = compile_module(&mod_b, false, opt).expect("compile obj B");
        let secs_b = parse_wasm_sections(&obj_b);
        let import_sec_b = secs_b.iter().find(|s| s.0 == SEC_IMPORT).unwrap().2;
        assert!(
            import_sec_b
                .windows(b"__stack_pointer".len())
                .any(|w| w == b"__stack_pointer"),
            "frameless module with Invoke must import env.__stack_pointer ({tag})"
        );

        // 500 x 4096 bytes = 2 MiB > default 64 KiB Wasm stack; any SP leak would
        // trap with out-of-bounds memory access or change `sp0 !== sp500`!
        let js = r#"
const fs = require('fs');
const bytes = fs.readFileSync(process.argv[1]);
(async () => {
  const { instance } = await WebAssembly.instantiate(bytes);
  const e = instance.exports;
  const first = e.catch_in_b(0x2000);
  const sp0 = e.get_last_sp_addr();
  let last = 0;
  for (let i = 1; i <= 500; i++) {
    last = e.catch_in_b(0x2000 + i);
  }
  const sp500 = e.get_last_sp_addr();
  console.log(`${first},${last},${sp0 > 0 && sp0 === sp500}`);
})().catch(err => { console.error(err); process.exit(1); });
"#;

        let out = link_and_run_objects(
            &rust_lld,
            &node,
            &[("a.o", &obj_a), ("b.o", &obj_b)],
            tag,
            js,
        );
        assert_eq!(
            out,
            format!("{},{},true", 0x2000, 0x2000 + 500),
            "cross-TU SP restoration failed at {tag}"
        );
    }
}
