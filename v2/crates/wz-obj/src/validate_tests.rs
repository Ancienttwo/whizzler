use super::*;

fn ro_data(id: u32, name: &str, linkage: Linkage, verbatim_name: bool) -> DataObject {
    DataObject {
        symbol: SymbolDecl {
            id: ObjSymbolId(id),
            name: name.to_owned(),
            linkage,
            visibility: Visibility::Default,
            kind: SymbolKind::Data,
            weak_import: false,
            verbatim_name,
        },
        section: SectionKind::Rodata,
        bytes: vec![1, 2, 3, 4],
        zero_fill_len: 0,
        align: 4,
        relocs: Vec::new(),
        address_significant: false,
        comdat: None,
        section_override: None,
    }
}

#[test]
fn macho_private_name_rewrite_collision_rejected_and_user_alloc_preserved() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let opts = ObjectOptions::default();

    // 1. Local `__wz_rodata_0` rewrites to `l___wz_rodata_0` -> collides with verbatim `l___wz_rodata_0`.
    let mut m1 = ObjectModule::new(target);
    m1.data.push(ro_data(1, "__wz_rodata_0", Linkage::Local, false));
    m1.data.push(ro_data(2, "l___wz_rodata_0", Linkage::Global, true));
    let err1 = validate_module(&target, &m1, &opts).unwrap_err();
    assert!(
        matches!(err1, ObjectError::DuplicateSymbolName { ref name } if name == "l___wz_rodata_0"),
        "expected DuplicateSymbolName(l___wz_rodata_0), got {err1:?}"
    );

    // 2. Local `L_foo` normalizes to `l_foo` -> collides with local `l_foo`.
    let mut m2 = ObjectModule::new(target);
    m2.data.push(ro_data(1, "L_foo", Linkage::Local, false));
    m2.data.push(ro_data(2, "l_foo", Linkage::Local, false));
    let err2 = validate_module(&target, &m2, &opts).unwrap_err();
    assert!(
        matches!(err2, ObjectError::DuplicateSymbolName { ref name } if name == "l_foo"),
        "expected DuplicateSymbolName(l_foo), got {err2:?}"
    );

    // 3. User-defined static `alloc_count` (address_significant = true) is NOT rewritten
    //    to `l_alloc_count`, whereas `alloc42` and `alloc_deadbeef` ARE rewritten.
    let empty_reserved: FxHashSet<&str> = FxHashSet::default();
    let mut user_alloc = ro_data(1, "alloc_count", Linkage::Local, false);
    user_alloc.address_significant = true;
    assert_eq!(
        crate::macho::macho_emitted_name_key(
            &user_alloc.symbol,
            false,
            false,
            true,
            false,
            user_alloc.address_significant,
            &empty_reserved,
        ),
        (1, "alloc_count")
    );
    let mut comp_alloc1 = ro_data(2, "alloc42", Linkage::Local, false);
    comp_alloc1.address_significant = true;
    assert_eq!(
        crate::macho::macho_emitted_name_key(
            &comp_alloc1.symbol,
            false,
            false,
            true,
            false,
            comp_alloc1.address_significant,
            &empty_reserved,
        ),
        (2, "alloc42")
    );
    let mut comp_alloc2 = ro_data(3, "alloc_deadbeef", Linkage::Local, false);
    comp_alloc2.address_significant = true;
    assert_eq!(
        crate::macho::macho_emitted_name_key(
            &comp_alloc2.symbol,
            false,
            false,
            true,
            false,
            comp_alloc2.address_significant,
            &empty_reserved,
        ),
        (2, "alloc_deadbeef")
    );
}
