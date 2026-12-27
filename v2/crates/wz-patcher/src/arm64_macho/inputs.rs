//! Driver-only delta contract and shared object requirements.
use super::{
    ObjRelocTarget, ParsedObject, PatchError, PatchOutcome, parse_object_file, patch_inner, unwind,
};
use rustc_hash::FxHashSet;
use std::path::Path;

#[cfg(unix)]
impl super::TextSlot {
    pub(super) fn indexed(
        text_addr: u64,
        text_offset: u32,
        vmaddr: u64,
        slot_size: usize,
        indexed_unique: bool,
        file_len: usize,
    ) -> Option<Self> {
        let relative = usize::try_from(vmaddr.checked_sub(text_addr)?).ok()?;
        let fileoff = (text_offset as usize).checked_add(relative)?;
        (fileoff.checked_add(slot_size)? <= file_len).then_some(Self {
            vmaddr,
            fileoff,
            slot_size,
            indexed_unique,
        })
    }
}

/// Early rejection only. A successful parse still needs full verification
/// against the prepared executable at patch time.
pub fn has_driver_unwind_record(object: &Path, root: &str) -> bool {
    std::fs::read(object).is_ok_and(|bytes| unwind::Record::parse(&bytes, root).is_some())
}

/// Patch a private copy of a prepared executable with compiler-verified Whizzler
/// driver deltas. The roots must name **all** changed bodies and inline dependents.
/// General object callers do not have this guarantee and cannot reuse unwind data.
pub fn patch_driver_delta(
    binary_path: &Path,
    changed_objects: &[&Path],
    required_roots: &[&str],
    symidx_path: Option<&Path>,
    require_unwind: bool,
) -> Result<PatchOutcome, PatchError> {
    let root = match (changed_objects, required_roots, symidx_path) {
        ([_], [root], Some(_)) if !root.is_empty() => Some(*root),
        _ => None,
    };
    if require_unwind && root.is_none() {
        return Ok(PatchOutcome::Fallback(
            "unwind verification requires one prepared driver root".into(),
        ));
    }
    patch_inner(
        binary_path,
        changed_objects,
        required_roots,
        symidx_path,
        true,
        Some(Driver {
            root,
            require_unwind,
        }),
    )
}

pub(super) struct Driver<'a> {
    root: Option<&'a str>,
    require_unwind: bool,
}

fn indirect_rodata(object: &ParsedObject) -> bool {
    object
        .funcs
        .iter()
        .any(|f| f.uses_local_const_data && !f.uses_local_rodata)
        && object
            .const_data_sects
            .iter()
            .flat_map(|s| &s.relocs)
            .any(|r| matches!(r.target, ObjRelocTarget::LocalRodata { .. }))
}

impl Driver<'_> {
    fn parse(&self, bytes: &[u8]) -> Result<ParsedObject, String> {
        if !self.require_unwind {
            // Preserve ordinary dev patches (including new helpers). The existing
            // parser rejects any exception table. A table-only reference to
            // rodata is newly eligible, so require the in-place proof for it too.
            if let Ok(object) = parse_object_file(bytes, None)
                && !indirect_rodata(&object)
            {
                return Ok(object);
            }
        }
        let root = self
            .root
            .ok_or("unwind verification requires a unique prepared root")?;
        parse_object_file(bytes, Some(root))
    }
}

pub(super) fn read_objects(
    paths: &[&Path],
    driver: Option<Driver<'_>>,
) -> Result<Vec<ParsedObject>, String> {
    if paths.is_empty() {
        return Err("no changed object files".into());
    }
    paths
        .iter()
        .map(|path| {
            let bytes = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
            match &driver {
                Some(d) => d.parse(&bytes),
                None => parse_object_file(&bytes, None),
            }
            .map_err(|e| format!("{}: {e}", path.display()))
        })
        .collect()
}

/// Read-only bytes can be reached directly from instructions or indirectly
/// through a pointer table in __DATA,__const. Apply the same rule in both paths.
pub(super) fn required_data(
    objects: &[ParsedObject],
    placed: impl Iterator<Item = (usize, usize)>,
) -> (Vec<bool>, Vec<bool>) {
    let mut rodata = vec![false; objects.len()];
    let mut tables = vec![false; objects.len()];
    for (obj, func) in placed {
        let f = &objects[obj].funcs[func];
        rodata[obj] |= f.uses_local_rodata || f.uses_local_const_data;
        tables[obj] |= f.uses_local_const_data;
    }
    (rodata, tables)
}

pub(super) fn collect_needed_symbols<'a>(
    parsed_objs: &'a [ParsedObject],
    required_roots: &'a [&'a str],
    owned_alt: &'a [String],
) -> FxHashSet<&'a [u8]> {
    let mut set: FxHashSet<&'a [u8]> = FxHashSet::default();
    for obj in parsed_objs {
        if obj.unwind.as_ref().is_some_and(unwind::Record::has_cleanup) {
            set.insert(unwind::PERSONALITY.as_bytes());
        }
        for f in &obj.funcs {
            set.insert(f.name.as_bytes());
            for r in &f.relocs {
                match &r.target {
                    ObjRelocTarget::Symbol(s) | ObjRelocTarget::LocalText(s) => {
                        set.insert(s.as_bytes());
                    }
                    _ => {}
                }
            }
        }
        for csect in &obj.const_data_sects {
            for dr in &csect.relocs {
                match &dr.target {
                    ObjRelocTarget::Symbol(s) | ObjRelocTarget::LocalText(s) => {
                        set.insert(s.as_bytes());
                    }
                    _ => {}
                }
            }
        }
    }
    for &r in required_roots {
        if !r.is_empty() {
            set.insert(r.as_bytes());
            if let Some(stripped) = r.strip_prefix('_') {
                set.insert(stripped.as_bytes());
            }
        }
    }
    for alt in owned_alt {
        set.insert(alt.as_bytes());
    }
    set
}
