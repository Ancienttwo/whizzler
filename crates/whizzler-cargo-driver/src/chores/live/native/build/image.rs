//! dlopen runs image initializers even when the save is superseded before
//! activation. Check the linked product, including any selected registry
//! rlibs, before the image can become visible to the loader. This assumes
//! ordinary trusted Rust builds, not a sandbox for arbitrary binaries.

use object::{
    Object, ObjectSection, ObjectSymbol, SectionFlags, elf, macho,
    read::elf::{Dyn, ElfFile64},
};
use std::{fs, io, path::Path};

fn refused() -> io::Error {
    io::Error::other("native library has an unsupported load-time initializer")
}

pub(super) fn check(product: &Path) -> io::Result<()> {
    let bytes = fs::read(product)?;
    let image = object::File::parse(&*bytes).map_err(io::Error::other)?;
    match image {
        object::File::MachO64(file) => {
            for command in file.macho_load_commands().map_err(io::Error::other)? {
                if matches!(
                    command.map_err(io::Error::other)?.cmd(),
                    macho::LC_ROUTINES | macho::LC_ROUTINES_64
                ) {
                    return Err(refused());
                }
            }
            for section in file.sections() {
                let SectionFlags::MachO { flags } = section.flags() else {
                    return Err(refused());
                };
                // Newer Apple linkers fold __mod_init_func into __init_offsets.
                // Non-lazy Objective-C classes/categories also run +load here.
                if section.size() != 0
                    && (matches!(
                        flags & macho::SECTION_TYPE,
                        macho::S_MOD_INIT_FUNC_POINTERS | macho::S_INIT_FUNC_OFFSETS
                    ) || matches!(
                        section.name().map_err(io::Error::other)?,
                        "__mod_init_func"
                            | "__init_offsets"
                            | "__objc_nlclslist"
                            | "__objc_nlcatlist"
                    ))
                {
                    return Err(refused());
                }
            }
            Ok(())
        }
        object::File::Elf64(file) => linux(&file),
        _ => Err(io::Error::other("unsupported native image format")),
    }
}

// GNU crt objects supply _init and frame_dummy. Rust's std additionally
// initializes argv on glibc. Account for each word using the owning symbol,
// including zero-sized crt entries. A count alone could accept unrelated
// constructors on toolchains without one of the ordinary startup routines.
fn linux(file: &ElfFile64<'_>) -> io::Result<()> {
    let endian = file.endian();
    let (dynamic, _) = file
        .elf_section_table()
        .dynamic(endian, file.data())
        .map_err(io::Error::other)?
        .ok_or_else(refused)?;
    let (mut init, mut address, mut size) = (None, 0, 0);
    for entry in dynamic {
        let value = entry.d_val(endian);
        match entry.tag32(endian) {
            Some(elf::DT_INIT) => init = Some(value),
            Some(elf::DT_INIT_ARRAY) => address = value,
            Some(elf::DT_INIT_ARRAYSZ) => size = value,
            Some(elf::DT_PREINIT_ARRAY | elf::DT_PREINIT_ARRAYSZ) => return Err(refused()),
            _ => (),
        }
    }
    if !matches!(size, 0 | 8 | 16) {
        return Err(refused());
    }
    let mut entries = (0..size / 8)
        .map(|i| address.checked_add(i * 8).ok_or_else(refused))
        .collect::<io::Result<Vec<_>>>()?;
    for symbol in file.symbols() {
        if symbol.is_undefined() {
            continue;
        }
        let target = symbol.address();
        if Some(target) == init && symbol.name() == Ok("_init") {
            init = None;
        }
        if let Some(index) = entries.iter().position(|p| *p == target) {
            let name = symbol.name().map_err(io::Error::other)?;
            if name == "__frame_dummy_init_array_entry"
                || name.contains("3std3sys4args4unix3imp15ARGV_INIT_ARRAY")
            {
                entries.swap_remove(index);
            }
        }
        if init.is_none() && entries.is_empty() {
            return Ok(());
        }
    }
    Err(refused())
}
