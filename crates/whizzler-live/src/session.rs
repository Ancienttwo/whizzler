//! Scalar Rust compatibility checks and evaluation.
use crate::channel::attach;
type Dispatch = crate::channel::Dispatch<Module>;
#[cfg(test)]
use crate::channel::{LiveStream, serve};
#[cfg(test)]
use std::io::{self, Read, Write};
use std::path::Path;
use std::sync::{Arc, OnceLock};
use wz_ir::{
    InterpConfig, InterpStatus, InterpValue, Interpreter, Module, TypeId, decode_module,
    verify_module,
};

use crate::Scalar;

#[cfg(test)]
mod tests;

pub struct Session {
    manifest: &'static str,
    file: &'static str,
    source: &'static [u8],
    exports: &'static [&'static str],
    connection: OnceLock<Option<Arc<Dispatch>>>,
}

impl Session {
    pub const fn new(
        manifest: &'static str,
        file: &'static str,
        source: &'static [u8],
        exports: &'static [&'static str],
    ) -> Self {
        Self {
            manifest,
            file,
            source,
            exports,
            connection: OnceLock::new(),
        }
    }

    pub fn call<T: Scalar>(&self, symbol: &str, args: &[InterpValue]) -> Option<T> {
        self.connection
            .get_or_init(|| self.connect())
            .as_ref()?
            .call(symbol, args)
    }

    fn connect(&self) -> Option<Arc<Dispatch>> {
        let socket = std::env::var_os("WHIZZLER_LIVE_SOCKET")?;
        let root = std::env::var_os("WHIZZLER_LIVE_ROOT")?;
        let expected_root = Path::new(&root)
            .canonicalize()
            .unwrap_or_else(|_| Path::new(&root).to_path_buf());
        if !Path::new(self.file).ends_with(Path::new("src").join("hot.rs"))
            || Path::new(self.manifest).canonicalize().ok()? != expected_root
        {
            return None;
        }
        let exports = self.exports;
        attach(
            socket,
            b"WZH1",
            blake3::hash(self.source),
            move |state, bytes| state.install(bytes, exports),
        )
    }
}

impl Dispatch {
    fn install(&self, bytes: &[u8], exports: &[&str]) -> Result<(), &'static str> {
        // Decode and verify off the application thread and outside the lock.
        let next = if bytes.is_empty() {
            None
        } else {
            let module = decode_module(bytes).map_err(|_| "invalid live module")?;
            verify_module(&module).map_err(|_| "IR verification failed")?;
            validate(&module, exports)?;
            Some(module)
        };
        self.replace(next);
        Ok(())
    }

    fn call<T: Scalar>(&self, symbol: &str, args: &[InterpValue]) -> Option<T> {
        self.run(symbol, |module| evaluate(module, symbol, args))
    }
}

fn evaluate<T: Scalar>(module: &Module, symbol: &str, args: &[InterpValue]) -> Option<T> {
    let entry = module.functions.iter().find(|f| f.name == symbol)?;
    let config = InterpConfig {
        step_fuel: 100_000,
        max_call_depth: 64,
    };
    let mut interp = Interpreter::new(module, config).with_zero_init_stack_slots(true);
    match interp.run(entry.id, args).ok()?.status {
        InterpStatus::Returned(values) if values.len() == 1 => T::from_interp(&values[0]),
        _ => None,
    }
}

fn validate(module: &Module, exports: &[&str]) -> Result<(), &'static str> {
    // Checked arithmetic emits out-of-line panic paths. No native host
    // functions are registered, so reaching one triggers rollback.
    if module
        .extern_funcs
        .iter()
        .any(|f| !f.name.contains("4core9panicking"))
        || module.data_objects.iter().any(|d| d.writable)
        || !module.global_asm.is_empty()
        || !module.aliases.is_empty()
    {
        return Err("only self-contained, pure functions can be reloaded");
    }
    let functions = module
        .functions
        .iter()
        .filter(|f| f.name.starts_with("__wz_live."));
    if functions.clone().count() != exports.len() {
        return Err("hot function set changed, restart required");
    }
    for name in exports {
        let Some(f) = functions.clone().find(|f| f.name == *name) else {
            return Err("hot function signature changed, restart required");
        };
        // Check the actual lowered calling convention as well as the Rust
        // signature in the export name. Signedness matters even at equal widths.
        let Some((args, ret)) = name.rsplit_once(".to.") else {
            return Err("invalid export");
        };
        if f.sig.variadic
            || !args
                .split('.')
                .skip(3)
                .map(scalar_type)
                .eq(f.sig.params.iter().copied())
            || f.sig.returns != [scalar_type(ret)]
        {
            return Err("unsupported live function ABI");
        }
    }
    Ok(())
}

fn scalar_type(name: &str) -> TypeId {
    match name {
        "bool" => TypeId::I1,
        "i8" | "u8" => TypeId::I8,
        "i16" | "u16" => TypeId::I16,
        "i32" | "u32" => TypeId::I32,
        "i64" | "u64" => TypeId::I64,
        "usize" | "isize" if usize::BITS == 64 => TypeId::I64,
        "usize" | "isize" => TypeId::I32,
        "f32" => TypeId::F32,
        "f64" => TypeId::F64,
        _ => TypeId::INVALID,
    }
}
