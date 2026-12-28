//! A native application owns the state. Reloaded Rust receives a copy of
//! the input and returns owned UTF-8, for example a JSON view or command.

#[cfg(all(any(unix, windows), debug_assertions))]
use crate::channel::{Dispatch, attach};
#[cfg(all(any(unix, windows), debug_assertions))]
use std::sync::{Arc, Mutex, OnceLock};

/// Bind a Rust source file or local crate directory to its native renderer.
/// The path is relative to the host package's Cargo.toml. Declare once, e.g.
/// `static PANEL: LiveModule = whizzler_live::live_module!("panel", panel::render);`
#[macro_export]
macro_rules! live_module {
    ($path:literal, $native:path $(,)?) => {
        $crate::LiveModule::new(
            ::core::concat!(::core::env!("CARGO_MANIFEST_DIR"), "/", $path),
            $native,
        )
    };
}

/// One reloadable Rust renderer. Use a static or keep it in application state.
pub struct LiveModule {
    native: fn(&str) -> String,
    #[cfg(all(any(unix, windows), debug_assertions))]
    path: &'static str,
    #[cfg(all(any(unix, windows), debug_assertions))]
    channel: OnceLock<Option<Arc<Dispatch<Mutex<guest::Instance>>>>>,
}

impl LiveModule {
    #[doc(hidden)]
    pub const fn new(_path: &'static str, native: fn(&str) -> String) -> Self {
        Self {
            native,
            #[cfg(all(any(unix, windows), debug_assertions))]
            path: _path,
            #[cfg(all(any(unix, windows), debug_assertions))]
            channel: OnceLock::new(),
        }
    }

    /// Pass plain text or serialized state to the current generation.
    pub fn render(&self, input: &str) -> String {
        #[cfg(all(any(unix, windows), debug_assertions))]
        if let Some(output) = self.try_render(input, Some) {
            return output;
        }
        (self.native)(input)
    }

    /// Validate and decode the result before it affects the app. Returning
    /// None for an update rolls it back and retries the prior version.
    pub fn render_checked<T>(&self, input: &str, decode: impl Fn(&str) -> Option<T>) -> Option<T> {
        #[cfg(all(any(unix, windows), debug_assertions))]
        if let Some(value) = self.try_render(input, |output| decode(&output)) {
            return Some(value);
        }
        decode(&(self.native)(input))
    }

    #[cfg(all(any(unix, windows), debug_assertions))]
    #[doc(hidden)]
    pub fn try_render<T>(&self, input: &str, decode: impl Fn(String) -> Option<T>) -> Option<T> {
        if input.len() > guest::MAX_TEXT {
            return None;
        }
        let state = self
            .channel
            .get_or_init(|| {
                let path = std::path::Path::new(self.path).canonicalize().ok()?;
                let expected = std::env::var_os("WHIZZLER_LIVE_MODULE")?;
                let expected = std::path::Path::new(&expected)
                    .canonicalize()
                    .unwrap_or_else(|_| std::path::PathBuf::from(expected));
                if path != expected {
                    return None;
                }
                attach(
                    std::env::var_os("WHIZZLER_LIVE_SOCKET")?,
                    b"WZM1",
                    blake3::hash(path.as_os_str().as_encoded_bytes()),
                    |state, bytes| {
                        let next = if bytes.is_empty() {
                            None
                        } else {
                            Some(Mutex::new(guest::Instance::load(bytes)?))
                        };
                        state.replace(next);
                        Ok(())
                    },
                )
            })
            .as_ref()?;
        state.run("render", |instance| {
            let output = instance.lock().ok()?.render(input)?;
            decode(output)
        })
    }
}

#[cfg(all(any(unix, windows), debug_assertions))]
mod guest {
    use wasmi::{
        Config, Engine, Linker, Memory, Module, Store, StoreLimits, StoreLimitsBuilder, TypedFunc,
    };

    pub(super) const MAX_TEXT: usize = 4 * 1024 * 1024;
    const FUEL: u64 = 50_000_000;

    pub(super) struct Instance {
        store: Store<StoreLimits>,
        memory: Memory,
        reserve: TypedFunc<u32, u32>,
        run: TypedFunc<(), u64>,
    }

    impl Instance {
        pub(super) fn load(bytes: &[u8]) -> Result<Self, &'static str> {
            let mut config = Config::default();
            config.consume_fuel(true);
            let engine = Engine::new(&config);
            let module = Module::new(&engine, bytes).map_err(|_| "invalid WebAssembly module")?;
            if module.imports().next().is_some() {
                return Err("live modules cannot import host functions");
            }
            let limits = StoreLimitsBuilder::new()
                .memories(1)
                .memory_size(64 * 1024 * 1024)
                .tables(1)
                .table_elements(65536)
                .trap_on_grow_failure(true)
                .build();
            let mut store = Store::new(&engine, limits);
            store.limiter(|limits| limits);
            store.set_fuel(FUEL).map_err(|_| "cannot set fuel limit")?;
            let instance = Linker::new(&engine)
                .instantiate_and_start(&mut store, &module)
                .map_err(|_| "module initialization failed")?;
            let memory = instance
                .get_memory(&store, "memory")
                .ok_or("missing guest memory")?;
            let reserve = instance
                .get_typed_func(&store, "__whizzler_input_v1")
                .map_err(|_| "invalid input interface")?;
            let run = instance
                .get_typed_func(&store, "__whizzler_render_v1")
                .map_err(|_| "invalid render interface")?;
            Ok(Self {
                store,
                memory,
                reserve,
                run,
            })
        }

        pub(super) fn render(&mut self, input: &str) -> Option<String> {
            self.store.set_fuel(FUEL).ok()?;
            let start = self
                .reserve
                .call(&mut self.store, input.len() as u32)
                .ok()?;
            self.memory
                .write(&mut self.store, start as usize, input.as_bytes())
                .ok()?;
            let packed = self.run.call(&mut self.store, ()).ok()?;
            let n = (packed >> 32) as usize;
            let pos = packed as u32 as usize;
            if n > MAX_TEXT {
                return None;
            }
            let bytes = self
                .memory
                .data(&self.store)
                .get(pos..pos.checked_add(n)?)?;
            Some(std::str::from_utf8(bytes).ok()?.to_owned())
        }
    }
}
