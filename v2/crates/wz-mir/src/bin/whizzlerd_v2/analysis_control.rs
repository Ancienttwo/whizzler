//! Compile a reference with the old tokens at the new line widths.
//! The reference exists only in a private compiler process. Keep the real
//! file name, module resolution, source map and all Cargo artifacts intact.
use rustc_driver::{Callbacks, Compilation};
use rustc_hir::{self as hir, def::DefKind};
use rustc_interface::interface;
use rustc_middle::ty::TyCtxt;
use rustc_span::source_map::{FileLoader, RealFileLoader};
use std::{
    io,
    path::{Path, PathBuf},
    sync::Arc,
};

#[derive(Clone)]
struct Overlay {
    file: PathBuf,
    text: Arc<str>,
}
impl Overlay {
    fn same_file(&self, path: &Path) -> bool {
        path.file_name() == self.file.file_name()
            && path.canonicalize().ok().as_ref() == Some(&self.file)
    }
}
impl FileLoader for Overlay {
    fn file_exists(&self, path: &Path) -> bool {
        RealFileLoader.file_exists(path)
    }
    fn current_directory(&self) -> io::Result<PathBuf> {
        RealFileLoader.current_directory()
    }
    fn read_file(&self, path: &Path) -> io::Result<String> {
        if self.same_file(path) {
            Ok(self.text.to_string())
        } else {
            RealFileLoader.read_file(path)
        }
    }
    fn read_binary_file(&self, path: &Path) -> io::Result<Arc<[u8]>> {
        if self.same_file(path) {
            Ok(Arc::from(self.text.as_bytes()))
        } else {
            RealFileLoader.read_binary_file(path)
        }
    }
}

struct Control {
    overlay: Overlay,
    at: usize,
    valid: bool,
}
impl Callbacks for Control {
    fn config(&mut self, config: &mut interface::Config) {
        config.file_loader = Some(Box::new(self.overlay.clone()));
    }
    fn after_expansion<'tcx>(&mut self, _: &interface::Compiler, tcx: TyCtxt<'tcx>) -> Compilation {
        self.valid = self.private_initializer(tcx);
        if self.valid {
            Compilation::Continue
        } else {
            Compilation::Stop
        }
    }
}

impl Control {
    fn private_initializer(&self, tcx: TyCtxt<'_>) -> bool {
        let sm = tcx.sess.source_map();
        for id in tcx.hir_body_owners() {
            if tcx.def_kind(id) != DefKind::Fn {
                continue;
            }
            let hir::Node::Item(item) = tcx.hir_node_by_def_id(id) else {
                continue;
            };
            let hir::ItemKind::Fn { generics, .. } = item.kind else {
                continue;
            };
            if !item.vis_span.is_empty()
                || item.span.from_expansion()
                || tcx.is_const_fn(id)
                || generics
                    .params
                    .iter()
                    .any(|p| !matches!(p.kind, hir::GenericParamKind::Lifetime { .. }))
            {
                continue;
            }
            let hir::ExprKind::Block(block, _) = tcx.hir_body_owned_by(id).value.kind else {
                continue;
            };
            for stmt in block.stmts {
                let hir::StmtKind::Let(binding) = stmt.kind else {
                    continue;
                };
                let Some(init) = binding.init else { continue };
                if binding.els.is_some() || stmt.span.from_expansion() || init.span.from_expansion()
                {
                    continue;
                }
                let lo = sm.lookup_byte_offset(init.span.lo());
                let start = lo.pos.0 as usize;
                if self.at < start || self.at > start + (init.span.hi() - init.span.lo()).0 as usize
                {
                    continue;
                }
                if self.overlay.same_file(Path::new(
                    &lo.sf.name.prefer_local_unconditionally().to_string(),
                )) && sm.span_to_snippet(stmt.span).ok().is_some_and(|s| {
                    s.starts_with("let ") && !s.contains(['\n', '!', '#', '{', '}'])
                }) {
                    return true;
                }
            }
        }
        false
    }
}

pub(super) fn run() -> i32 {
    let mut args = std::env::args().skip(2);
    let (Some(file), Some(reference), Some(offset)) = (args.next(), args.next(), args.next())
    else {
        return 1;
    };
    let (Ok(text), Ok(at)) = (std::fs::read_to_string(reference), offset.parse()) else {
        return 1;
    };
    let mut control = Control {
        overlay: Overlay {
            file: file.into(),
            text: text.into(),
        },
        at,
        valid: false,
    };
    let argv: Vec<_> = args.collect();
    let status = rustc_driver::catch_with_exit_code(|| {
        rustc_codegen_whizzler_v2::rustc_compat::run_rustc_driver_with_callbacks(&argv, &mut control);
    });
    if status == std::process::ExitCode::SUCCESS && control.valid {
        println!("wz-analysis-control-v1");
        0
    } else {
        1
    }
}
