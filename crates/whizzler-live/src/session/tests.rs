use super::*;
use wz_ir::{CallingConv, ModuleBuilder, Signature, TargetSpec, TrapCode, encode_module};

const STEP: &str = "__wz_live.step.pub.i64.to.i64";

fn fixture(name: &str, ty: TypeId, add: Option<u128>) -> Module {
    let mut module = ModuleBuilder::new(TargetSpec::parse("aarch64-apple-darwin").unwrap());
    let id = module.declare_function(name, vec![ty], vec![ty], CallingConv::C);
    let mut body = module.build_function(id);
    let block = body.create_block();
    body.switch_to_block(block);
    if let Some(n) = add {
        let delta = body.const_int(ty, n);
        let sum = body.add(body.param(0), delta);
        body.ret(&[sum]);
    } else {
        body.trap(TrapCode::Overflow);
    }
    module.finish()
}

fn version(n: u128) -> Vec<u8> {
    encode_module(&fixture(STEP, TypeId::I64, Some(n)))
}

fn step(state: &Dispatch) -> Option<i64> {
    state.call(STEP, &[InterpValue::i64(10)])
}

#[test]
fn invalid_changes_leave_working_code_alone() {
    let state = Dispatch::default();
    assert_eq!(step(&state), None);
    state.install(&version(2), &[STEP]).unwrap();
    let mut external = fixture(STEP, TypeId::I64, Some(3));
    external.declare_extern_func(
        "host_callback",
        Signature::new(vec![], vec![], CallingConv::C),
    );
    for bytes in [
        vec![1, 2, 3],
        encode_module(&external),
        encode_module(&fixture(STEP, TypeId::I32, Some(3))),
        encode_module(&fixture(
            "__wz_live.step.pub.u64.to.u64",
            TypeId::I64,
            Some(3),
        )),
        encode_module(&fixture("__wz_live.step..i64.to.i64", TypeId::I64, Some(3))),
    ] {
        assert!(state.install(&bytes, &[STEP]).is_err());
        assert_eq!(step(&state), Some(12));
    }
    assert!(state.install(&version(9), &[STEP, "missing"]).is_err());
    assert_eq!(step(&state), Some(12));
    state.install(&version(7), &[STEP]).unwrap();
    assert_eq!(step(&state), Some(17));
    state.install(&[], &[STEP]).unwrap();
    assert_eq!(step(&state), None);
}

#[test]
fn trap_rolls_back_and_in_flight_call_keeps_its_snapshot() {
    let state = Dispatch::default();
    let trap = encode_module(&fixture(STEP, TypeId::I64, None));
    state.install(&trap, &[STEP]).unwrap();
    assert_eq!(step(&state), None);
    state.install(&version(2), &[STEP]).unwrap();
    let snapshot = state.0.read().unwrap().current.clone().unwrap();
    state.install(&version(7), &[STEP]).unwrap();
    assert_eq!(step(&state), Some(17));
    state.install(&version(9), &[STEP]).unwrap(); // superseded before any calls
    state.install(&trap, &[STEP]).unwrap();
    assert_eq!(step(&state), Some(17));
    assert_eq!(step(&state), Some(17));
    assert_eq!(
        evaluate::<i64>(&snapshot.program, STEP, &[InterpValue::i64(10)]),
        Some(12)
    );
}

#[test]
fn concurrent_readers_only_observe_complete_versions() {
    let state = Dispatch::default();
    let versions = [version(1), version(2)];
    state.install(&versions[0], &[STEP]).unwrap();
    let barrier = std::sync::Barrier::new(5);
    std::thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| {
                barrier.wait();
                for _ in 0..100 {
                    assert!(matches!(step(&state), Some(11 | 12)));
                }
            });
        }
        barrier.wait();
        for index in 0..100 {
            state.install(&versions[index % 2], &[STEP]).unwrap();
        }
    });
}

#[test]
fn connection_handles_fragmented_updates_rejections_and_reset() {
    let (mut driver, mut app) = LiveStream::pair().unwrap();
    driver
        .set_read_timeout(Some(std::time::Duration::from_secs(3)))
        .unwrap();
    let state = Dispatch::default();
    std::thread::scope(|scope| {
        let reader = scope.spawn(|| {
            serve(&mut app, b"WZH1", blake3::hash(b"baseline"), |buf| {
                state.install(buf, &[STEP])
            })
        });
        let mut hello = [0; 40];
        driver.read_exact(&mut hello).unwrap();
        assert_eq!(&hello[..4], b"WZH1");
        assert_eq!(&hello[8..], blake3::hash(b"baseline").as_bytes());
        for (bytes, reply, expected) in [
            (version(3), "OK\n", Some(13)),
            (vec![0; 3], "ERR invalid live module\n", Some(13)),
            (version(6), "OK\n", Some(16)),
            (vec![], "OK\n", None),
        ] {
            driver
                .write_all(&(bytes.len() as u32).to_le_bytes())
                .unwrap();
            for fragment in bytes.chunks(11) {
                driver.write_all(fragment).unwrap();
            }
            let mut buf = vec![0; reply.len()];
            driver.read_exact(&mut buf).unwrap();
            assert_eq!(buf, reply.as_bytes());
            assert_eq!(step(&state), expected);
        }
        driver.write_all(&u32::MAX.to_le_bytes()).unwrap();
        assert_eq!(
            reader.join().unwrap().unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
    });
}
