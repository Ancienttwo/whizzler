//! Cross-platform & Windows depot parity integration tests (Milestone 6B):
//! - Locked/read-only file move-aside replacement through `swap_in_owner_file` & `PendingPlacement::publish`
//! - Default-on LZ4 packing round-trip on non-CoW volumes (NTFS / ext4)
//! - Hardlink deduplication in `measure_footprint` and `Depot::tally`
//! - Volume disk budget reporting in `Depot::doctor`

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use whizzler_depot::{claim_root_dir, hash_of_bytes, measure_footprint, Depot, ObjectForm, Survey};

static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

fn scratch_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "wzdepot-winparity-{tag}-{}-{}",
        std::process::id(),
        TEST_SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create scratch dir");
    dir.canonicalize().expect("canonical scratch dir")
}

#[test]
fn parity_footprint_tally_and_doctor_disk_budget() {
    let base = scratch_dir("disk-and-links");
    let depot_root = base.join("depot");
    claim_root_dir(&depot_root).unwrap();
    let depot = Depot::at(&depot_root);

    let payload = vec![b'P'; 16 * 1024];
    let key = depot.put_bytes(&payload).unwrap();

    // Hard-linked copy inside the depot must be deduplicated by both `measure_footprint` and `tally`.
    let Survey::Found(before_tally) = depot.tally(Duration::from_secs(10)).unwrap() else {
        panic!("expected ready depot");
    };
    let before_fp = measure_footprint(&depot_root).unwrap();
    let extra_link = depot_root.join("ed1").join("mono").join("dedup-link");
    std::fs::create_dir_all(extra_link.parent().unwrap()).unwrap();
    std::fs::hard_link(depot.bare_path(&key), &extra_link).unwrap();

    let Survey::Found(after_tally) = depot.tally(Duration::from_secs(10)).unwrap() else {
        panic!("expected ready depot");
    };
    let after_fp = measure_footprint(&depot_root).unwrap();

    #[cfg(any(unix, windows))]
    {
        assert_eq!(after_tally.depot_bytes, before_tally.depot_bytes, "hardlink must not double-count tally bytes");
        assert_eq!(after_fp.on_disk, before_fp.on_disk, "hardlink must not increase on_disk footprint");
        assert!(after_fp.shared >= before_fp.shared + 16 * 1024, "hardlink bytes must appear in shared");
    }

    let Survey::Found(report) = depot.doctor(&base, Duration::from_secs(10)).unwrap() else {
        panic!("expected doctor report");
    };
    assert!(report.healthy());
    #[cfg(any(unix, windows))]
    {
        let total = report.disk.volume_total_bytes.expect("volume_total_bytes must be Some");
        let avail = report.disk.volume_available_bytes.expect("volume_available_bytes must be Some");
        assert!(total > 0);
        assert!(avail <= total);
    }
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn parity_lz4_packing_round_trip_when_clones_unavailable() {
    let base = scratch_dir("lz4-roundtrip");
    let depot_root = base.join("depot");
    claim_root_dir(&depot_root).unwrap();
    let depot = Depot::at(&depot_root);

    let payload: Vec<u8> = (0..64 * 1024).map(|i| (i % 11) as u8).collect();
    let src = base.join("sample.rlib");
    std::fs::write(&src, &payload).unwrap();
    let key = hash_of_bytes(&payload);
    let receipt = depot.put_file(&src, &key).unwrap();
    assert_eq!(receipt.key, key);
    assert_eq!(receipt.size, payload.len() as u64);
    assert_eq!(depot.read_object(&key, Some(receipt.size)).unwrap(), payload);

    // On non-CoW volumes (e.g., standard Windows NTFS or Linux ext4), compressible objects >= 4 KiB
    // are stored in `ObjectForm::Squeezed` unless cloning is supported or packing is disabled.
    if depot.clones_supported(&base) == Some(false) && std::env::var_os("WHIZZLER_STORE_PACK").is_none() {
        assert_eq!(receipt.form, ObjectForm::Squeezed);
        assert!(depot.squeezed_path(&key).is_file());
    }
    let _ = std::fs::remove_dir_all(&base);
}

#[cfg(windows)]
#[test]
fn windows_restock_and_swap_replace_readonly_destinations() {
    use whizzler_depot::{swap_in_owner_file, UnitOutput};

    let base = scratch_dir("win-replace-ro");
    let depot_root = base.join("depot");
    claim_root_dir(&depot_root).unwrap();
    let depot = Depot::at(&depot_root);

    // 1. `swap_in_owner_file` replaces an existing read-only file via move-aside.
    let note = base.join("state.json");
    std::fs::write(&note, b"v1").unwrap();
    let mut perms = std::fs::metadata(&note).unwrap().permissions();
    perms.set_readonly(true);
    std::fs::set_permissions(&note, perms).unwrap();
    swap_in_owner_file(&note, b"v2").unwrap();
    assert_eq!(std::fs::read(&note).unwrap(), b"v2");

    // 2. `PendingPlacement::publish` replaces an existing read-only target cleanly.
    let out_bytes = b"fresh binary bytes";
    let key = depot.put_bytes(out_bytes).unwrap();
    let dest = base.join("out").join("app.exe");
    std::fs::create_dir_all(dest.parent().unwrap()).unwrap();
    std::fs::write(&dest, b"stale binary bytes").unwrap();
    let mut perms = std::fs::metadata(&dest).unwrap().permissions();
    perms.set_readonly(true);
    std::fs::set_permissions(&dest, perms).unwrap();

    let out = UnitOutput {
        rel_path: "app.exe".into(),
        key,
        size: out_bytes.len() as u64,
        executable: true,
    };
    depot.ready_placement(&out, &dest).unwrap().publish(true).unwrap();
    assert_eq!(std::fs::read(&dest).unwrap(), out_bytes);
    let _ = std::fs::remove_dir_all(&base);
}
