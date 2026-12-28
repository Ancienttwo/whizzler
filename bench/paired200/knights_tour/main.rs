// Split the bit pattern first so all intermediate products fit in i64.
fn mix(h: i64, v: i64) -> i64 {
    ((h * 1000003) ^ (v & 4294967295) ^ (((v >> 32) & 4294967295) * 65537)) & 4294967295
}

fn knight(p: i64, d: i64) -> i64 {
    let a: i64 = if d % 2 == 0 { 1 } else { 2 };
    let b = 3 - a;
    let x = p % 5 + (if d % 4 < 2 { a } else { -a });
    let y = p / 5 + (if d < 4 { b } else { -b });
    if x < 0 || y < 0 || x >= 5 || y >= 5 {
        -1
    } else {
        y * 5 + x
    }
}

fn tour(p: i64, seen: i64, depth: i64) -> i64 {
    if depth == 25 {
        return 1;
    }
    let mut count = 0;
    for d in 0..8 {
        let q = knight(p, d);
        if q >= 0 && seen & (1 << q) == 0 {
            count += tour(q, seen | (1 << q), depth + 1);
        }
    }
    count
}

fn case_knights_tour(seed: i64) -> i64 {
    let p = 2 * (seed % 13);
    tour(p, 1 << p, 1)
}

fn main() {
    let args: Vec<i64> = std::env::args()
        .skip(1)
        .map(|s| s.parse().unwrap())
        .collect();
    let seed = args.first().copied().unwrap_or(17);
    let repeat = args.get(1).copied().unwrap_or(1);
    let start = std::time::Instant::now();
    let mut result = 0;
    for k in 0..repeat {
        result = mix(result, case_knights_tour(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
