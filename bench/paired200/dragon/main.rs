// Split the bit pattern first so all intermediate products fit in i64.
fn mix(h: i64, v: i64) -> i64 {
    ((h * 1000003) ^ (v & 4294967295) ^ (((v >> 32) & 4294967295) * 65537)) & 4294967295
}

fn dragon(x: i64, y: i64, u: i64, v: i64, d: i64) -> i64 {
    if d == 0 {
        return mix(x + 65536, y);
    }
    let a = (x + u + y - v) / 2;
    let b = (y + v + u - x) / 2;
    mix(dragon(x, y, a, b, d - 1), dragon(u, v, a, b, d - 1))
}

fn case_dragon(seed: i64) -> i64 {
    dragon(seed, 0, seed + 32768, 0, 16)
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
        result = mix(result, case_dragon(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
