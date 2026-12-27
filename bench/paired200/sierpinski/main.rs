// Split the bit pattern first so all intermediate products fit in i64.
fn mix(h: i64, v: i64) -> i64 {
    ((h * 1000003) ^ (v & 4294967295) ^ (((v >> 32) & 4294967295) * 65537)) & 4294967295
}

fn triangle(x: i64, y: i64, d: i64) -> i64 {
    if d == 1 {
        return mix(x, y);
    }
    let s = d / 2;
    mix(
        mix(triangle(x, y, s), triangle(x + s, y, s)),
        triangle(x, y + s, s),
    )
}

fn case_sierpinski(seed: i64) -> i64 {
    triangle(seed, 0, 512)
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
        result = mix(result, case_sierpinski(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
