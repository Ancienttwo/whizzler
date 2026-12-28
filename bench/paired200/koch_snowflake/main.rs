fn real(v: i64) -> f64 {
    v as f64
}

fn bits(v: f64) -> i64 {
    v.to_bits() as i64
}

// Split the bit pattern first so all intermediate products fit in i64.
fn mix(h: i64, v: i64) -> i64 {
    ((h * 1000003) ^ (v & 4294967295) ^ (((v >> 32) & 4294967295) * 65537)) & 4294967295
}

// Trace line segments using a center displacement and a signed turn.
fn koch(x: f64, y: f64, u: f64, v: f64, d: i64) -> i64 {
    if d == 0 {
        return mix(mix(0, bits(x + u)), bits(y + v));
    }
    let a = u / 3.0;
    let b = v / 3.0;
    let p = a * 0.5 - b * 0.8660254037844386;
    let q = b * 0.5 + a * 0.8660254037844386;
    let h = mix(koch(x, y, a, b, d - 1), koch(x + a, y + b, p, q, d - 1));
    mix(
        h,
        mix(
            koch(x + a + p, y + b + q, a - p, b - q, d - 1),
            koch(x + 2.0 * a, y + 2.0 * b, a, b, d - 1),
        ),
    )
}

fn case_koch_snowflake(seed: i64) -> i64 {
    let x = real(seed);
    let y = 0.8660254037844386;
    mix(
        koch(x, 0.0, 1.0, 0.0, 7),
        mix(
            koch(x + 1.0, 0.0, -0.5, -y, 7),
            koch(x + 0.5, -y, -0.5, y, 7),
        ),
    )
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
        result = mix(result, case_koch_snowflake(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
