fn real(v: i64) -> f64 {
    v as f64
}

fn bits(v: f64) -> i64 {
    v.to_bits() as i64
}

fn root(v: f64) -> f64 {
    v.sqrt()
}

// Split the bit pattern first so all intermediate products fit in i64.
fn mix(h: i64, v: i64) -> i64 {
    ((h * 1000003) ^ (v & 4294967295) ^ (((v >> 32) & 4294967295) * 65537)) & 4294967295
}

fn unit(s: i64) -> f64 {
    real(s) / 2147483647.0
}

fn square(x: f64) -> f64 {
    x * x
}

fn case_ray_marching(seed: i64) -> i64 {
    let mut h = 0;
    for i in 0..16384 {
        let x = real(i % 128) / 128.0 - 0.5 + unit(seed);
        let y = real(i / 128) / 128.0 - 0.5;
        let n = root(x * x + y * y + 1.0);
        let mut t = 0.0;
        for _j in 0..64 {
            let d = root(square(x * t / n) + square(y * t / n) + square(t / n - 3.0)) - 1.0;
            if d < 0.0001 || t > 10.0 {
                break;
            }
            t += d;
        }
        h = mix(h, bits(t));
    }
    h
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
        result = mix(result, case_ray_marching(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
