fn real(v: i64) -> f64 {
    v as f64
}

// Split the bit pattern first so all intermediate products fit in i64.
fn mix(h: i64, v: i64) -> i64 {
    ((h * 1000003) ^ (v & 4294967295) ^ (((v >> 32) & 4294967295) * 65537)) & 4294967295
}

fn absf(a: f64) -> f64 {
    if a < 0.0 {
        -a
    } else {
        a
    }
}

fn escape(seed: i64, kind: i64) -> i64 {
    let mut h = 0;
    for row in 0..96 {
        for col in 0..128 {
            let cx = real(col) / 40.0 - 2.1 + real(seed % 17) * 0.0001;
            let cy = real(row) / 40.0 - 1.2;
            let mut x = 0.0;
            let mut y = 0.0;
            let mut a = cx;
            let mut b = cy;
            if kind == 1 {
                x = cx;
                y = cy;
                a = -0.8;
                b = 0.156;
            }
            let mut k = 0;
            while k < 96 && x * x + y * y <= 4.0 {
                if kind == 2 {
                    x = absf(x);
                    y = absf(y);
                }
                let t = x * x - y * y + a;
                y = 2.0 * x * y + b;
                x = t;
                k += 1;
            }
            h = mix(h, k);
        }
    }
    h
}

fn case_burning_ship(seed: i64) -> i64 {
    escape(seed, 2)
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
        result = mix(result, case_burning_ship(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
