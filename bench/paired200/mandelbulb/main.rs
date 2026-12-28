fn real(v: i64) -> f64 {
    v as f64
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

// Power-eight bulb. Triple angle doubling avoids platform-specific trig.
fn case_mandelbulb(seed: i64) -> i64 {
    let mut h = 0;
    for i in 0..32768 {
        let a = real(i % 32) / 14.0 - 1.1 + unit(seed);
        let b = real(i / 32 % 32) / 14.0 - 1.1;
        let c = real(i / 1024) / 14.0 - 1.1;
        let mut x = a;
        let mut y = b;
        let mut z = c;
        let mut k = 0;
        while k < 12 {
            let p = root(x * x + y * y);
            let r = root(p * p + z * z);
            if r > 2.0 || r == 0.0 {
                break;
            }
            let mut u = z / r;
            let mut v = p / r;
            let mut w = 1.0;
            let mut t = 0.0;
            if p > 0.0 {
                w = x / p;
                t = y / p;
            }
            let mut scale = r;
            for _j in 0..3 {
                let m = u * u - v * v;
                v = 2.0 * u * v;
                u = m;
                let n = w * w - t * t;
                t = 2.0 * w * t;
                w = n;
                scale *= scale;
            }
            x = scale * v * w + a;
            y = scale * v * t + b;
            z = scale * u + c;
            k += 1;
        }
        h = mix(h, k);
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
        result = mix(result, case_mandelbulb(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
