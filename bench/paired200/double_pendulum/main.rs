fn real(v: i64) -> f64 {
    v as f64
}

fn trunc(v: f64) -> i64 {
    v as i64
}

fn bits(v: f64) -> i64 {
    v.to_bits() as i64
}

// Split the bit pattern first so all intermediate products fit in i64.
fn mix(h: i64, v: i64) -> i64 {
    ((h * 1000003) ^ (v & 4294967295) ^ (((v >> 32) & 4294967295) * 65537)) & 4294967295
}

fn unit(s: i64) -> f64 {
    real(s) / 2147483647.0
}

// Shared range reduction and Taylor series keep libm out of the comparison.
fn sinus(x: f64) -> f64 {
    let pi = 3.141592653589793;
    let mut a = x - real(trunc(x / (2.0 * pi))) * 2.0 * pi;
    if a > pi {
        a -= 2.0 * pi;
    }
    if a < -pi {
        a += 2.0 * pi;
    }
    if a > pi * 0.5 {
        a = pi - a;
    }
    if a < -pi * 0.5 {
        a = -pi - a;
    }
    let mut term = a;
    let mut sum = a;
    for i in 1..11 {
        term *= -a * a / real(2 * i * (2 * i + 1));
        sum += term;
    }
    sum
}

fn cosine(x: f64) -> f64 {
    sinus(x + 1.5707963267948966)
}

fn case_double_pendulum(seed: i64) -> i64 {
    let mut a = 1.0 + unit(seed);
    let mut b = 0.4;
    let mut u = 0.0;
    let mut v = 0.0;
    for _t in 0..10000 {
        let s = sinus(a - b);
        let c = cosine(a - b);
        let f = -2.0 * 9.81 * sinus(a) - v * v * s;
        let g = -9.81 * sinus(b) + u * u * s;
        let p = (f - c * g) / (2.0 - c * c);
        let q = g - c * p;
        u += 0.001 * p;
        v += 0.001 * q;
        a += 0.001 * u;
        b += 0.001 * v;
    }
    mix(mix(0, bits(a)), bits(b))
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
        result = mix(result, case_double_pendulum(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
