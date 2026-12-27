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

fn next(s: i64) -> i64 {
    (s * 48271) % 2147483647
}

fn unit(s: i64) -> f64 {
    real(s) / 2147483647.0
}

// Fourth-order Runge-Kutta integration of the Lorenz system.
fn case_lorenz_rk4(seed: i64) -> i64 {
    let dt = 0.005;
    let mut x = 1.0 + unit(next(seed));
    let mut y = 1.0;
    let mut z = 1.0;
    let mut h = 0;
    for _i in 0..8192 {
        let mut u = x;
        let mut v = y;
        let mut w = z;
        let mut dx = 0.0;
        let mut dy = 0.0;
        let mut dz = 0.0;
        for j in 0..4 {
            let a = 10.0 * (v - u);
            let b = u * (28.0 - w) - v;
            let c = u * v - (8.0 / 3.0) * w;
            let weight = if j == 1 || j == 2 { 2.0 } else { 1.0 };
            dx += weight * a;
            dy += weight * b;
            dz += weight * c;
            let fraction = if j < 2 { 0.5 } else { 1.0 };
            u = x + a * dt * fraction;
            v = y + b * dt * fraction;
            w = z + c * dt * fraction;
        }
        x += dx * dt / 6.0;
        y += dy * dt / 6.0;
        z += dz * dt / 6.0;
        h = mix(h, bits(x));
    }
    mix(mix(h, bits(y)), bits(z))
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
        result = mix(result, case_lorenz_rk4(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
