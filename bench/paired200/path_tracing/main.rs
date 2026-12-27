fn real(v: i64) -> f64 {
    v as f64
}

fn trunc(v: f64) -> i64 {
    v as i64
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

fn next(s: i64) -> i64 {
    (s * 48271) % 2147483647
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

// Unit sphere above a ground plane, diffuse or mirror reflection, and a vertical sky gradient.
fn trace(x: f64, y: f64, z: f64, u: f64, v: f64, w: f64, s: i64, depth: i64, diffuse: bool) -> f64 {
    let b = x * u + y * v + z * w;
    let disc = b * b - x * x - y * y - z * z + 1.0;
    let mut t = 1000000.0;
    if disc > 0.0 && -b - root(disc) > 0.0001 {
        t = -b - root(disc);
    }
    let mut ground = false;
    if v < -0.0001 {
        let plane = (-1.1 - y) / v;
        if plane > 0.0001 && plane < t {
            t = plane;
            ground = true;
        }
    }
    if t == 1000000.0 {
        return 0.6 + 0.4 * v;
    }
    if depth == 0 {
        return 0.0;
    }
    let px = x + t * u;
    let py = y + t * v;
    let pz = z + t * w;
    let a = if ground { 0.0 } else { px };
    let c = if ground { 1.0 } else { py };
    let e = if ground { 0.0 } else { pz };
    let k = 2.0 * (a * u + c * v + e * w);
    let mut du = u - k * a;
    let mut dv = v - k * c;
    let mut dw = w - k * e;
    if diffuse {
        let r = 2.0 * unit(s) - 1.0;
        let phi = 6.283185307179586 * unit(next(s));
        let q = root(1.0 - r * r);
        du = a + q * cosine(phi);
        dv = c + r;
        dw = e + q * sinus(phi);
    }
    let len = root(du * du + dv * dv + 0.0000000001);
    0.8 * trace(
        px,
        py,
        pz,
        du / len,
        dv / len,
        dw / len,
        next(next(s)),
        depth - 1,
        diffuse,
    )
}

fn render(seed: i64, diffuse: bool) -> i64 {
    let mut h = 0;
    let mut s = seed;
    for i in 0..4096 {
        let mut sum = 0.0;
        for _j in 0..8 {
            s = next(s);
            let x = (real(i % 64) + unit(s) - 32.0) / 64.0;
            s = next(s);
            let y = (real(i / 64) + unit(s) - 32.0) / 64.0;
            let n = root(1.0 + x * x + y * y);
            s = next(s);
            sum += trace(0.0, 0.0, -3.0, x / n, y / n, 1.0 / n, s, 3, diffuse);
        }
        h = mix(h, bits(sum));
    }
    h
}

fn case_path_tracing(seed: i64) -> i64 {
    render(seed, true)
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
        result = mix(result, case_path_tracing(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
