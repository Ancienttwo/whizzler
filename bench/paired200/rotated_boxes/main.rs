struct Buffer<T>(Vec<T>);
type Floats = Buffer<f64>;
impl<T> std::ops::Index<i64> for Buffer<T> {
    type Output = T;
    fn index(&self, i: i64) -> &T {
        &self.0[i as usize]
    }
}
impl<T> std::ops::IndexMut<i64> for Buffer<T> {
    fn index_mut(&mut self, i: i64) -> &mut T {
        &mut self.0[i as usize]
    }
}

fn floats(n: i64, v: f64) -> Floats {
    Buffer(vec![v; n as usize])
}

fn real(v: i64) -> f64 {
    v as f64
}

fn trunc(v: f64) -> i64 {
    v as i64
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

fn absf(a: f64) -> f64 {
    if a < 0.0 { -a } else { a }
}

fn noise(seed: i64, n: i64) -> Floats {
    let mut a = floats(n, 0.0);
    let mut s = seed;
    for i in 0..n {
        s = next(s);
        a[i] = unit(s);
    }
    a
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

// Separating-axis test for an axis-aligned and a rotated rectangle.
fn case_rotated_boxes(seed: i64) -> i64 {
    let p = noise(seed, 3 * 8192);
    let mut h = 0;
    for i in 0..8192 {
        let u = p[3 * i] - 0.5;
        let v = p[3 * i + 1] - 0.5;
        let angle = p[3 * i + 2] * 3.141592653589793;
        let c = cosine(angle);
        let s = sinus(angle);
        let a = absf(c);
        let b = absf(s);
        let x_ok = absf(u) <= 0.15 + 0.22 * a + 0.08 * b;
        let y_ok = absf(v) <= 0.12 + 0.22 * b + 0.08 * a;
        let u_ok = absf(c * u + s * v) <= 0.22 + 0.15 * a + 0.12 * b;
        let v_ok = absf(c * v - s * u) <= 0.08 + 0.15 * b + 0.12 * a;
        if x_ok && y_ok && u_ok && v_ok {
            h = mix(h, 1);
        } else {
            h = mix(h, 0);
        }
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
        result = mix(result, case_rotated_boxes(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
