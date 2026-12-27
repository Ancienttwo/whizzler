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

// Barycentric interpolation at interior points using Chebyshev-Lobatto nodes.
fn case_barycentric(seed: i64) -> i64 {
    let n = 32;
    let y = noise(seed, n + 1);
    let mut x = floats(n + 1, 0.0);
    let mut w = floats(n + 1, 1.0);
    for i in 0..n + 1 {
        x[i] = cosine(3.141592653589793 * real(i) / real(n));
        if i == 0 || i == n {
            w[i] = 0.5;
        }
        if i % 2 == 1 {
            w[i] = -w[i];
        }
    }
    let mut h = 0;
    for j in 0..4096 {
        let t = (real(j) + 0.5) / 2048.0 - 1.0;
        let mut num = 0.0;
        let mut den = 0.0;
        for i in 0..n + 1 {
            if t == x[i] {
                num = y[i];
                den = 1.0;
                break;
            }
            let q = w[i] / (t - x[i]);
            num += q * y[i];
            den += q;
        }
        h = mix(h, bits(num / den));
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
        result = mix(result, case_barycentric(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
