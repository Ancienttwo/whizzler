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

fn fingerprint(a: &Floats, n: i64) -> i64 {
    let mut h = 0;
    for i in 0..n {
        h = mix(h, bits(a[i]));
    }
    h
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

fn square(x: f64) -> f64 {
    x * x
}

// Householder reduction to R. Apply each reflector to the trailing columns.
fn case_householder_qr(seed: i64) -> i64 {
    let n = 56;
    let mut a = noise(seed, n * n);
    let mut v = floats(n, 0.0);
    for i in 0..n {
        a[i * n + i] += real(n);
    }
    for j in 0..n - 1 {
        let mut norm = 0.0;
        for i in j..n {
            v[i] = a[i * n + j];
            norm += square(v[i]);
        }
        let mut alpha = root(norm);
        if v[j] >= 0.0 {
            alpha = -alpha;
        }
        v[j] -= alpha;
        let factor = -1.0 / (alpha * v[j]);
        a[j * n + j] = alpha;
        for i in j + 1..n {
            a[i * n + j] = 0.0;
        }
        for k in j + 1..n {
            let mut dot = 0.0;
            for i in j..n {
                dot += v[i] * a[i * n + k];
            }
            let scale = factor * dot;
            for i in j..n {
                a[i * n + k] -= scale * v[i];
            }
        }
    }
    fingerprint(&a, n * n)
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
        result = mix(result, case_householder_qr(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
