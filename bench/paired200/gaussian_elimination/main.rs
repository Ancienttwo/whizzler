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

// Symmetric, strictly diagonally dominant test matrix.
fn matrix(seed: i64) -> Floats {
    let mut a = noise(seed, 16384);
    for i in 0..128 {
        a[i * 129] += 128.0;
        for j in 0..i {
            a[128 * i + j] = a[128 * j + i];
        }
    }
    a
}

fn case_gaussian_elimination(seed: i64) -> i64 {
    let mut a = matrix(seed);
    let mut b = noise(seed + 1, 128);
    for k in 0..128 {
        for i in k + 1..128 {
            let q = a[128 * i + k] / a[129 * k];
            for j in k..128 {
                a[128 * i + j] = a[128 * i + j] - q * a[128 * k + j];
            }
            b[i] = b[i] - q * b[k];
        }
    }
    for t in 0..128 {
        let i = 127 - t;
        for j in i + 1..128 {
            b[i] = b[i] - a[128 * i + j] * b[j];
        }
        b[i] /= a[i * 129];
    }
    fingerprint(&b, 128)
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
        result = mix(result, case_gaussian_elimination(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
