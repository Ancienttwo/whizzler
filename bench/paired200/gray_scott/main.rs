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

fn lap(a: &Floats, i: i64) -> f64 {
    a[i - 1] + a[i + 1] + a[i - 64] + a[i + 64] - 4.0 * a[i]
}

fn case_gray_scott(seed: i64) -> i64 {
    let mut u = floats(4096, 1.0);
    let mut v = floats(4096, 0.0);
    let mut s = seed;
    let mut a = floats(4096, 1.0);
    let mut b = floats(4096, 0.0);
    for y in 24..40 {
        for x in 24..40 {
            s = next(s);
            v[64 * y + x] = 0.25 + unit(s) * 0.1;
            u[64 * y + x] = 0.5;
        }
    }
    for _step in 0..96 {
        for y in 1..63 {
            for x in 1..63 {
                let i = y * 64 + x;
                let r = u[i] * v[i] * v[i];
                a[i] = u[i] + 0.16 * lap(&u, i) - r + 0.04 * (1.0 - u[i]);
                b[i] = v[i] + 0.08 * lap(&v, i) + r - 0.1 * v[i];
            }
        }
        for i in 0..4096 {
            u[i] = a[i];
            v[i] = b[i];
        }
    }
    mix(fingerprint(&u, 4096), fingerprint(&v, 4096))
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
        result = mix(result, case_gray_scott(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
