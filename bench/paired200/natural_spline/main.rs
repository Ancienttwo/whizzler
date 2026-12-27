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

fn noise(seed: i64, n: i64) -> Floats {
    let mut a = floats(n, 0.0);
    let mut s = seed;
    for i in 0..n {
        s = next(s);
        a[i] = unit(s);
    }
    a
}

// Natural cubic spline on a unit grid, sampled eight times per interval.
fn case_natural_spline(seed: i64) -> i64 {
    let n = 2049;
    let y = noise(seed, n);
    let mut m = floats(n, 0.0);
    let mut c = floats(n, 0.0);
    for i in 1..n - 1 {
        c[i] = 1.0 / (4.0 - c[i - 1]);
        m[i] = c[i] * (6.0 * (y[i + 1] - 2.0 * y[i] + y[i - 1]) - m[i - 1]);
    }
    let mut k = n - 2;
    while k > 0 {
        m[k] = m[k] - c[k] * m[k + 1];
        k -= 1;
    }
    let mut h = 0;
    for i in 0..n - 1 {
        for j in 0..8 {
            let t = real(j) / 8.0;
            let s = 1.0 - t;
            let v = s * y[i]
                + t * y[i + 1]
                + ((s * s * s - s) * m[i] + (t * t * t - t) * m[i + 1]) / 6.0;
            h = mix(h, bits(v));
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
        result = mix(result, case_natural_spline(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
