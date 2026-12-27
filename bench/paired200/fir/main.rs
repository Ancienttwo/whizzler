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

fn lo(a: i64, b: i64) -> i64 {
    if a < b { a } else { b }
}

fn mag(a: i64) -> i64 {
    if a < 0 { -a } else { a }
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

// Causal 31-tap low-pass filter with a triangular impulse response.
fn case_fir(seed: i64) -> i64 {
    let n = 8192;
    let input = noise(seed, n);
    let mut taps = floats(31, 0.0);
    for j in 0..31 {
        taps[j] = real(16 - mag(j - 15)) / 256.0;
    }
    let mut out = floats(n, 0.0);
    for i in 0..n {
        let mut v = 0.0;
        for j in 0..lo(31, i + 1) {
            v += taps[j] * input[i - j];
        }
        out[i] = v;
    }
    fingerprint(&out, n)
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
        result = mix(result, case_fir(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
