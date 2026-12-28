struct Buffer<T>(Vec<T>);
type Ints = Buffer<i64>;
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

fn ints(n: i64, v: i64) -> Ints {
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

fn samples(seed: i64, n: i64, limit: i64) -> Ints {
    let mut a = ints(n, 0);
    let mut s = seed;
    for i in 0..n {
        s = next(s);
        a[i] = s % limit;
    }
    a
}

// Rolling least-squares slope from the sufficient statistics of two series.
fn case_rolling_beta(seed: i64) -> i64 {
    let x = samples(seed, 16384, 1000);
    let y = samples(seed + 11, 16384, 1000);
    let mut sx = 0;
    let mut sy = 0;
    let mut xx = 0;
    let mut xy = 0;
    let mut h = 0;
    for j in 0..16384 {
        sx += x[j];
        sy += y[j];
        xx += x[j] * x[j];
        xy += x[j] * y[j];
        if j >= 64 {
            let k = j - 64;
            sx -= x[k];
            sy -= y[k];
            xx -= x[k] * x[k];
            xy -= x[k] * y[k];
        }
        let denom = 64 * xx - sx * sx;
        if j >= 63 && denom > 0 {
            h = mix(h, bits(real(64 * xy - sx * sy) / real(denom)));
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
        result = mix(result, case_rolling_beta(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
