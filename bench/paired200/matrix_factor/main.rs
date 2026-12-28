struct Buffer<T>(Vec<T>);
type Ints = Buffer<i64>;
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

fn ints(n: i64, v: i64) -> Ints {
    Buffer(vec![v; n as usize])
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

fn samples(seed: i64, n: i64, limit: i64) -> Ints {
    let mut a = ints(n, 0);
    let mut s = seed;
    for i in 0..n {
        s = next(s);
        a[i] = s % limit;
    }
    a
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

// Online factorization of a sparse user-by-item rating table.
fn case_matrix_factor(seed: i64) -> i64 {
    let mut u = noise(seed, 128 * 4);
    let mut v = noise(seed + 2, 96 * 4);
    let events = samples(seed + 1, 3 * 4096, 9600);
    for _epoch in 0..6 {
        for i in 0..4096 {
            let a = 4 * (events[i * 3] % 128);
            let b = 4 * (events[i * 3 + 1] % 96);
            let mut err = real(events[i * 3 + 2] % 5 + 1);
            for j in 0..4 {
                err -= u[a + j] * v[b + j];
            }
            for j in 0..4 {
                let x = u[a + j];
                let y = v[b + j];
                u[a + j] = x + 0.018 * (err * y - 0.01 * x);
                v[b + j] = y + 0.018 * (err * x - 0.01 * y);
            }
        }
    }
    mix(fingerprint(&u, 512), fingerprint(&v, 384))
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
        result = mix(result, case_matrix_factor(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
