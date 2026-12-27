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

fn case_molecular_dynamics(seed: i64) -> i64 {
    let mut a = noise(seed, 288);
    let mut v = floats(288, 0.0);
    for i in 0..144 {
        a[2 * i] = real(i % 12) + a[2 * i] * 0.1;
        a[2 * i + 1] = real(i / 12) + a[2 * i + 1] * 0.1;
    }
    for _step in 0..20 {
        for i in 0..144 {
            for j in i + 1..144 {
                let x = a[2 * i] - a[2 * j];
                let y = a[2 * i + 1] - a[2 * j + 1];
                let r = x * x + y * y;
                if r < 6.25 {
                    let q = 1.0 / (r * r * r);
                    let f = 24.0 * q * (2.0 * q - 1.0) / r;
                    v[2 * i] += x * f;
                    v[2 * i + 1] += y * f;
                    v[2 * j] -= x * f;
                    v[2 * j + 1] -= y * f;
                }
            }
        }
        for k in 0..288 {
            a[k] += 0.000004 * v[k];
        }
    }
    fingerprint(&a, 288)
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
        result = mix(result, case_molecular_dynamics(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
