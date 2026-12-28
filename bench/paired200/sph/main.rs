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

fn case_sph(seed: i64) -> i64 {
    let mut p = noise(seed, 256);
    let mut rho = floats(128, 0.0);
    let mut v = floats(256, 0.0);
    for _step in 0..12 {
        for i in 0..128 {
            let mut sum = 0.0;
            for j in 0..128 {
                let q = 1.0
                    - 64.0 * (square(p[2 * i] - p[2 * j]) + square(p[2 * i + 1] - p[2 * j + 1]));
                if q > 0.0 {
                    sum += q * q * q;
                }
            }
            rho[i] = sum;
        }
        for i in 0..128 {
            for j in 0..128 {
                let x = p[2 * i] - p[2 * j];
                let y = p[2 * i + 1] - p[2 * j + 1];
                let r = root(x * x + y * y);
                if r > 0.0 && r < 0.125 {
                    let pressure =
                        (rho[i] + rho[j] - 2.0) * square(1.0 - 8.0 * r) / (rho[i] * rho[j] * r);
                    v[2 * i] += pressure * x;
                    v[2 * i + 1] += pressure * y;
                }
            }
        }
        for i in 0..256 {
            p[i] += 0.001 * v[i];
        }
    }
    fingerprint(&p, 256)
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
        result = mix(result, case_sph(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
