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

fn neighbor(p: i64, d: i64, n: i64) -> i64 {
    let x = p % n;
    let y = p / n;
    (x + 1 + n - d % 3) % n + n * ((y + 1 + n - d / 3) % n)
}

// D2Q9 lattice with relaxation time one and periodic boundaries.
fn case_lattice_boltzmann(seed: i64) -> i64 {
    let mut a = noise(seed, 9216);
    let mut b = floats(9216, 0.0);
    for i in 0..9216 {
        a[i] = 0.1 + 0.001 * a[i];
    }
    for _t in 0..24 {
        for i in 0..1024 {
            let mut rho = 0.0;
            let mut u = 0.0;
            let mut v = 0.0;
            for j in 0..9 {
                let f = a[i * 9 + j];
                rho += f;
                u += f * real(1 - j % 3);
                v += f * real(1 - j / 3);
            }
            u /= rho;
            v /= rho;
            for j in 0..9 {
                let dot = u * real(1 - j % 3) + v * real(1 - j / 3);
                let w = if j == 4 {
                    4.0 / 9.0
                } else if j % 2 == 1 {
                    1.0 / 9.0
                } else {
                    1.0 / 36.0
                };
                b[neighbor(i, j, 32) * 9 + j] =
                    rho * w * (1.0 + 3.0 * dot + 4.5 * dot * dot - 1.5 * (u * u + v * v));
            }
        }
        for i in 0..9216 {
            a[i] = b[i];
        }
    }
    fingerprint(&a, 9216)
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
        result = mix(result, case_lattice_boltzmann(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
