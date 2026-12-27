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

fn step4(i: i64, d: i64, n: i64) -> i64 {
    if d == 0 && i % n < n - 1 {
        return i + 1;
    }
    if d == 1 && i < n * n - n {
        return i + n;
    }
    if d == 2 && i % n > 0 {
        return i - 1;
    }
    if d == 3 && i >= n {
        return i - n;
    }
    -1
}

fn case_verlet_cloth(seed: i64) -> i64 {
    let mut p = floats(1152, 0.0);
    let mut prev = floats(1152, 0.0);
    for i in 0..576 {
        p[2 * i] = real(i % 24);
        p[2 * i + 1] = real(i / 24);
        prev[2 * i] = p[2 * i];
        prev[2 * i + 1] = p[2 * i + 1];
    }
    for _step in 0..48 {
        for i in 48..1152 {
            let old = p[i];
            let force = if i % 2 == 0 { unit(seed) } else { 0.01 };
            p[i] = 2.0 * old - prev[i] + force;
            prev[i] = old;
        }
        for _pass in 0..4 {
            for i in 0..576 {
                for d in 0..2 {
                    let j = step4(i, d, 24);
                    if j >= 24 {
                        let x = p[2 * j] - p[2 * i];
                        let y = p[2 * j + 1] - p[2 * i + 1];
                        let k = 0.5 * (1.0 - 1.0 / root(x * x + y * y));
                        if i >= 24 {
                            p[2 * i] += x * k;
                            p[2 * i + 1] += y * k;
                        }
                        p[2 * j] -= x * k;
                        p[2 * j + 1] -= y * k;
                    }
                }
            }
        }
    }
    fingerprint(&p, 1152)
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
        result = mix(result, case_verlet_cloth(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
