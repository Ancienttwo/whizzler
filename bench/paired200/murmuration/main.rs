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

// State is interleaved x, y, vx, vy. Murmuration uses seven nearest neighbors.
fn flock(seed: i64, mode: i64) -> i64 {
    let mut a = noise(seed, 384);
    let mut b = floats(384, 0.0);
    let mut near = ints(7, 0);
    let mut dist = floats(7, 0.0);
    for _step in 0..24 {
        for bird in 0..96 {
            let i = 4 * bird;
            let mut dx = 0.0;
            let mut dy = 0.0;
            let mut count = 0;
            if mode == 1 {
                for t in 0..7 {
                    dist[t] = 100.0;
                }
                for j in 0..96 {
                    if bird != j {
                        let r = square(a[4 * j] - a[i]) + square(a[4 * j + 1] - a[i + 1]);
                        let mut k = 7;
                        while k > 0 && r < dist[k - 1] {
                            if k < 7 {
                                dist[k] = dist[k - 1];
                                near[k] = near[k - 1];
                            }
                            k -= 1;
                        }
                        if k < 7 {
                            dist[k] = r;
                            near[k] = j;
                        }
                    }
                }
            }
            let limit = if mode == 1 { 7 } else { 96 };
            for k in 0..limit {
                let j = 4 * (if mode == 1 { near[k] } else { k });
                let x = a[j] - a[i];
                let y = a[j + 1] - a[i + 1];
                let r = x * x + y * y;
                if j != i && (mode == 1 || r < 0.06) {
                    let weight = if r < 0.004 { -12.0 } else { 1.0 };
                    if mode != 2 {
                        dx += weight * x;
                        dy += weight * y;
                    }
                    dx += a[j + 2];
                    dy += a[j + 3];
                    count += 1;
                }
            }
            if mode == 2 {
                dx += a[i + 2] + 0.12 * (a[(i + 7) % 384] - 0.5);
                dy += a[i + 3] + 0.12 * (a[(i + 11) % 384] - 0.5);
            } else {
                dx += real(count + 1) * a[i + 2];
                dy += real(count + 1) * a[i + 3];
            }
            let norm = root(dx * dx + dy * dy + 0.000000001);
            b[i + 2] = dx / norm;
            b[i + 3] = dy / norm;
            for k in 0..2 {
                let v = a[i + k] + 0.01 * b[i + 2 + k];
                b[i + k] = if v > 1.0 {
                    v - 1.0
                } else if v < 0.0 {
                    v + 1.0
                } else {
                    v
                };
            }
        }
        for i in 0..384 {
            a[i] = b[i];
        }
    }
    fingerprint(&a, 384)
}

fn case_murmuration(seed: i64) -> i64 {
    flock(seed, 1)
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
        result = mix(result, case_murmuration(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
