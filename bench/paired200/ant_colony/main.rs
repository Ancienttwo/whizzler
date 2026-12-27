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

fn lo(a: i64, b: i64) -> i64 {
    if a < b {
        a
    } else {
        b
    }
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

fn case_ant_colony(seed: i64) -> i64 {
    let cost = samples(seed, 400, 100);
    let mut trail = floats(400, 1.0);
    let mut s = seed;
    let mut best = 9999;
    for _step in 0..32 {
        for i in 0..400 {
            trail[i] *= 0.95;
        }
        for ant in 0..20 {
            let mut seen = ints(20, 0);
            let mut tour = ints(21, ant);
            let mut total = 0;
            seen[ant] = 1;
            for k in 1..20 {
                let u = tour[k - 1] * 20;
                let mut sum = 0.0;
                for j in 0..20 {
                    if seen[j] == 0 {
                        sum += trail[u + j] / real(1 + cost[u + j]);
                    }
                }
                s = next(s);
                let mut pick = sum * unit(s);
                for j in 0..20 {
                    if seen[j] == 0 {
                        pick -= trail[u + j] / real(1 + cost[u + j]);
                        if pick <= 0.0 {
                            tour[k] = j;
                            seen[j] = 1;
                            break;
                        }
                    }
                }
            }
            for k in 0..20 {
                total += 1 + cost[20 * tour[k] + tour[k + 1]];
            }
            best = lo(best, total);
            for k in 0..20 {
                let e = 20 * tour[k] + tour[k + 1];
                trail[e] += 100.0 / real(total);
            }
        }
    }
    mix(best, fingerprint(&trail, 400))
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
        result = mix(result, case_ant_colony(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
