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

// Split the bit pattern first so all intermediate products fit in i64.
fn mix(h: i64, v: i64) -> i64 {
    ((h * 1000003) ^ (v & 4294967295) ^ (((v >> 32) & 4294967295) * 65537)) & 4294967295
}

fn next(s: i64) -> i64 {
    (s * 48271) % 2147483647
}

fn digest(a: &Ints, n: i64) -> i64 {
    let mut h = 0;
    for i in 0..n {
        h = mix(h, a[i]);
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

// Minimum-cost square assignment using dual potentials and augmenting paths.
fn case_hungarian(seed: i64) -> i64 {
    let n = 112;
    let cost = samples(seed, n * n, 10000);
    let mut u = ints(n + 1, 0);
    let mut v = ints(n + 1, 0);
    let mut p = ints(n + 1, 0);
    let mut via = ints(n + 1, 0);
    let mut seen = ints(n + 1, 0);
    let mut slack = ints(n + 1, 0);
    for i in 1..n + 1 {
        p[0] = i;
        for k in 0..n + 1 {
            seen[k] = 0;
            slack[k] = 10000000;
        }
        let mut j = 0;
        while p[j] != 0 {
            seen[j] = 1;
            let x = p[j];
            let mut delta = 10000000;
            let mut best = 0;
            for k in 1..n + 1 {
                if seen[k] == 0 {
                    let reduced = cost[(x - 1) * n + k - 1] - u[x] - v[k];
                    if reduced < slack[k] {
                        slack[k] = reduced;
                        via[k] = j;
                    }
                    if slack[k] < delta {
                        delta = slack[k];
                        best = k;
                    }
                }
            }
            for k in 0..n + 1 {
                if seen[k] == 1 {
                    u[p[k]] += delta;
                    v[k] -= delta;
                } else {
                    slack[k] -= delta;
                }
            }
            j = best;
        }
        while j != 0 {
            p[j] = p[via[j]];
            j = via[j];
        }
    }
    mix(digest(&p, n + 1), -v[0])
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
        result = mix(result, case_hungarian(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
