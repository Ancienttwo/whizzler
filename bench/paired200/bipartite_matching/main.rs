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

fn augment(v: i64, g: &Ints, seen: &mut Ints, mate: &mut Ints) -> i64 {
    if seen[v] == 1 {
        return 0;
    }
    seen[v] = 1;
    for j in 0..96 {
        if g[v * 96 + j] == 0 {
            let prior = mate[j];
            if prior < 0 || augment(prior, g, &mut *seen, &mut *mate) == 1 {
                mate[j] = v;
                return 1;
            }
        }
    }
    0
}

fn case_bipartite_matching(seed: i64) -> i64 {
    let g = samples(seed, 9216, 17);
    let mut mate = ints(96, -1);
    let mut seen = ints(96, 0);
    let mut total = 0;
    for i in 0..96 {
        for j in 0..96 {
            seen[j] = 0;
        }
        total += augment(i, &g, &mut seen, &mut mate);
    }
    mix(total, digest(&mate, 96))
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
        result = mix(result, case_bipartite_matching(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
