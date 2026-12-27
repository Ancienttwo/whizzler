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

fn lo(a: i64, b: i64) -> i64 {
    if a < b { a } else { b }
}

fn hi(a: i64, b: i64) -> i64 {
    if a > b { a } else { b }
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

// Undirected lowlinks. Use the smaller endpoint's matrix row for both directions.
fn lowlink(v: i64, p: i64, g: &Ints, stamp: &mut Ints, low: &mut Ints) -> i64 {
    stamp[256] += 1;
    stamp[v] = stamp[256];
    low[v] = stamp[v];
    let mut total = 0;
    for u in 0..256 {
        if u != p && g[lo(u, v) * 256 + hi(u, v)] < 2 {
            if stamp[u] == 0 {
                total += lowlink(u, v, g, &mut *stamp, &mut *low);
                if low[u] > stamp[v] {
                    total += 1;
                }
                low[v] = lo(low[v], low[u]);
            } else {
                low[v] = lo(low[v], stamp[u]);
            }
        }
    }
    total
}

fn case_bridges(seed: i64) -> i64 {
    let g = samples(seed, 65536, 192);
    let mut stamp = ints(257, 0);
    let mut low = ints(256, 0);
    let mut total = 0;
    for v in 0..256 {
        if stamp[v] == 0 {
            total += lowlink(v, -1, &g, &mut stamp, &mut low);
        }
    }
    mix(total, digest(&low, 256))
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
        result = mix(result, case_bridges(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
