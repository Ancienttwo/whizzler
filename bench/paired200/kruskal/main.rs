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

fn samples(seed: i64, n: i64, limit: i64) -> Ints {
    let mut a = ints(n, 0);
    let mut s = seed;
    for i in 0..n {
        s = next(s);
        a[i] = s % limit;
    }
    a
}

fn case_kruskal(seed: i64) -> i64 {
    let w = samples(seed, 16384, 256);
    let mut parent = ints(128, 0);
    let mut bucket = ints(256, -1);
    let mut link = ints(16384, -1);
    for i in 0..128 {
        parent[i] = i;
        for j in i + 1..128 {
            let e = i * 128 + j;
            link[e] = bucket[w[e]];
            bucket[w[e]] = e;
        }
    }
    let mut total = 0;
    let mut edges = 0;
    for c in 0..256 {
        let mut e = bucket[c];
        while e >= 0 {
            let mut u = e / 128;
            let mut v = e % 128;
            while parent[u] != u {
                u = parent[u];
            }
            while parent[v] != v {
                v = parent[v];
            }
            if u != v {
                parent[u] = v;
                total += c;
                edges += 1;
                if edges == 127 {
                    return total;
                }
            }
            e = link[e];
        }
    }
    total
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
        result = mix(result, case_kruskal(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
