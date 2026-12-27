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

// Kosaraju order, followed by a traversal of the transposed graph.
fn finish_dfs(v: i64, g: &Ints, seen: &mut Ints, order: &mut Ints) {
    seen[v] = 1;
    for u in 0..256 {
        if g[v * 256 + u] < 3 && seen[u] == 0 {
            finish_dfs(u, g, &mut *seen, &mut *order);
        }
    }
    let p = order[256];
    order[p] = v;
    order[256] += 1;
}

fn mark_scc(v: i64, g: &Ints, label: &mut Ints, c: i64) {
    label[v] = c;
    for u in 0..256 {
        if g[u * 256 + v] < 3 && label[u] == 0 {
            mark_scc(u, g, &mut *label, c);
        }
    }
}

fn case_strong_components(seed: i64) -> i64 {
    let g = samples(seed, 65536, 512);
    let mut seen = ints(256, 0);
    let mut order = ints(257, 0);
    let mut label = ints(256, 0);
    for v in 0..256 {
        if seen[v] == 0 {
            finish_dfs(v, &g, &mut seen, &mut order);
        }
    }
    for i in 0..256 {
        let v = order[255 - i];
        if label[v] == 0 {
            mark_scc(v, &g, &mut label, v + 1);
        }
    }
    digest(&label, 256)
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
        result = mix(result, case_strong_components(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
