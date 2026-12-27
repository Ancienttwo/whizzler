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

fn leader(par: &mut Ints, x: i64) -> i64 {
    let mut v = x;
    while par[v] != v {
        par[v] = par[par[v]];
        v = par[v];
    }
    v
}

fn case_disjoint_sets(seed: i64) -> i64 {
    let mut par = ints(8192, 0);
    let mut size = ints(8192, 1);
    for j in 0..8192 {
        par[j] = j;
    }
    let mut s = seed;
    let mut h = 0;
    for _j in 0..16000 {
        s = next(s);
        let a = leader(&mut par, s % 8192);
        s = next(s);
        let b = leader(&mut par, s % 8192);
        if a != b {
            let big = if size[a] > size[b] { a } else { b };
            let small = a + b - big;
            par[small] = big;
            size[big] = size[a] + size[b];
            h = mix(h, size[big]);
        }
    }
    h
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
        result = mix(result, case_disjoint_sets(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
