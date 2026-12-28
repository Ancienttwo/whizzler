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

// Gale-Shapley with complete strict preferences on both sides.
fn case_stable_matching(seed: i64) -> i64 {
    let n = 160;
    let mut pref = ints(n * n, 0);
    let mut rank = ints(n * n, 0);
    let mut s = seed;
    for i in 0..n {
        for j in 0..n {
            s = next(s);
            let k = i * n + s % (j + 1);
            pref[i * n + j] = pref[k];
            pref[k] = j;
            s = next(s);
            let p = i * n + s % (j + 1);
            rank[i * n + j] = rank[p];
            rank[p] = j;
        }
    }
    let mut mate = ints(n, -1);
    let mut cursor = ints(n, 0);
    for i in 0..n {
        let mut x = i;
        while x >= 0 {
            let y = pref[x * n + cursor[x]];
            cursor[x] += 1;
            let other = mate[y];
            if other < 0 || rank[y * n + x] < rank[y * n + other] {
                mate[y] = x;
                x = other;
            }
        }
    }
    digest(&mate, n)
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
        result = mix(result, case_stable_matching(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
