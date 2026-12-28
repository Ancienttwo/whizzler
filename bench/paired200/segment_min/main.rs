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

fn samples(seed: i64, n: i64, limit: i64) -> Ints {
    let mut a = ints(n, 0);
    let mut s = seed;
    for i in 0..n {
        s = next(s);
        a[i] = s % limit;
    }
    a
}

fn case_segment_min(seed: i64) -> i64 {
    let n = 8192;
    let mut t = samples(seed, 2 * n, 1000000);
    let mut i = n - 1;
    while i > 0 {
        t[i] = lo(t[i * 2], t[i * 2 + 1]);
        i -= 1;
    }
    let mut s = next(seed);
    let mut h = 0;
    for _j in 0..8192 {
        s = next(s);
        let mut a = n + s % n;
        s = next(s);
        let mut b = lo(2 * n, a + 1 + s % 2048);
        let mut best = 1000000;
        while a < b {
            if a % 2 == 1 {
                best = lo(best, t[a]);
                a += 1;
            }
            if b % 2 == 1 {
                b -= 1;
                best = lo(best, t[b]);
            }
            a /= 2;
            b /= 2;
        }
        h = mix(h, best);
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
        result = mix(result, case_segment_min(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
