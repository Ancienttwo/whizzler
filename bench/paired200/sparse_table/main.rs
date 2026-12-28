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

fn hi(a: i64, b: i64) -> i64 {
    if a > b { a } else { b }
}

// Static range maxima via two overlapping blocks of equal power-of-two width.
fn case_sparse_table(seed: i64) -> i64 {
    let n = 8192;
    let mut t = ints(n * 14, 0);
    let mut log = ints(n + 1, 0);
    let mut s = seed;
    for i in 0..n {
        s = next(s);
        t[i] = s;
    }
    for i in 2..8193 {
        log[i] = log[i / 2] + 1;
    }
    for k in 1..14 {
        let width = 1 << k;
        let offset = (k - 1) * n;
        for j in 0..n - width + 1 {
            t[k * n + j] = hi(t[offset + j], t[offset + j + width / 2]);
        }
    }
    let mut h = 0;
    for _j in 0..16384 {
        s = next(s);
        let a = s % n;
        s = next(s);
        let len = 1 + s % (n - a);
        let k = log[len];
        h = mix(h, hi(t[k * n + a], t[k * n + a + len - (1 << k)]));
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
        result = mix(result, case_sparse_table(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
