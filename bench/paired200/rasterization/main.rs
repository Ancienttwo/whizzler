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
    if a < b {
        a
    } else {
        b
    }
}

fn hi(a: i64, b: i64) -> i64 {
    if a > b {
        a
    } else {
        b
    }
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

fn edge(a: i64, b: i64, x: i64, y: i64) -> i64 {
    (b % 128 - a % 128) * (y - a / 128) - (b / 128 - a / 128) * (x - a % 128)
}

fn case_rasterization(seed: i64) -> i64 {
    let p = samples(seed, 192, 16384);
    let mut a = ints(16384, 0);
    for t in 0..64 {
        let u = p[3 * t];
        let v = p[3 * t + 1];
        let w = p[3 * t + 2];
        for y in lo(u / 128, lo(v / 128, w / 128))..hi(u / 128, hi(v / 128, w / 128)) + 1 {
            for x in lo(u % 128, lo(v % 128, w % 128))..hi(u % 128, hi(v % 128, w % 128)) + 1 {
                let i = edge(u, v, x, y);
                let j = edge(v, w, x, y);
                let k = edge(w, u, x, y);
                if (i >= 0 && j >= 0 && k >= 0) || (i <= 0 && j <= 0 && k <= 0) {
                    a[128 * y + x] = t + 1;
                }
            }
        }
    }
    digest(&a, 16384)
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
        result = mix(result, case_rasterization(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
