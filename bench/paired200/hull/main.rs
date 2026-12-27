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

fn turn(a: i64, b: i64, c: i64) -> i64 {
    let u = b / 65536 - a / 65536;
    let v = b % 65536 - a % 65536;
    u * (c % 65536 - a % 65536) - v * (c / 65536 - a / 65536)
}

// Monotone-chain convex hull, excluding collinear interior points.
fn case_hull(seed: i64) -> i64 {
    let n = 640;
    let mut p = samples(seed, n, 2147483647);
    for i in 1..n {
        let v = p[i];
        let mut j = i;
        while j > 0 && p[j - 1] > v {
            p[j] = p[j - 1];
            j -= 1;
        }
        p[j] = v;
    }
    let mut hull = ints(2 * n, 0);
    let mut len = 0;
    for i in 0..n {
        while len >= 2 && turn(hull[len - 2], hull[len - 1], p[i]) <= 0 {
            len -= 1;
        }
        hull[len] = p[i];
        len += 1;
    }
    let lower = len;
    for i in 1..n {
        let v = p[n - i - 1];
        while len > lower && turn(hull[len - 2], hull[len - 1], v) <= 0 {
            len -= 1;
        }
        hull[len] = v;
        len += 1;
    }
    digest(&hull, len - 1)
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
        result = mix(result, case_hull(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
