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

fn digest(a: &Ints, n: i64) -> i64 {
    let mut h = 0;
    for i in 0..n {
        h = mix(h, a[i]);
    }
    h
}

// Jobs arrive in nondecreasing finish order. Locate the last compatible job.
fn case_interval_profit(seed: i64) -> i64 {
    let mut end = ints(8193, 0);
    let mut best = ints(8193, 0);
    let mut s = seed;
    for i in 1..8193 {
        s = next(s);
        end[i] = end[i - 1] + 1 + s % 7;
        s = next(s);
        let start = hi(0, end[i] - 1 - s % 300);
        let mut l = 0;
        let mut r = i;
        while l + 1 < r {
            let m = (l + r) / 2;
            if end[m] <= start {
                l = m;
            } else {
                r = m;
            }
        }
        s = next(s);
        best[i] = hi(best[i - 1], best[l] + 1 + s % 700);
    }
    digest(&best, 8193)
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
        result = mix(result, case_interval_profit(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
