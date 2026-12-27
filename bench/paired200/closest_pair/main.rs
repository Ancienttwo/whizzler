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

// Closest pair under squared Euclidean distance, retaining the first tie.
fn case_closest_pair(seed: i64) -> i64 {
    let n = 640;
    let p = samples(seed, n * 2, 65536);
    let mut best = 8589934592;
    let mut id = 0;
    for i in 0..n {
        for j in i + 1..n {
            let x = p[2 * j] - p[2 * i];
            if x * x < best {
                let y = p[2 * j + 1] - p[2 * i + 1];
                let d = x * x + y * y;
                if d < best {
                    best = d;
                    id = i * n + j;
                }
            }
        }
    }
    mix(id, best)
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
        result = mix(result, case_closest_pair(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
