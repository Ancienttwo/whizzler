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

// Packed transitive closure with 32 vertices per word.
fn case_reachability(seed: i64) -> i64 {
    let mut rows = ints(2048, 0);
    let mut s = seed;
    for v in 0..256 {
        for _j in 0..3 {
            s = next(s);
            let u = s % 256;
            let p = v * 8 + u / 32;
            rows[p] = rows[p] | (1 << (u % 32));
        }
    }
    for k in 0..256 {
        for v in 0..256 {
            if (rows[v * 8 + k / 32] & (1 << (k % 32))) != 0 {
                for j in 0..8 {
                    rows[v * 8 + j] = rows[v * 8 + j] | rows[k * 8 + j];
                }
            }
        }
    }
    digest(&rows, 2048)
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
        result = mix(result, case_reachability(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
