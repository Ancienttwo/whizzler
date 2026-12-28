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

// Online structures. Feed the query answers into the result as they are produced.
fn case_fenwick(seed: i64) -> i64 {
    let n = 16384;
    let mut tree = ints(n + 1, 0);
    let mut s = seed;
    let mut h = 0;
    for turn in 0..n {
        s = next(s);
        let mut i = s % n + 1;
        if turn % 3 == 2 {
            let mut sum = 0;
            while i > 0 {
                sum += tree[i];
                i -= i & -i;
            }
            h = mix(h, sum);
        } else {
            while i <= n {
                tree[i] += s % 101;
                i += i & -i;
            }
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
        result = mix(result, case_fenwick(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
