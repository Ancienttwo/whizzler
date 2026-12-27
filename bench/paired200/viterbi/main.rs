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

// Maximum-score hidden-state path with traceback and integer log scores.
fn case_viterbi(seed: i64) -> i64 {
    let n = 2048;
    let obs = samples(seed, n, 16);
    let weights = samples(seed + 4, 192, 100);
    let mut path = ints(n * 8, 0);
    let mut a = ints(8, 0);
    let mut b = ints(8, 0);
    for j in 0..8 {
        a[j] = weights[64 + j * 16 + obs[0]];
    }
    for i in 1..n {
        for j in 0..8 {
            let mut best = -1;
            for k in 0..8 {
                let score = a[k] + weights[k * 8 + j];
                if score > best {
                    best = score;
                    path[i * 8 + j] = k;
                }
            }
            b[j] = best + weights[64 + j * 16 + obs[i]];
        }
        for j in 0..8 {
            a[j] = b[j];
        }
    }
    let mut id = 0;
    for j in 1..8 {
        if a[j] > a[id] {
            id = j;
        }
    }
    let mut h = a[id];
    let mut i = n - 1;
    while i > 0 {
        h = mix(h, id);
        id = path[i * 8 + id];
        i -= 1;
    }
    mix(h, id)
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
        result = mix(result, case_viterbi(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
