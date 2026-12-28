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

fn real(v: i64) -> f64 {
    v as f64
}

fn bits(v: f64) -> i64 {
    v.to_bits() as i64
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

// Choose a feature and threshold by weighted Gini impurity.
fn case_decision_stump(seed: i64) -> i64 {
    let n = 8192;
    let x = samples(seed, 9 * n, 256);
    let mut hist = ints(512, 0);
    let mut best = real(n);
    let mut id = 0;
    for j in 0..8 {
        for k in 0..512 {
            hist[k] = 0;
        }
        let mut total = 0;
        for i in 0..n {
            let y = x[9 * i + 8] % 2;
            total += y;
            hist[x[9 * i + j] * 2 + y] += 1;
        }
        let mut count = 0;
        let mut positive = 0;
        for k in 0..255 {
            positive += hist[k * 2 + 1];
            count += hist[k * 2] + hist[k * 2 + 1];
            if count > 0 && count < n {
                let left = real(positive * (count - positive)) / real(count);
                let rest = total - positive;
                let score = left + real(rest * (n - count - rest)) / real(n - count);
                if score < best {
                    best = score;
                    id = j * 256 + k;
                }
            }
        }
    }
    mix(id, bits(best))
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
        result = mix(result, case_decision_stump(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
