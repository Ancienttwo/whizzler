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

// Bernoulli naive Bayes with Laplace smoothing.
fn case_naive_bayes(seed: i64) -> i64 {
    let data = samples(seed, 8192, 65536);
    let mut count = ints(2, 0);
    let mut hits = ints(30, 0);
    for i in 0..6144 {
        let label = data[i] % 2;
        count[label] += 1;
        for j in 0..15 {
            hits[label * 15 + j] += (data[i] >> (j + 1)) & 1;
        }
    }
    let mut h = 0;
    for i in 6144..8192 {
        let mut left = 0.0;
        for c in 0..2 {
            let mut prob = real(count[c] + 1) / 6146.0;
            for j in 0..15 {
                let p = real(hits[15 * c + j] + 1) / real(count[c] + 2);
                if ((data[i] >> (j + 1)) & 1) == 1 {
                    prob *= p;
                } else {
                    prob *= 1.0 - p;
                }
            }
            if c == 0 {
                left = prob;
            } else {
                h = mix(h, if prob > left { 1 } else { 0 });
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
        result = mix(result, case_naive_bayes(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
