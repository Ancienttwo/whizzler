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

// Greedy set cover. Diagonal memberships guarantee coverage.
fn case_set_cover(seed: i64) -> i64 {
    let mut sets = samples(seed, 192 * 128, 12);
    let mut live = ints(128, 1);
    for j in 0..128 {
        sets[j * 128 + j] = 0;
    }
    let mut left = 128;
    let mut h = 0;
    while left > 0 {
        let mut pick = 0;
        let mut best = 0;
        for i in 0..192 {
            let mut score = 0;
            for j in 0..128 {
                if sets[i * 128 + j] == 0 {
                    score += live[j];
                }
            }
            if score > best {
                best = score;
                pick = i;
            }
        }
        for j in 0..128 {
            if sets[pick * 128 + j] == 0 {
                live[j] = 0;
            }
        }
        left -= best;
        h = mix(h, pick);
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
        result = mix(result, case_set_cover(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
