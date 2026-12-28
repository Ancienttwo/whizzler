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

// Streaming glob matcher. Token 4 consumes a symbol and token 5 consumes any span.
fn case_glob_match(seed: i64) -> i64 {
    let text = samples(seed, 8192, 4);
    let mut pat = samples(seed + 33, 24, 6);
    for i in 0..6 {
        pat[4 * i] = 5;
        pat[4 * i + 1] = 4;
    }
    let mut state = ints(25, 0);
    state[0] = 1;
    for j in 1..25 {
        if pat[j - 1] == 5 {
            state[j] = state[j - 1];
        }
    }
    let mut h = 0;
    for i in 0..8192 {
        let mut prior = state[0];
        for j in 1..25 {
            let last = state[j];
            let c = pat[j - 1];
            if c == 5 {
                state[j] = last | state[j - 1];
            } else if c == 4 || c == text[i] {
                state[j] = prior;
            } else {
                state[j] = 0;
            }
            prior = last;
        }
        h = mix(h, state[24] + 2 * state[12] + 4 * state[6]);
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
        result = mix(result, case_glob_match(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
