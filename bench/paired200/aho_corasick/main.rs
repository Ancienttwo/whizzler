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

fn case_aho_corasick(seed: i64) -> i64 {
    let a = samples(seed, 65536, 4);
    let mut go = ints(800, 0);
    let mut prefixes = ints(200, 0);
    let mut out = ints(200, 0);
    let mut queue = ints(200, 0);
    let mut n = 1;
    for p in 0..32 {
        let mut node = 0;
        for j in 0..6 {
            let e = 4 * node + a[6 * p + j];
            if go[e] == 0 {
                go[e] = n;
                n += 1;
            }
            node = go[e];
        }
        out[node] += 1;
    }
    let mut head = 0;
    let mut tail = 1;
    while head < tail {
        let u = queue[head];
        head += 1;
        for c in 0..4 {
            let v = go[4 * u + c];
            let fallback = go[4 * prefixes[u] + c];
            if v != 0 {
                if u != 0 {
                    prefixes[v] = fallback;
                    out[v] = out[v] + out[fallback];
                }
                queue[tail] = v;
                tail += 1;
            } else {
                go[4 * u + c] = fallback;
            }
        }
    }
    let mut state = 0;
    let mut h = 0;
    for i in 0..65536 {
        state = go[4 * state + a[i]];
        h += out[state];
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
        result = mix(result, case_aho_corasick(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
