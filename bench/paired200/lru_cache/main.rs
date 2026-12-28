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

// Intrusive list indexed by key. The sentinel is both the head and the tail link.
fn case_lru_cache(seed: i64) -> i64 {
    let mut prev = ints(1025, 0);
    let mut succ = ints(1025, 0);
    let mut live = ints(1025, 0);
    let mut n = 0;
    let mut s = seed;
    let mut h = 0;
    for _j in 0..20000 {
        s = next(s);
        let x = 1 + s % 1024;
        h = mix(h, live[x]);
        let mut remove = x;
        if live[x] == 0 {
            if n == 256 {
                remove = prev[0];
            } else {
                n += 1;
            }
        }
        if live[remove] != 0 {
            succ[prev[remove]] = succ[remove];
            prev[succ[remove]] = prev[remove];
            live[remove] = 0;
        }
        live[x] = 1;
        prev[x] = 0;
        succ[x] = succ[0];
        prev[succ[x]] = x;
        succ[0] = x;
    }
    mix(h, prev[0])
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
        result = mix(result, case_lru_cache(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
