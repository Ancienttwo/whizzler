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

// Insert words over a four-symbol alphabet and count matching prefixes.
fn case_prefix_trie(seed: i64) -> i64 {
    let mut child = ints(4 * 32769, 0);
    let mut freq = ints(32769, 0);
    let mut used = 0;
    let mut s = seed;
    let mut h = 0;
    for word in 0..8192 {
        let mut v = 0;
        let len = if word < 4096 { 8 } else { 5 };
        for _j in 0..len {
            s = next(s);
            let p = v * 4 + s % 4;
            if word < 4096 && child[p] == 0 {
                used += 1;
                child[p] = used;
            }
            v = child[p];
            if v == 0 {
                break;
            }
            if word < 4096 {
                freq[v] += 1;
            }
        }
        if word >= 4096 {
            h = mix(h, freq[v]);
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
        result = mix(result, case_prefix_trie(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
