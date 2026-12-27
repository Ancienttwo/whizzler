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

fn hi(a: i64, b: i64) -> i64 {
    if a > b {
        a
    } else {
        b
    }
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

// Boyer-Moore with both bad-character and good-suffix shifts.
fn case_boyer_moore(seed: i64) -> i64 {
    let a = samples(seed, 65536, 4);
    let mut last = ints(4, -1);
    let mut shift = ints(7, 6);
    for j in 0..6 {
        last[a[j]] = j;
    }
    for j in 0..7 {
        for k in 1..7 {
            let mut ok = true;
            for t in hi(j, k)..6 {
                if a[t] != a[t - k] {
                    ok = false;
                }
            }
            if ok && (j <= k || a[j - 1] != a[j - 1 - k]) {
                shift[j] = k;
                break;
            }
        }
    }
    let mut i = 0;
    let mut h = 0;
    while i <= 65530 {
        let mut j = 6;
        while j > 0 && a[i + j - 1] == a[j - 1] {
            j -= 1;
        }
        if j == 0 {
            h = mix(h, i);
            i += shift[0];
        } else {
            i += hi(shift[j], j - 1 - last[a[i + j - 1]]);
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
        result = mix(result, case_boyer_moore(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
