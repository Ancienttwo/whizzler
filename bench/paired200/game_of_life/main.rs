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

fn digest(a: &Ints, n: i64) -> i64 {
    let mut h = 0;
    for i in 0..n {
        h = mix(h, a[i]);
    }
    h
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

fn neighbor(p: i64, d: i64, n: i64) -> i64 {
    let x = p % n;
    let y = p / n;
    (x + 1 + n - d % 3) % n + n * ((y + 1 + n - d / 3) % n)
}

fn case_game_of_life(seed: i64) -> i64 {
    let mut a = samples(seed, 4096, 2);
    let mut b = ints(4096, 0);
    for _t in 0..48 {
        for i in 0..4096 {
            let mut n = 0;
            for d in 0..9 {
                if d != 4 {
                    n += a[neighbor(i, d, 64)];
                }
            }
            b[i] = if n == 3 || (n == 2 && a[i] == 1) {
                1
            } else {
                0
            };
        }
        for i in 0..4096 {
            a[i] = b[i];
        }
    }
    digest(&a, 4096)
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
        result = mix(result, case_game_of_life(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
