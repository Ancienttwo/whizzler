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

// Three-state growth and fire on a torus. States are empty, tree and burning.
fn case_forest_fire(seed: i64) -> i64 {
    let w = 40;
    let n = w * w;
    let mut a = samples(seed, n, 2);
    let mut b = ints(n, 0);
    let mut s = next(seed);
    a[s % n] = 2;
    for _step in 0..96 {
        for i in 0..n {
            s = next(s);
            let x = i % w;
            if a[i] == 0 {
                b[i] = if s % 100 < 8 { 1 } else { 0 };
            } else if a[i] == 1 {
                let l = i - x + (x + w - 1) % w;
                let r = i - x + (x + 1) % w;
                let fire = a[l] == 2 || a[r] == 2 || a[(i + w) % n] == 2 || a[(i + n - w) % n] == 2;
                b[i] = if fire || s % 2000 == 0 { 2 } else { 1 };
            } else {
                b[i] = 0;
            }
        }
        for i in 0..n {
            a[i] = b[i];
        }
    }
    digest(&a, n)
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
        result = mix(result, case_forest_fire(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
