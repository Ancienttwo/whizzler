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

// Integer perceptron learning a tilted separating line.
fn case_perceptron(seed: i64) -> i64 {
    let x = samples(seed, 8192, 201);
    let mut a = 0;
    let mut b = 0;
    let mut c = 0;
    let mut h = 0;
    for _epoch in 0..12 {
        let mut misses = 0;
        for i in 0..4096 {
            let u = x[2 * i] - 100;
            let v = x[2 * i + 1] - 100;
            let label = if 3 * u - 2 * v >= 20 { 1 } else { -1 };
            if (a * u + b * v + c) * label <= 0 {
                a += u * label;
                b += v * label;
                c += label;
                misses += 1;
            }
        }
        h = mix(h, misses);
    }
    mix(mix(mix(h, a), b), c)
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
        result = mix(result, case_perceptron(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
