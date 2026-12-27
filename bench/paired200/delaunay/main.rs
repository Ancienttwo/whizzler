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

// Exhaustive empty circumcircle test, using integer determinants.
fn case_delaunay(seed: i64) -> i64 {
    let p = samples(seed, 96, 10000);
    let mut h = 0;
    for i in 0..48 {
        for j in i + 1..48 {
            for k in j + 1..48 {
                let a = p[2 * j] - p[2 * i];
                let b = p[2 * j + 1] - p[2 * i + 1];
                let c = p[2 * k] - p[2 * i];
                let d = p[2 * k + 1] - p[2 * i + 1];
                let det = a * d - b * c;
                let mut empty = det != 0;
                let u = d * (a * a + b * b) - b * (c * c + d * d);
                let v = a * (c * c + d * d) - c * (a * a + b * b);
                for t in 0..48 {
                    let x = p[2 * t] - p[2 * i];
                    let y = p[2 * t + 1] - p[2 * i + 1];
                    let q = (x * x + y * y) * det - x * u - y * v;
                    if (q < 0 && det > 0) || (q > 0 && det < 0) {
                        empty = false;
                        break;
                    }
                }
                if empty {
                    h = mix(h, i * 2304 + j * 48 + k);
                }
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
        result = mix(result, case_delaunay(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
