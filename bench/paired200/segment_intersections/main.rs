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

fn lo(a: i64, b: i64) -> i64 {
    if a < b { a } else { b }
}

fn hi(a: i64, b: i64) -> i64 {
    if a > b { a } else { b }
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

// Count proper crossings of segments. Endpoint contacts are excluded.
fn case_segment_intersections(seed: i64) -> i64 {
    let n = 400;
    let p = samples(seed, 4 * n, 4096);
    let mut count = 0;
    for i in 0..n {
        let x = p[i * 4];
        let y = p[i * 4 + 1];
        let dx = p[i * 4 + 2] - x;
        let dy = p[i * 4 + 3] - y;
        for j in i + 1..n {
            let u = p[j * 4] - x;
            let v = p[j * 4 + 1] - y;
            let du = p[j * 4 + 2] - p[j * 4];
            let dv = p[j * 4 + 3] - p[j * 4 + 1];
            let det = dx * dv - dy * du;
            let a = u * dv - v * du;
            let b = u * dy - v * dx;
            if a > lo(0, det) && a < hi(0, det) && b > lo(0, det) && b < hi(0, det) {
                count += 1;
            }
        }
    }
    count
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
        result = mix(result, case_segment_intersections(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
