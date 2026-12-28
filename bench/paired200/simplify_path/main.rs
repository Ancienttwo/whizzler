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

fn mag(a: i64) -> i64 {
    if a < 0 { -a } else { a }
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

// Iterative polyline simplification by distance from the line through endpoints.
fn case_simplify_path(seed: i64) -> i64 {
    let n = 8192;
    let mut y = samples(seed, n, 11);
    for i in 1..n {
        y[i] = y[i - 1] + y[i] - 5;
    }
    let mut keep = ints(n, 0);
    keep[0] = 1;
    keep[n - 1] = 1;
    let mut ends = ints(n, 0);
    ends[0] = n - 1;
    let mut depth = 1;
    let mut start = 0;
    while depth > 0 {
        let end = ends[depth - 1];
        let dx = end - start;
        let dy = y[end] - y[start];
        let mut split = start;
        let mut best = 0;
        for j in start + 1..end {
            let d = mag(dx * (y[j] - y[start]) - dy * (j - start));
            if d > best {
                best = d;
                split = j;
            }
        }
        if best * best > 16 * (dx * dx + dy * dy) {
            keep[split] = 1;
            ends[depth] = split;
            depth += 1;
        } else {
            start = end;
            depth -= 1;
        }
    }
    digest(&keep, n)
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
        result = mix(result, case_simplify_path(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
