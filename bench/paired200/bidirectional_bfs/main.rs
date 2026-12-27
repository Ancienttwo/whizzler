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

fn grid(seed: i64) -> Ints {
    let mut a = samples(seed, 1600, 5);
    let gate = 1 + seed % 20;
    for row in 0..40 {
        a[row * 40] = 1;
        a[row * 40 + 39] = 1;
        a[row * 40 + gate] = 1;
    }
    for row in 0..40 {
        a[8 * 40 + row] = 1;
        a[24 * 40 + row] = 1;
        a[36 * 40 + row] = 1;
        a[16 * 40 + row] = 0;
        a[32 * 40 + row] = 0;
    }
    a[16 * 40 + 39] = 1;
    a[32 * 40 + gate] = 1;
    a
}

fn step4(i: i64, d: i64, n: i64) -> i64 {
    if d == 0 && i % n < n - 1 {
        return i + 1;
    }
    if d == 1 && i < n * n - n {
        return i + n;
    }
    if d == 2 && i % n > 0 {
        return i - 1;
    }
    if d == 3 && i >= n {
        return i - n;
    }
    -1
}

fn open_cell(a: &Ints, i: i64) -> bool {
    i >= 0 && a[i] != 0
}

fn case_bidirectional_bfs(seed: i64) -> i64 {
    let a = grid(seed);
    let mut q = ints(3200, 0);
    let mut g = ints(3200, -1);
    let mut tail = 2;
    let mut head = 0;
    q[1] = 3199;
    g[0] = 0;
    g[3199] = 0;
    while head < tail {
        let u = q[head];
        head += 1;
        let base = u / 1600 * 1600;
        for d in 0..4 {
            let v = step4(u % 1600, d, 40);
            if open_cell(&a, v) && g[base + v] < 0 {
                let other = g[1600 - base + v];
                if other >= 0 {
                    return g[u] + 1 + other;
                }
                g[base + v] = g[u] + 1;
                q[tail] = base + v;
                tail += 1;
            }
        }
    }
    -1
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
        result = mix(result, case_bidirectional_bfs(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
