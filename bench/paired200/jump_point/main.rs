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
    if a < 0 {
        -a
    } else {
        a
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

// Four-way jump points. A horizontal scan also probes vertical rays.
fn jump(a: &Ints, start: i64, d: i64) -> i64 {
    let mut u = start;
    loop {
        let v = step4(u, d, 40);
        if !open_cell(a, v) {
            return -1;
        }
        if v == 1599 {
            return v;
        }
        for k in 0..2 {
            let side = (d + 1 + 2 * k) % 4;
            if !open_cell(a, step4(u, side, 40)) && open_cell(a, step4(v, side, 40)) {
                return v;
            }
            if d % 2 == 0 && jump(a, v, side) >= 0 {
                return v;
            }
        }
        u = v;
    }
}

fn path(seed: i64, mode: i64) -> i64 {
    let a = grid(seed);
    let mut g = ints(1600, 100000);
    let mut f = ints(1600, 100000);
    let mut closed = ints(1600, 0);
    g[0] = 0;
    f[0] = 0;
    loop {
        let mut u = -1;
        let mut best = 100000;
        for i in 0..1600 {
            if closed[i] == 0 && f[i] < best {
                u = i;
                best = f[i];
            }
        }
        if u < 0 || u == 1599 {
            break;
        }
        closed[u] = 1;
        for d in 0..4 {
            let v = if mode == 2 {
                jump(&a, u, d)
            } else {
                step4(u, d, 40)
            };
            if open_cell(&a, v) {
                let alt = g[u] + mag(u % 40 - v % 40) + mag(u / 40 - v / 40);
                if alt < g[v] {
                    g[v] = alt;
                    f[v] = alt;
                    if mode != 0 {
                        f[v] += 78 - v % 40 - v / 40;
                    }
                }
            }
        }
    }
    g[1599]
}

fn case_jump_point(seed: i64) -> i64 {
    path(seed, 2)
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
        result = mix(result, case_jump_point(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
