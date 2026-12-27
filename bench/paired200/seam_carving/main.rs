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
    if a < b {
        a
    } else {
        b
    }
}

fn hi(a: i64, b: i64) -> i64 {
    if a > b {
        a
    } else {
        b
    }
}

fn mag(a: i64) -> i64 {
    if a < 0 {
        -a
    } else {
        a
    }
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

fn case_seam_carving(seed: i64) -> i64 {
    let mut a = samples(seed, 16384, 256);
    let mut costs = ints(16384, 0);
    let mut prev = ints(16384, 0);
    for step in 0..16 {
        let w = 128 - step;
        for y in 0..128 {
            for x in 0..w {
                let i = y * 128 + x;
                let energy = mag(a[y * 128 + lo(x + 1, w - 1)] - a[y * 128 + hi(0, x - 1)])
                    + mag(a[lo(y + 1, 127) * 128 + x] - a[hi(0, y - 1) * 128 + x]);
                costs[i] = energy;
                if y > 0 {
                    let mut k = x;
                    for j in hi(0, x - 1)..lo(w, x + 2) {
                        if costs[(y - 1) * 128 + j] < costs[(y - 1) * 128 + k] {
                            k = j;
                        }
                    }
                    costs[i] = energy + costs[(y - 1) * 128 + k];
                    prev[i] = k;
                }
            }
        }
        let mut col = 0;
        for j in 1..w {
            if costs[16256 + j] < costs[16256 + col] {
                col = j;
            }
        }
        for k in 0..128 {
            let row = (127 - k) * 128;
            for x in col..w - 1 {
                a[row + x] = a[row + x + 1];
            }
            a[row + w - 1] = 0;
            col = prev[row + col];
        }
    }
    digest(&a, 16384)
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
        result = mix(result, case_seam_carving(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
