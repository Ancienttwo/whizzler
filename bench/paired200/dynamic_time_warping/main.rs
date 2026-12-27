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

fn samples(seed: i64, n: i64, limit: i64) -> Ints {
    let mut a = ints(n, 0);
    let mut s = seed;
    for i in 0..n {
        s = next(s);
        a[i] = s % limit;
    }
    a
}

// Rolling rows for edit distance, LCS, local and global alignment, and DTW.
fn align(seed: i64, mode: i64) -> i64 {
    let x = samples(seed, 512, 4);
    let y = samples(seed + 314159, 511, 4);
    let mut row = ints(512, 0);
    let mut best = 0;
    for j in 1..512 {
        if mode == 0 {
            row[j] = j;
        } else if mode == 3 {
            row[j] = -2 * j;
        } else if mode == 4 {
            row[j] = 100000;
        }
    }
    for i in 1..513 {
        let mut diagonal = row[0];
        if mode == 0 {
            row[0] = i;
        } else if mode == 3 {
            row[0] = -2 * i;
        } else if mode == 4 {
            row[0] = 100000;
        }
        for j in 1..512 {
            let old = row[j];
            let left = row[j - 1];
            let delta = mag(x[i - 1] - y[j - 1]);
            if mode == 0 {
                row[j] = lo(diagonal + lo(delta, 1), lo(old, left) + 1);
            } else if mode == 1 {
                row[j] = if delta == 0 {
                    diagonal + 1
                } else {
                    hi(old, left)
                };
            } else if mode == 4 {
                row[j] = delta + lo(diagonal, lo(old, left));
            } else {
                let score = if delta == 0 { 2 } else { -1 };
                let v = hi(diagonal + score, hi(old, left) - 2);
                row[j] = if mode == 2 { hi(0, v) } else { v };
                best = hi(best, row[j]);
            }
            diagonal = old;
        }
    }
    if mode == 2 {
        best
    } else {
        row[511]
    }
}

fn case_dynamic_time_warping(seed: i64) -> i64 {
    align(seed, 4)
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
        result = mix(result, case_dynamic_time_warping(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
