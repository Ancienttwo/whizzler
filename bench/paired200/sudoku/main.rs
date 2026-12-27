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

fn sudoku(a: &mut Ints, i: i64) -> bool {
    if i == 81 {
        return true;
    }
    if a[i] > 0 {
        return sudoku(&mut *a, i + 1);
    }
    let mut used = 0;
    let base = i / 27 * 27 + i % 9 / 3 * 3;
    for j in 0..9 {
        used |= 1 << a[i / 9 * 9 + j];
        used |= 1 << a[i % 9 + 9 * j];
        used |= 1 << a[base + j / 3 * 9 + j % 3];
    }
    for v in 1..10 {
        if used & (1 << v) == 0 {
            a[i] = v;
            if sudoku(&mut *a, i + 1) {
                return true;
            }
            a[i] = 0;
        }
    }
    false
}

fn case_sudoku(seed: i64) -> i64 {
    let mut a = ints(81, 0);
    let mut s = seed;
    for i in 0..81 {
        s = next(s);
        if s % 3 == 0 {
            a[i] = 1 + (i % 9 + i / 9 * 3 + i / 27 + seed) % 9;
        }
    }
    if sudoku(&mut a, 0) {
        digest(&a, 81)
    } else {
        -1
    }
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
        result = mix(result, case_sudoku(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
