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

// Query a hierarchy of bounding rectangles for overlapping leaves.
fn overlap(a: &Ints, node: i64, x: i64, y: i64) -> i64 {
    let i = node * 4;
    if x + 8 < a[i] || x > a[i + 1] || y + 8 < a[i + 2] || y > a[i + 3] {
        return 0;
    }
    if node >= 512 {
        return 1;
    }
    overlap(a, 2 * node, x, y) + overlap(a, 2 * node + 1, x, y)
}

fn case_bvh(seed: i64) -> i64 {
    let mut a = ints(4096, 0);
    let mut s = seed;
    for j in 0..512 {
        let i = (512 + j) * 4;
        s = next(s);
        a[i] = j * 2;
        a[i + 1] = j * 2 + 4;
        a[i + 2] = s % 1024;
        a[i + 3] = a[i + 2] + 4;
    }
    for j in 1..512 {
        let i = (512 - j) * 4;
        for k in 0..2 {
            a[i + 2 * k] = lo(a[2 * i + 2 * k], a[2 * i + 4 + 2 * k]);
            a[i + 2 * k + 1] = hi(a[2 * i + 2 * k + 1], a[2 * i + 5 + 2 * k]);
        }
    }
    let mut h = 0;
    for _t in 0..4096 {
        s = next(s);
        h = mix(h, overlap(&a, 1, s % 1024, s / 1024 % 1024));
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
        result = mix(result, case_bvh(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
