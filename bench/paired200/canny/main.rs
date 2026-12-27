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

fn blur(a: &Ints) -> Ints {
    let mut b = ints(16384, 0);
    let mut c = ints(16384, 0);
    for y in 0..128 {
        for x in 1..127 {
            let i = y * 128 + x;
            b[i] = a[i - 1] + 2 * a[i] + a[i + 1];
        }
    }
    for i in 128..16256 {
        c[i] = (b[i - 128] + 2 * b[i] + b[i + 128]) / 16;
    }
    c
}

fn sobel(a: &Ints, dir: &mut Ints) -> Ints {
    let mut g = ints(16384, 0);
    for y in 1..127 {
        for x in 1..127 {
            let i = y * 128 + x;
            let u = a[i - 127] + 2 * a[i + 1] + a[i + 129] - a[i - 129] - 2 * a[i - 1] - a[i + 127];
            let v =
                a[i + 127] + 2 * a[i + 128] + a[i + 129] - a[i - 129] - 2 * a[i - 128] - a[i - 127];
            g[i] = u * u + v * v;
            dir[i] = if mag(v) * 1000 <= mag(u) * 414 {
                1
            } else if mag(u) * 1000 <= mag(v) * 414 {
                128
            } else if u * v > 0 {
                129
            } else {
                127
            };
        }
    }
    g
}

fn case_canny(seed: i64) -> i64 {
    let a = samples(seed, 16384, 256);
    let b = blur(&a);
    let mut dir = ints(16384, 1);
    let g = sobel(&b, &mut dir);
    let mut edge_map = ints(16384, 0);
    let mut q = ints(16384, 0);
    let mut head = 0;
    let mut tail = 0;
    for i in 129..16255 {
        let d = dir[i];
        if g[i] >= 10000 && g[i] >= g[i - d] && g[i] >= g[i + d] {
            edge_map[i] = 1;
            if g[i] >= 40000 {
                edge_map[i] = 2;
                q[tail] = i;
                tail += 1;
            }
        }
    }
    while head < tail {
        let i = q[head];
        head += 1;
        for j in 0..9 {
            let p = i + 128 * (j / 3 - 1) + j % 3 - 1;
            if edge_map[p] == 1 {
                edge_map[p] = 2;
                q[tail] = p;
                tail += 1;
            }
        }
    }
    for i in 0..16384 {
        edge_map[i] /= 2;
    }
    digest(&edge_map, 16384)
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
        result = mix(result, case_canny(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
