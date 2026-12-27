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

fn samples(seed: i64, n: i64, limit: i64) -> Ints {
    let mut a = ints(n, 0);
    let mut s = seed;
    for i in 0..n {
        s = next(s);
        a[i] = s % limit;
    }
    a
}

fn neighbor(p: i64, d: i64, n: i64) -> i64 {
    let x = p % n;
    let y = p / n;
    (x + 1 + n - d % 3) % n + n * ((y + 1 + n - d / 3) % n)
}

fn case_physarum(seed: i64) -> i64 {
    let mut p = samples(seed, 512, 4096);
    let mut dir = samples(next(seed), 512, 8);
    let mut trail = ints(4096, 0);
    let mut temp = ints(4096, 0);
    let mut order = ints(8, 0);
    for k in 0..8 {
        order[k] = if k < 3 {
            k
        } else if k == 3 {
            5
        } else if k < 7 {
            10 - k
        } else {
            3
        };
    }
    for _t in 0..48 {
        for i in 0..512 {
            let mut best = dir[i];
            for j in 0..2 {
                let d = (dir[i] + 7 + j * 2) % 8;
                if trail[neighbor(p[i], order[d], 64)] > trail[neighbor(p[i], order[best], 64)] {
                    best = d;
                }
            }
            dir[i] = best;
            p[i] = neighbor(p[i], order[best], 64);
            trail[p[i]] += 100;
        }
        for i in 0..4096 {
            let mut sum = 0;
            for j in 0..9 {
                sum += trail[neighbor(i, j, 64)];
            }
            temp[i] = sum / 10;
        }
        for i in 0..4096 {
            trail[i] = temp[i];
        }
    }
    digest(&trail, 4096)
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
        result = mix(result, case_physarum(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
