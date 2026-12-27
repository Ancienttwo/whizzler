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

// Johnson's rule for a two-machine flow shop.
fn case_flow_shop(seed: i64) -> i64 {
    let a = samples(seed, 640, 500);
    let b = samples(seed + 711, 640, 500);
    let mut used = ints(640, 0);
    let mut jobs = ints(640, 0);
    let mut l = 0;
    let mut r = 639;
    while l <= r {
        let mut k = 0;
        let mut best = 501;
        for j in 0..640 {
            if used[j] == 0 && lo(a[j], b[j]) < best {
                best = lo(a[j], b[j]);
                k = j;
            }
        }
        used[k] = 1;
        if a[k] < b[k] {
            jobs[l] = k;
            l += 1;
        } else {
            jobs[r] = k;
            r -= 1;
        }
    }
    let mut t = 0;
    let mut finish = 0;
    for i in 0..640 {
        t += a[jobs[i]] + 1;
        finish = hi(t, finish) + b[jobs[i]] + 1;
    }
    mix(finish, digest(&jobs, 640))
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
        result = mix(result, case_flow_shop(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
