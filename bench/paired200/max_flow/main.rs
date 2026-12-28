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

// Edmonds-Karp residual capacities.
fn case_max_flow(seed: i64) -> i64 {
    let mut cap = samples(seed, 4096, 100);
    for i in 0..4096 {
        cap[i] = hi(0, cap[i] - 84);
    }
    let mut prev = ints(64, -1);
    let mut q = ints(64, 0);
    let mut total = 0;
    loop {
        for i in 1..64 {
            prev[i] = -1;
        }
        prev[0] = 0;
        let mut head = 0;
        let mut end = 1;
        while head < end && prev[63] < 0 {
            let u = q[head];
            head += 1;
            for v in 1..64 {
                if prev[v] < 0 && cap[u * 64 + v] > 0 {
                    prev[v] = u;
                    q[end] = v;
                    end += 1;
                }
            }
        }
        if prev[63] < 0 {
            break;
        }
        let mut v = 63;
        let mut amount = 10000;
        while v > 0 {
            amount = lo(amount, cap[prev[v] * 64 + v]);
            v = prev[v];
        }
        total += amount;
        v = 63;
        while v > 0 {
            let u = prev[v];
            cap[u * 64 + v] -= amount;
            cap[v * 64 + u] += amount;
            v = u;
        }
    }
    mix(total, digest(&cap, 4096))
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
        result = mix(result, case_max_flow(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
