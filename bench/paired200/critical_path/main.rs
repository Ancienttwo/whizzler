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

// Kahn traversal with earliest completion times on a seeded dependency DAG.
fn case_critical_path(seed: i64) -> i64 {
    let n = 256;
    let mut edge = ints(n * n, 0);
    let mut indeg = ints(n, 0);
    let mut finish = ints(n, 0);
    let mut q = ints(n, 0);
    let mut tail = 0;
    let mut s = seed;
    for i in 0..n {
        for j in i + 1..n {
            s = next(s);
            if s % 13 == 0 {
                edge[n * i + j] = 1 + s % 71;
                indeg[j] += 1;
            }
        }
        if indeg[i] == 0 {
            q[tail] = i;
            tail += 1;
        }
    }
    let mut head = 0;
    while head < tail {
        let v = q[head];
        head += 1;
        for u in v + 1..n {
            let w = edge[v * n + u];
            if w > 0 {
                finish[u] = hi(finish[u], finish[v] + w);
                indeg[u] -= 1;
                if indeg[u] == 0 {
                    q[tail] = u;
                    tail += 1;
                }
            }
        }
    }
    digest(&finish, n)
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
        result = mix(result, case_critical_path(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
