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

// Density-based clustering. Each point enters a flood queue at most once.
fn case_dbscan(seed: i64) -> i64 {
    let n = 448;
    let p = samples(seed, n * 2, 1000);
    let mut labels = ints(n, 0);
    let mut queue = ints(n, 0);
    let mut neighbors = ints(n, 0);
    let mut cluster = 0;
    for i in 0..n {
        if labels[i] == 0 {
            let mut front = 0;
            let mut size = 1;
            queue[0] = i;
            while front < size {
                let u = queue[front];
                front += 1;
                let mut count = 0;
                for j in 0..n {
                    let dx = p[2 * u] - p[2 * j];
                    let dy = p[2 * u + 1] - p[2 * j + 1];
                    if dx * dx + dy * dy <= 3600 {
                        neighbors[count] = j;
                        count += 1;
                    }
                }
                if count >= 6 {
                    if u == i {
                        cluster += 1;
                        labels[i] = cluster;
                    }
                    for k in 0..count {
                        let v = neighbors[k];
                        if labels[v] == 0 {
                            queue[size] = v;
                            size += 1;
                        }
                        if labels[v] <= 0 {
                            labels[v] = cluster;
                        }
                    }
                } else if u == i {
                    labels[i] = -1;
                }
            }
        }
    }
    mix(cluster, digest(&labels, n))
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
        result = mix(result, case_dbscan(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
