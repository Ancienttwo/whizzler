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

fn samples(seed: i64, n: i64, limit: i64) -> Ints {
    let mut a = ints(n, 0);
    let mut s = seed;
    for i in 0..n {
        s = next(s);
        a[i] = s % limit;
    }
    a
}

// Sort cyclic rotations by prefix doubling, then emit the last column.
fn case_burrows_wheeler(seed: i64) -> i64 {
    let n = 2048;
    let text = samples(seed, n, 8);
    let mut rank = ints(n, 0);
    let mut order = ints(n, 0);
    let mut count = ints(n, 0);
    for i in 0..n {
        count[text[i]] += 1;
        rank[i] = text[i];
    }
    for j in 1..8 {
        count[j] = count[j] + count[j - 1];
    }
    for j in 0..n {
        count[text[j]] -= 1;
        order[count[text[j]]] = j;
    }
    let mut span = 1;
    let mut tmp = ints(n, 0);
    let mut labels = ints(n, 0);
    while span < n {
        for j in 0..n {
            count[j] = 0;
        }
        for j in 0..n {
            count[rank[j]] += 1;
        }
        for j in 1..n {
            count[j] = count[j] + count[j - 1];
        }
        let mut j = n;
        while j > 0 {
            j -= 1;
            let k = (order[j] + n - span) % n;
            count[rank[k]] -= 1;
            tmp[count[rank[k]]] = k;
        }
        labels[tmp[0]] = 0;
        for j in 1..n {
            let a = tmp[j - 1];
            let b = tmp[j];
            labels[b] = labels[a];
            if rank[a] != rank[b] || rank[(a + span) % n] != rank[(b + span) % n] {
                labels[b] += 1;
            }
        }
        for j in 0..n {
            order[j] = tmp[j];
            rank[j] = labels[j];
        }
        span *= 2;
    }
    let mut h = 0;
    for i in 0..n {
        h = mix(h, text[(order[i] + n - 1) % n]);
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
        result = mix(result, case_burrows_wheeler(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
