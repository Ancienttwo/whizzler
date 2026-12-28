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

// Online top-five selection and majority vote for each query.
fn case_k_neighbors(seed: i64) -> i64 {
    let data = samples(seed, 3 * 1088, 1000);
    let mut d = ints(5, 0);
    let mut labels = ints(5, 0);
    let mut h = 0;
    for q in 1024..1088 {
        for k in 0..5 {
            d[k] = 2000001;
        }
        for i in 0..1024 {
            let x = data[3 * i] - data[3 * q];
            let y = data[3 * i + 1] - data[3 * q + 1];
            let score = x * x + y * y;
            let mut j = 5;
            while j > 0 && score < d[j - 1] {
                if j < 5 {
                    d[j] = d[j - 1];
                    labels[j] = labels[j - 1];
                }
                j -= 1;
            }
            if j < 5 {
                d[j] = score;
                labels[j] = data[3 * i + 2] % 2;
            }
        }
        let mut votes = 0;
        for j in 0..5 {
            votes += labels[j];
        }
        h = mix(h, votes / 3);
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
        result = mix(result, case_k_neighbors(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
