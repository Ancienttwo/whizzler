struct Buffer<T>(Vec<T>);
type Floats = Buffer<f64>;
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

fn floats(n: i64, v: f64) -> Floats {
    Buffer(vec![v; n as usize])
}

fn real(v: i64) -> f64 {
    v as f64
}

fn trunc(v: f64) -> i64 {
    v as i64
}

fn bits(v: f64) -> i64 {
    v.to_bits() as i64
}

fn root(v: f64) -> f64 {
    v.sqrt()
}

// Split the bit pattern first so all intermediate products fit in i64.
fn mix(h: i64, v: i64) -> i64 {
    ((h * 1000003) ^ (v & 4294967295) ^ (((v >> 32) & 4294967295) * 65537)) & 4294967295
}

fn next(s: i64) -> i64 {
    (s * 48271) % 2147483647
}

fn unit(s: i64) -> f64 {
    real(s) / 2147483647.0
}

fn fingerprint(a: &Floats, n: i64) -> i64 {
    let mut h = 0;
    for i in 0..n {
        h = mix(h, bits(a[i]));
    }
    h
}

fn noise(seed: i64, n: i64) -> Floats {
    let mut a = floats(n, 0.0);
    let mut s = seed;
    for i in 0..n {
        s = next(s);
        a[i] = unit(s);
    }
    a
}

// Unit masses in two dimensions. Accumulate the x and y accelerations.
fn gravity(acc: &mut Floats, i: i64, x: f64, y: f64, m: f64) {
    let r = x * x + y * y + 0.0001;
    let w = m / (r * root(r));
    acc[i] += x * w;
    acc[i + 1] += y * w;
}

// Implicit quadtree. Each node stores count and sums of both coordinates.
fn attract(tree: &Floats, node: i64, side: f64, x: f64, y: f64, acc: &mut Floats, i: i64) {
    let m = tree[3 * node];
    if m == 0.0 {
        return;
    }
    let dx = tree[3 * node + 1] / m - x;
    let dy = tree[3 * node + 2] / m - y;
    if m == 1.0 || side <= 0.0078125 || 4.0 * side * side < dx * dx + dy * dy {
        gravity(&mut *acc, i, dx, dy, m);
    } else {
        for j in 1..5 {
            attract(tree, 4 * node + j, side * 0.5, x, y, &mut *acc, i);
        }
    }
}

fn case_barnes_hut(seed: i64) -> i64 {
    let p = noise(seed, 4096);
    let mut tree = floats(65535, 0.0);
    let mut acc = floats(4096, 0.0);
    for i in 0..2048 {
        let mut x = p[2 * i];
        let mut y = p[2 * i + 1];
        let mut node = 0;
        for _level in 0..8 {
            tree[3 * node] += 1.0;
            tree[3 * node + 1] += p[2 * i];
            tree[3 * node + 2] += p[2 * i + 1];
            x *= 2.0;
            y *= 2.0;
            node = 4 * node + 1 + trunc(x) + 2 * trunc(y);
            x -= real(trunc(x));
            y -= real(trunc(y));
        }
    }
    for i in 0..2048 {
        attract(&tree, 0, 1.0, p[2 * i], p[2 * i + 1], &mut acc, 2 * i);
    }
    fingerprint(&acc, 4096)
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
        result = mix(result, case_barnes_hut(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
