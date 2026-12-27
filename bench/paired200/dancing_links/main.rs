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

// Exact cover of a strip by monomers and dominoes. Each row has one or
// two nodes. The first 5 slots per node store left, right, up, down, column.
fn cover(a: &mut Ints, c: i64, undo: bool) {
    let l = a[5 * c];
    let r = a[5 * c + 1];
    if undo {
        a[5 * l + 1] = c;
        a[5 * r] = c;
    } else {
        a[5 * l + 1] = r;
        a[5 * r] = l;
    }
    let dir = if undo { 2 } else { 3 };
    let mut i = a[5 * c + dir];
    while i != c {
        let j = a[5 * i + 1];
        if i != j {
            let u = a[5 * j + 2];
            let v = a[5 * j + 3];
            if undo {
                a[5 * u + 3] = j;
                a[5 * v + 2] = j;
            } else {
                a[5 * u + 3] = v;
                a[5 * v + 2] = u;
            }
        }
        i = a[5 * i + dir];
    }
}

fn dlx(a: &mut Ints) -> i64 {
    let c = a[1];
    if c == 0 {
        return 1;
    }
    cover(&mut *a, c, false);
    let mut i = a[5 * c + 3];
    let mut n = 0;
    while i != c {
        let j = a[5 * i + 1];
        let col = a[5 * j + 4];
        if j != i {
            cover(&mut *a, col, false);
        }
        n += dlx(&mut *a);
        if j != i {
            cover(&mut *a, col, true);
        }
        i = a[5 * i + 3];
    }
    cover(&mut *a, c, true);
    n
}

fn case_dancing_links(seed: i64) -> i64 {
    let n = 19 + seed % 3;
    let mut a = ints(5 * (4 * n + 1), 0);
    for i in 0..n + 1 {
        a[5 * i] = (i + n) % (n + 1);
        a[5 * i + 1] = (i + 1) % (n + 1);
        a[5 * i + 2] = i;
        a[5 * i + 3] = i;
    }
    let mut node = n + 1;
    for width in 1..3 {
        for start in 1..n + 2 - width {
            for j in 0..width {
                let c = start + j;
                let u = a[5 * c + 2];
                let v = node + j;
                a[5 * v + 1] = node + (j + 1) % width;
                a[5 * v + 2] = u;
                a[5 * v + 3] = c;
                a[5 * v + 4] = c;
                a[5 * u + 3] = v;
                a[5 * c + 2] = v;
            }
            node += width;
        }
    }
    dlx(&mut a)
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
        result = mix(result, case_dancing_links(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
