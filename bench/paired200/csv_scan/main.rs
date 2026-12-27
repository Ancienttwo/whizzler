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

// Build quoted fields including escaped double quotes and embedded delimiters.
fn case_csv_scan(seed: i64) -> i64 {
    let mut buf = ints(40960, 0);
    let mut p = 0;
    let mut s = seed;
    for f in 0..2048 {
        buf[p] = 34;
        p += 1;
        for _j in 0..8 {
            s = next(s);
            let c = 32 + s % 32;
            if c == 34 {
                buf[p] = 34;
                p += 1;
            }
            buf[p] = c;
            p += 1;
        }
        buf[p] = 34;
        buf[p + 1] = if f % 8 == 7 { 10 } else { 44 };
        p += 2;
    }
    let mut inside = 0;
    let mut i = 0;
    let mut h = 0;
    while i < p {
        let c = buf[i];
        i += 1;
        if c == 34 {
            if inside == 1 && i < p && buf[i] == 34 {
                i += 1;
                h = mix(h, 34);
            } else {
                inside = 1 - inside;
            }
        } else if inside == 0 && (c == 44 || c == 10) {
            h = mix(h, -c);
        } else {
            h = mix(h, c);
        }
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
        result = mix(result, case_csv_scan(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
