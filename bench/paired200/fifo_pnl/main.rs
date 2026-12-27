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

// Realized P&L on long-only inventory. Match partial lots oldest first.
fn case_fifo_pnl(seed: i64) -> i64 {
    let mut lots = ints(16384, 0);
    let mut qty = ints(16384, 0);
    let mut front = 0;
    let mut end = 0;
    let mut profit = 0;
    let mut s = seed;
    let mut h = 0;
    for _j in 0..16384 {
        s = next(s);
        let price = 10000 + s % 251;
        s = next(s);
        let mut size = 1 + s % 80;
        if s % 3 == 0 || front == end {
            lots[end] = price;
            qty[end] = size;
            end += 1;
        } else {
            while size > 0 && front < end {
                let fill = lo(qty[front], size);
                profit += fill * (price - lots[front]);
                qty[front] -= fill;
                size -= fill;
                if qty[front] == 0 {
                    front += 1;
                }
            }
            h = mix(h, profit);
        }
    }
    mix(h, end - front)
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
        result = mix(result, case_fifo_pnl(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
