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

// Periodic events. Reschedule the earliest item and restore heap order.
fn case_event_heap(seed: i64) -> i64 {
    let mut heap = ints(512, 0);
    for i in 0..512 {
        heap[i] = i;
    }
    let periods = samples(seed, 512, 2000);
    let mut h = 0;
    for _j in 0..12000 {
        let v = heap[0];
        h = mix(h, v);
        let due = v + 512 * (periods[v % 512] + 1);
        let mut i = 0;
        while i < 256 {
            let mut c = 2 * i + 1;
            if c < 511 && heap[c + 1] < heap[c] {
                c += 1;
            }
            if heap[c] >= due {
                break;
            }
            heap[i] = heap[c];
            i = c;
        }
        heap[i] = due;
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
        result = mix(result, case_event_heap(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
