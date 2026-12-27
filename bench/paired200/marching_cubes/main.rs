struct Buffer<T>(Vec<T>);
type Ints = Buffer<i64>;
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

fn ints(n: i64, v: i64) -> Ints {
    Buffer(vec![v; n as usize])
}

fn floats(n: i64, v: f64) -> Floats {
    Buffer(vec![v; n as usize])
}

fn real(v: i64) -> f64 {
    v as f64
}

fn bits(v: f64) -> i64 {
    v.to_bits() as i64
}

// Split the bit pattern first so all intermediate products fit in i64.
fn mix(h: i64, v: i64) -> i64 {
    ((h * 1000003) ^ (v & 4294967295) ^ (((v >> 32) & 4294967295) * 65537)) & 4294967295
}

fn unit(s: i64) -> f64 {
    real(s) / 2147483647.0
}

// March a sphere. Link crossings on the six cube faces, then triangulate
// each contour as a fan. A separable quadratic has no checkerboard faces.
fn case_marching_cubes(seed: i64) -> i64 {
    let mut h = 0;
    let mut field = floats(8, 0.0);
    let mut links = ints(48, -1);
    let mut coord = ints(24, 0);
    for cell in 0..13824 {
        let mut count = 0;
        for j in 0..8 {
            let x = real(cell % 24 + j % 2) - 12.1;
            let y = real(cell / 24 % 24 + j / 2 % 2) - 12.2;
            let z = real(cell / 576 + j / 4) - 12.3;
            field[j] = x * x + y * y + z * z - 80.0 - unit(seed);
            if field[j] < 0.0 {
                count += 1;
            }
        }
        if count > 0 && count < 8 {
            for j in 0..48 {
                links[j] = -1;
            }
            for face in 0..6 {
                let mut prev = -1;
                for axis in 0..3 {
                    if axis != face / 2 {
                        for k in 0..2 {
                            let u = ((face % 2) << (face / 2)) + (k << (3 - axis - face / 2));
                            let v = u + (1 << axis);
                            if (field[u] < 0.0) != (field[v] < 0.0) {
                                let e = 8 * axis + u;
                                coord[e] =
                                    mix(24 * cell + e, bits(field[u] / (field[u] - field[v])));
                                if prev >= 0 {
                                    let a = if links[2 * e] < 0 { 2 * e } else { 2 * e + 1 };
                                    let b = if links[2 * prev] < 0 {
                                        2 * prev
                                    } else {
                                        2 * prev + 1
                                    };
                                    links[a] = prev;
                                    links[b] = e;
                                }
                                prev = e;
                            }
                        }
                    }
                }
            }
            for start in 0..24 {
                if links[2 * start] >= 0 {
                    let mut last = start;
                    let mut cur = links[2 * start];
                    links[2 * start] = -1;
                    while cur != start {
                        let j = if links[2 * cur] == last {
                            links[2 * cur + 1]
                        } else {
                            links[2 * cur]
                        };
                        if j != start {
                            h = mix(mix(mix(h, coord[start]), coord[cur]), coord[j]);
                        }
                        links[2 * cur] = -1;
                        last = cur;
                        cur = j;
                    }
                }
            }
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
        result = mix(result, case_marching_cubes(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
