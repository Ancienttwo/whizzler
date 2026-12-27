# Paired 200 — Standalone Rust & Blood Benchmarks

200 deterministic compute workloads, each in its own self-contained folder with matched Rust (`main.rs`) and Blood (`src/<case>.blood`, `package.blood`) implementations and a `README.md`.

Every benchmark accepts `[seed] [repeat]` (defaults: `17 1`), folds consecutive seeds with the same 32-bit `mix` checksum, and prints `<checksum> <elapsed_ns>` so Rust + Whizzler, Rust + LLVM, and Blood can be compared bit-for-bit on any single workload or across an entire split.

## Quick start

Run from the repository root with Python 3.9+:

```sh
# List all 200 workloads (or filter by --suite A|B and --split tuning|validation)
python3 bench/paired200 --list

# Benchmark one workload across Rust + Whizzler, Rust + LLVM, and Blood
python3 bench/paired200 --case mandelbrot --trials 6
python3 bench/paired200 --case sandpile --seed 1 17 42 --repeat 8 --trials 6

# Verify bit-identical checksums across all 200 workloads
python3 bench/paired200 --verify-only --split all

# Run the 80 tuning workloads in Suite A or Suite B
python3 bench/paired200 --suite A --split tuning --trials 6
python3 bench/paired200 --suite B --split tuning --trials 6
```

The runner builds in temporary directories, enforces `WHIZZLER_STRICT=1` / `WHIZZLER_FALLBACK=forbid` for Whizzler, alternates execution order across trials, checks bit-identical checksums across engines, and prints median timings to stdout without writing any CSV files into the repository.

Each suite keeps an explicit **80 tuning / 20 validation** split (two held-out validation cases per category) to guard against overfitting compiler passes.

## Suite A (100 Workloads)

| IDs | Category | Tuning (8) | Validation (2) |
| --- | --- | --- | --- |
| 1–10 | Fractals | [`mandelbrot`](mandelbrot/), [`julia`](julia/), [`burning_ship`](burning_ship/), [`newton`](newton/), [`mandelbulb`](mandelbulb/), [`sierpinski`](sierpinski/), [`barnsley_fern`](barnsley_fern/), [`fractal_tree`](fractal_tree/) | [`koch_snowflake`](koch_snowflake/), [`dragon`](dragon/) |
| 11–20 | Swarms & Cellular Automata | [`boids`](boids/), [`murmuration`](murmuration/), [`particle_swarm`](particle_swarm/), [`bee_colony`](bee_colony/), [`firefly`](firefly/), [`physarum`](physarum/), [`vicsek`](vicsek/), [`game_of_life`](game_of_life/) | [`ant_colony`](ant_colony/), [`predator_prey`](predator_prey/) |
| 21–30 | Graphs | [`bfs`](bfs/), [`dfs`](dfs/), [`dijkstra`](dijkstra/), [`astar`](astar/), [`bidirectional_bfs`](bidirectional_bfs/), [`jump_point`](jump_point/), [`prim`](prim/), [`kruskal`](kruskal/) | [`bellman_ford`](bellman_ford/), [`floyd_warshall`](floyd_warshall/) |
| 31–40 | Recursion & Search | [`n_queens`](n_queens/), [`sudoku`](sudoku/), [`knights_tour`](knights_tour/), [`ackermann`](ackermann/), [`alpha_beta`](alpha_beta/), [`dancing_links`](dancing_links/), [`recursive_maze`](recursive_maze/), [`traveling_salesman`](traveling_salesman/) | [`hanoi`](hanoi/), [`fibonacci`](fibonacci/) |
| 41–50 | Physics | [`n_body`](n_body/), [`barnes_hut`](barnes_hut/), [`sph`](sph/), [`verlet_cloth`](verlet_cloth/), [`lattice_boltzmann`](lattice_boltzmann/), [`falling_sand`](falling_sand/), [`spring_mass`](spring_mass/), [`double_pendulum`](double_pendulum/) | [`molecular_dynamics`](molecular_dynamics/), [`particle_collision`](particle_collision/) |
| 51–60 | Graphics & Geometry | [`ray_tracing`](ray_tracing/), [`path_tracing`](path_tracing/), [`ray_marching`](ray_marching/), [`rasterization`](rasterization/), [`marching_cubes`](marching_cubes/), [`voronoi`](voronoi/), [`delaunay`](delaunay/), [`bvh`](bvh/) | [`perlin`](perlin/), [`simplex`](simplex/) |
| 61–70 | Sorting & Selection | [`quicksort`](quicksort/), [`merge_sort`](merge_sort/), [`heap_sort`](heap_sort/), [`timsort`](timsort/), [`bitonic_sort`](bitonic_sort/), [`shell_sort`](shell_sort/), [`quickselect`](quickselect/), [`binary_search`](binary_search/) | [`radix_sort`](radix_sort/), [`counting_sort`](counting_sort/) |
| 71–80 | Sequences & Dynamic Programming | [`levenshtein`](levenshtein/), [`lcs`](lcs/), [`smith_waterman`](smith_waterman/), [`needleman_wunsch`](needleman_wunsch/), [`dynamic_time_warping`](dynamic_time_warping/), [`kmp`](kmp/), [`aho_corasick`](aho_corasick/), [`boyer_moore`](boyer_moore/) | [`knapsack`](knapsack/), [`matrix_chain`](matrix_chain/) |
| 81–90 | Numerics & Linear Algebra | [`gemm`](gemm/), [`fft`](fft/), [`dct`](dct/), [`gaussian_elimination`](gaussian_elimination/), [`lu`](lu/), [`cholesky`](cholesky/), [`monte_carlo_pi`](monte_carlo_pi/), [`sieve`](sieve/) | [`jacobi`](jacobi/), [`gauss_seidel`](gauss_seidel/) |
| 91–100 | Image Processing & Terrain | [`gaussian_blur`](gaussian_blur/), [`sobel`](sobel/), [`canny`](canny/), [`median`](median/), [`flood_fill`](flood_fill/), [`seam_carving`](seam_carving/), [`wave_function_collapse`](wave_function_collapse/), [`hydraulic_erosion`](hydraulic_erosion/) | [`gray_scott`](gray_scott/), [`diamond_square`](diamond_square/) |

## Suite B (100 Workloads)

| IDs | Category | Tuning (8) | Validation (2) |
| --- | --- | --- | --- |
| 1–10 | Data Structures | [`fenwick`](fenwick/), [`segment_min`](segment_min/), [`disjoint_sets`](disjoint_sets/), [`window_max`](window_max/), [`open_counter`](open_counter/), [`rank_tree`](rank_tree/), [`event_heap`](event_heap/), [`sparse_table`](sparse_table/) | [`prefix_trie`](prefix_trie/), [`lru_cache`](lru_cache/) |
| 11–20 | Text & Compression | [`z_search`](z_search/), [`glob_match`](glob_match/), [`burrows_wheeler`](burrows_wheeler/), [`move_to_front`](move_to_front/), [`packbits`](packbits/), [`csv_scan`](csv_scan/), [`utf8_decode`](utf8_decode/), [`parenthesis_span`](parenthesis_span/) | [`manacher`](manacher/), [`lzss`](lzss/) |
| 21–30 | Networks | [`critical_path`](critical_path/), [`strong_components`](strong_components/), [`bipartite_matching`](bipartite_matching/), [`pagerank`](pagerank/), [`greedy_coloring`](greedy_coloring/), [`triangle_count`](triangle_count/), [`reachability`](reachability/), [`euler_circuit`](euler_circuit/) | [`bridges`](bridges/), [`max_flow`](max_flow/) |
| 31–40 | Planning & Scheduling | [`stable_matching`](stable_matching/), [`interval_profit`](interval_profit/), [`first_fit`](first_fit/), [`coin_change`](coin_change/), [`optimal_bst`](optimal_bst/), [`set_cover`](set_cover/), [`job_deadlines`](job_deadlines/), [`flow_shop`](flow_shop/) | [`hungarian`](hungarian/), [`rod_cut`](rod_cut/) |
| 41–50 | Markets & Backtesting | [`bollinger`](bollinger/), [`rsi`](rsi/), [`macd`](macd/), [`volume_bars`](volume_bars/), [`drawdown`](drawdown/), [`order_book`](order_book/), [`rolling_beta`](rolling_beta/), [`grid_strategies`](grid_strategies/) | [`trailing_stop`](trailing_stop/), [`fifo_pnl`](fifo_pnl/) |
| 51–60 | Signal Processing | [`fir`](fir/), [`biquad`](biquad/), [`resample`](resample/), [`pitch_lag`](pitch_lag/), [`goertzel`](goertzel/), [`echo_cancel`](echo_cancel/), [`compressor`](compressor/), [`reverb`](reverb/) | [`haar`](haar/), [`adpcm`](adpcm/) |
| 61–70 | Simulation & Control | [`traffic_ring`](traffic_ring/), [`sandpile`](sandpile/), [`epidemic`](epidemic/), [`diffusion_walk`](diffusion_walk/), [`ising`](ising/), [`coupled_phases`](coupled_phases/), [`queue_servers`](queue_servers/), [`pid_plant`](pid_plant/) | [`forest_fire`](forest_fire/), [`string_wave`](string_wave/) |
| 71–80 | Machine Learning | [`kmeans`](kmeans/), [`k_neighbors`](k_neighbors/), [`perceptron`](perceptron/), [`ridge_regression`](ridge_regression/), [`som`](som/), [`decision_stump`](decision_stump/), [`naive_bayes`](naive_bayes/), [`matrix_factor`](matrix_factor/) | [`dbscan`](dbscan/), [`viterbi`](viterbi/) |
| 81–90 | Numerical Methods | [`sparse_matvec`](sparse_matvec/), [`conjugate_gradient`](conjugate_gradient/), [`thomas`](thomas/), [`simpson`](simpson/), [`lorenz_rk4`](lorenz_rk4/), [`bisect_roots`](bisect_roots/), [`barycentric`](barycentric/), [`power_iteration`](power_iteration/) | [`householder_qr`](householder_qr/), [`natural_spline`](natural_spline/) |
| 91–100 | Computational Geometry | [`point_in_polygon`](point_in_polygon/), [`segment_intersections`](segment_intersections/), [`bezier_length`](bezier_length/), [`closest_pair`](closest_pair/), [`bresenham`](bresenham/), [`simplify_path`](simplify_path/), [`rotated_boxes`](rotated_boxes/), [`hough_lines`](hough_lines/) | [`hull`](hull/), [`line_clip`](line_clip/) |
