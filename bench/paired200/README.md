# Paired 200 — Rust vs Blood vs Whizzler

200 standalone compute benchmarks with identical Rust (`main.rs`) and Blood (`src/<name>.blood`) implementations, each in its own folder.

Measured single-threaded on Apple M4 Pro (`rustc 1.101.0 -Copt-level=3`, Blood `0.0.23 --release --opt 3`, Whizzler `v1.0.6` preview with zero LLVM fallbacks). Every benchmark produced bit-identical checksums across all three builds.

| Summary (200 benchmarks) | Rust time | Blood time | Whizzler time |
| --- | ---: | ---: | ---: |
| **Total median time** | 66.68 ms | 71.80 ms | **49.36 ms** |
| **Whizzler faster** | **195 / 200** (−26.0%) | **200 / 200** (−31.3%) | — |

## Run them yourself

```sh
python3 bench/paired200 --case mandelbrot --trials 6
python3 bench/paired200 --trials 6
python3 bench/paired200 --verify-only
```

## All 200 benchmarks

| Name | Rust time | Blood time | Whizzler time |
| --- | ---: | ---: | ---: |
| [`mandelbrot`](mandelbrot/) | 493.2 µs | 488.6 µs | **164.9 µs** |
| [`julia`](julia/) | 419.5 µs | 388.0 µs | **154.9 µs** |
| [`burning_ship`](burning_ship/) | 976.0 µs | 941.4 µs | **281.2 µs** |
| [`newton`](newton/) | 282.0 µs | 273.3 µs | **225.1 µs** |
| [`mandelbulb`](mandelbulb/) | 1,589.0 µs | 1,545.2 µs | **987.8 µs** |
| [`sierpinski`](sierpinski/) | 20.3 µs | 22.1 µs | **8.4 µs** |
| [`koch_snowflake`](koch_snowflake/) | 119.6 µs | 130.9 µs | **98.8 µs** |
| [`dragon`](dragon/) | 104.3 µs | 127.8 µs | **56.3 µs** |
| [`barnsley_fern`](barnsley_fern/) | 239.1 µs | 228.6 µs | **156.1 µs** |
| [`fractal_tree`](fractal_tree/) | 61.5 µs | 67.7 µs | **54.1 µs** |
| [`boids`](boids/) | 262.5 µs | 250.2 µs | **196.6 µs** |
| [`murmuration`](murmuration/) | 494.4 µs | 502.0 µs | **474.8 µs** |
| [`ant_colony`](ant_colony/) | 815.3 µs | 820.1 µs | **694.3 µs** |
| [`particle_swarm`](particle_swarm/) | 348.8 µs | 340.1 µs | **289.7 µs** |
| [`predator_prey`](predator_prey/) | 136.4 µs | 126.9 µs | **115.1 µs** |
| [`bee_colony`](bee_colony/) | 435.7 µs | 421.0 µs | **323.2 µs** |
| [`firefly`](firefly/) | 1,127.1 µs | 1,141.1 µs | **1,027.6 µs** |
| [`physarum`](physarum/) | 420.2 µs | 449.3 µs | **246.2 µs** |
| [`vicsek`](vicsek/) | 259.3 µs | 245.8 µs | **191.4 µs** |
| [`game_of_life`](game_of_life/) | 829.7 µs | 769.8 µs | **104.5 µs** |
| [`bfs`](bfs/) | 17.5 µs | 17.7 µs | **14.4 µs** |
| [`dfs`](dfs/) | 12.2 µs | 12.6 µs | **8.8 µs** |
| [`dijkstra`](dijkstra/) | 1,105.2 µs | 1,213.3 µs | **940.2 µs** |
| [`astar`](astar/) | 878.2 µs | 970.6 µs | **750.6 µs** |
| [`bidirectional_bfs`](bidirectional_bfs/) | 17.9 µs | 20.1 µs | **17.2 µs** |
| [`bellman_ford`](bellman_ford/) | 36.6 µs | 44.4 µs | **35.0 µs** |
| [`floyd_warshall`](floyd_warshall/) | 170.8 µs | 295.1 µs | **81.9 µs** |
| [`jump_point`](jump_point/) | 619.2 µs | 685.9 µs | **500.5 µs** |
| [`prim`](prim/) | 67.9 µs | 69.1 µs | **39.5 µs** |
| [`kruskal`](kruskal/) | 66.5 µs | 68.5 µs | **35.8 µs** |
| [`n_queens`](n_queens/) | 377.8 µs | 429.7 µs | **0.0 µs** |
| [`sudoku`](sudoku/) | 478.6 µs | 636.4 µs | **457.0 µs** |
| [`hanoi`](hanoi/) | 104.1 µs | 91.4 µs | **85.5 µs** |
| [`knights_tour`](knights_tour/) | 9,886.9 µs | 9,014.1 µs | **8,359.8 µs** |
| [`fibonacci`](fibonacci/) | 114.6 µs | 147.8 µs | **94.3 µs** |
| [`ackermann`](ackermann/) | 248.8 µs | 278.6 µs | **0.0 µs** |
| [`alpha_beta`](alpha_beta/) | 155.0 µs | 184.3 µs | **131.8 µs** |
| [`dancing_links`](dancing_links/) | 283.4 µs | 343.4 µs | **212.1 µs** |
| [`recursive_maze`](recursive_maze/) | 20.8 µs | 23.8 µs | **17.9 µs** |
| [`traveling_salesman`](traveling_salesman/) | 143.2 µs | 143.8 µs | **143.1 µs** |
| [`n_body`](n_body/) | 586.8 µs | 637.5 µs | **295.7 µs** |
| [`barnes_hut`](barnes_hut/) | 1,588.0 µs | 1,647.3 µs | **1,564.4 µs** |
| [`sph`](sph/) | 420.2 µs | 407.9 µs | **329.8 µs** |
| [`verlet_cloth`](verlet_cloth/) | 1,079.0 µs | 1,135.5 µs | **1,031.6 µs** |
| [`lattice_boltzmann`](lattice_boltzmann/) | 264.9 µs | 267.6 µs | **235.2 µs** |
| [`molecular_dynamics`](molecular_dynamics/) | 125.4 µs | 151.6 µs | **113.7 µs** |
| [`falling_sand`](falling_sand/) | 186.9 µs | 170.4 µs | **132.4 µs** |
| [`spring_mass`](spring_mass/) | 44.4 µs | 38.7 µs | **34.0 µs** |
| [`double_pendulum`](double_pendulum/) | 413.5 µs | 417.8 µs | **413.3 µs** |
| [`particle_collision`](particle_collision/) | 298.6 µs | 182.7 µs | **144.1 µs** |
| [`ray_tracing`](ray_tracing/) | **588.3 µs** | 609.7 µs | 589.6 µs |
| [`path_tracing`](path_tracing/) | 1,420.8 µs | 1,480.8 µs | **1,380.4 µs** |
| [`ray_marching`](ray_marching/) | 1,249.7 µs | 1,335.6 µs | **882.3 µs** |
| [`rasterization`](rasterization/) | 234.3 µs | 493.2 µs | **230.0 µs** |
| [`marching_cubes`](marching_cubes/) | 112.5 µs | 100.8 µs | **97.2 µs** |
| [`perlin`](perlin/) | 71.6 µs | 146.9 µs | **35.7 µs** |
| [`simplex`](simplex/) | 121.4 µs | 144.5 µs | **119.3 µs** |
| [`voronoi`](voronoi/) | 781.8 µs | 930.2 µs | **722.7 µs** |
| [`delaunay`](delaunay/) | 186.1 µs | 254.3 µs | **171.0 µs** |
| [`bvh`](bvh/) | 267.7 µs | 299.6 µs | **256.1 µs** |
| [`quicksort`](quicksort/) | 305.8 µs | 304.4 µs | **282.2 µs** |
| [`merge_sort`](merge_sort/) | 398.1 µs | 396.1 µs | **263.5 µs** |
| [`heap_sort`](heap_sort/) | 198.1 µs | 255.8 µs | **187.0 µs** |
| [`radix_sort`](radix_sort/) | 51.1 µs | 52.1 µs | **33.3 µs** |
| [`timsort`](timsort/) | 313.7 µs | 312.6 µs | **231.5 µs** |
| [`bitonic_sort`](bitonic_sort/) | 789.4 µs | 917.2 µs | **512.3 µs** |
| [`shell_sort`](shell_sort/) | 600.6 µs | 570.7 µs | **557.0 µs** |
| [`counting_sort`](counting_sort/) | 106.8 µs | 108.5 µs | **86.3 µs** |
| [`quickselect`](quickselect/) | 74.7 µs | 73.4 µs | **57.6 µs** |
| [`binary_search`](binary_search/) | 65.8 µs | 67.2 µs | **51.2 µs** |
| [`levenshtein`](levenshtein/) | 325.8 µs | 333.4 µs | **224.8 µs** |
| [`lcs`](lcs/) | 195.2 µs | 326.1 µs | **153.1 µs** |
| [`smith_waterman`](smith_waterman/) | 530.6 µs | 546.3 µs | **470.5 µs** |
| [`needleman_wunsch`](needleman_wunsch/) | 525.4 µs | 544.4 µs | **326.2 µs** |
| [`dynamic_time_warping`](dynamic_time_warping/) | 325.2 µs | 336.0 µs | **197.4 µs** |
| [`knapsack`](knapsack/) | 157.5 µs | 269.6 µs | **59.8 µs** |
| [`matrix_chain`](matrix_chain/) | 251.4 µs | 293.9 µs | **202.8 µs** |
| [`kmp`](kmp/) | 347.6 µs | 357.6 µs | **268.4 µs** |
| [`aho_corasick`](aho_corasick/) | 297.1 µs | 314.3 µs | **165.4 µs** |
| [`boyer_moore`](boyer_moore/) | 307.4 µs | 296.3 µs | **171.2 µs** |
| [`gemm`](gemm/) | 133.5 µs | 151.3 µs | **99.0 µs** |
| [`fft`](fft/) | 68.0 µs | 86.3 µs | **54.9 µs** |
| [`dct`](dct/) | 207.0 µs | 479.3 µs | **198.8 µs** |
| [`gaussian_elimination`](gaussian_elimination/) | 137.9 µs | 152.7 µs | **115.4 µs** |
| [`lu`](lu/) | 176.8 µs | 151.0 µs | **128.1 µs** |
| [`cholesky`](cholesky/) | 197.8 µs | 211.1 µs | **144.0 µs** |
| [`jacobi`](jacobi/) | 141.4 µs | 173.1 µs | **135.0 µs** |
| [`gauss_seidel`](gauss_seidel/) | 701.6 µs | 1,879.7 µs | **657.5 µs** |
| [`monte_carlo_pi`](monte_carlo_pi/) | 1,182.3 µs | 1,708.3 µs | **221.3 µs** |
| [`sieve`](sieve/) | 229.7 µs | 186.1 µs | **107.3 µs** |
| [`gaussian_blur`](gaussian_blur/) | 80.4 µs | 93.4 µs | **61.0 µs** |
| [`sobel`](sobel/) | 178.4 µs | 233.8 µs | **173.6 µs** |
| [`canny`](canny/) | 298.6 µs | 362.2 µs | **294.4 µs** |
| [`median`](median/) | 648.0 µs | 682.2 µs | **157.9 µs** |
| [`flood_fill`](flood_fill/) | 148.2 µs | 173.0 µs | **136.3 µs** |
| [`seam_carving`](seam_carving/) | 615.9 µs | 1,379.0 µs | **566.2 µs** |
| [`gray_scott`](gray_scott/) | 406.3 µs | 348.9 µs | **288.0 µs** |
| [`wave_function_collapse`](wave_function_collapse/) | 546.5 µs | 544.9 µs | **393.5 µs** |
| [`hydraulic_erosion`](hydraulic_erosion/) | 840.3 µs | 620.8 µs | **580.0 µs** |
| [`diamond_square`](diamond_square/) | 286.4 µs | 284.7 µs | **166.2 µs** |
| [`fenwick`](fenwick/) | 205.1 µs | 203.6 µs | **187.0 µs** |
| [`segment_min`](segment_min/) | 443.5 µs | 432.7 µs | **384.3 µs** |
| [`prefix_trie`](prefix_trie/) | 199.3 µs | 200.0 µs | **149.2 µs** |
| [`disjoint_sets`](disjoint_sets/) | 151.8 µs | 153.9 µs | **112.5 µs** |
| [`window_max`](window_max/) | 143.0 µs | 144.7 µs | **118.2 µs** |
| [`open_counter`](open_counter/) | 182.6 µs | 181.6 µs | **159.3 µs** |
| [`lru_cache`](lru_cache/) | 102.6 µs | 107.6 µs | **87.7 µs** |
| [`rank_tree`](rank_tree/) | 493.7 µs | 507.8 µs | **476.5 µs** |
| [`event_heap`](event_heap/) | 173.2 µs | 172.5 µs | **162.0 µs** |
| [`sparse_table`](sparse_table/) | 154.1 µs | 156.1 µs | **113.3 µs** |
| [`z_search`](z_search/) | 238.3 µs | 235.6 µs | **152.9 µs** |
| [`manacher`](manacher/) | 139.9 µs | 143.8 µs | **99.7 µs** |
| [`glob_match`](glob_match/) | 146.9 µs | 136.1 µs | **64.3 µs** |
| [`burrows_wheeler`](burrows_wheeler/) | **65.2 µs** | 107.0 µs | 66.7 µs |
| [`lzss`](lzss/) | 483.0 µs | 568.9 µs | **457.9 µs** |
| [`move_to_front`](move_to_front/) | 221.8 µs | 226.3 µs | **197.6 µs** |
| [`packbits`](packbits/) | 143.7 µs | 143.1 µs | **112.2 µs** |
| [`csv_scan`](csv_scan/) | 77.7 µs | 77.4 µs | **54.4 µs** |
| [`utf8_decode`](utf8_decode/) | 202.0 µs | 208.3 µs | **179.3 µs** |
| [`parenthesis_span`](parenthesis_span/) | 98.5 µs | 99.9 µs | **69.4 µs** |
| [`critical_path`](critical_path/) | 152.1 µs | 147.6 µs | **101.3 µs** |
| [`strong_components`](strong_components/) | 275.9 µs | 273.6 µs | **149.3 µs** |
| [`bridges`](bridges/) | 258.0 µs | 278.7 µs | **140.1 µs** |
| [`bipartite_matching`](bipartite_matching/) | 79.2 µs | 79.0 µs | **74.5 µs** |
| [`max_flow`](max_flow/) | 49.4 µs | 52.4 µs | **48.8 µs** |
| [`pagerank`](pagerank/) | 66.2 µs | 64.7 µs | **59.2 µs** |
| [`greedy_coloring`](greedy_coloring/) | 230.5 µs | 238.6 µs | **107.2 µs** |
| [`triangle_count`](triangle_count/) | 226.9 µs | 235.8 µs | **172.3 µs** |
| [`reachability`](reachability/) | 82.4 µs | 56.2 µs | **46.2 µs** |
| [`euler_circuit`](euler_circuit/) | 201.0 µs | 219.0 µs | **189.4 µs** |
| [`stable_matching`](stable_matching/) | 167.5 µs | 168.0 µs | **63.8 µs** |
| [`hungarian`](hungarian/) | **292.7 µs** | 328.2 µs | 302.1 µs |
| [`interval_profit`](interval_profit/) | 236.2 µs | 229.7 µs | **201.2 µs** |
| [`first_fit`](first_fit/) | 155.5 µs | 155.9 µs | **152.2 µs** |
| [`coin_change`](coin_change/) | 131.8 µs | 132.1 µs | **125.9 µs** |
| [`rod_cut`](rod_cut/) | 88.4 µs | 155.5 µs | **71.6 µs** |
| [`optimal_bst`](optimal_bst/) | 58.4 µs | 95.7 µs | **49.5 µs** |
| [`set_cover`](set_cover/) | 346.8 µs | 350.1 µs | **83.9 µs** |
| [`job_deadlines`](job_deadlines/) | 152.4 µs | 207.4 µs | **149.6 µs** |
| [`flow_shop`](flow_shop/) | 289.6 µs | 293.8 µs | **254.6 µs** |
| [`bollinger`](bollinger/) | 45.1 µs | 45.7 µs | **31.6 µs** |
| [`rsi`](rsi/) | 66.6 µs | 66.3 µs | **51.4 µs** |
| [`macd`](macd/) | 52.1 µs | 51.9 µs | **33.7 µs** |
| [`volume_bars`](volume_bars/) | 116.7 µs | 114.9 µs | **86.7 µs** |
| [`drawdown`](drawdown/) | 105.6 µs | 105.9 µs | **40.8 µs** |
| [`trailing_stop`](trailing_stop/) | 114.0 µs | 115.6 µs | **50.2 µs** |
| [`fifo_pnl`](fifo_pnl/) | 173.0 µs | 173.0 µs | **157.6 µs** |
| [`order_book`](order_book/) | 238.6 µs | 238.1 µs | **213.5 µs** |
| [`rolling_beta`](rolling_beta/) | 130.8 µs | 144.3 µs | **63.0 µs** |
| [`grid_strategies`](grid_strategies/) | **255.3 µs** | 271.7 µs | 257.3 µs |
| [`fir`](fir/) | 80.4 µs | 108.2 µs | **36.3 µs** |
| [`biquad`](biquad/) | 114.3 µs | 111.8 µs | **75.8 µs** |
| [`resample`](resample/) | 49.3 µs | 46.9 µs | **28.3 µs** |
| [`pitch_lag`](pitch_lag/) | 73.3 µs | 74.5 µs | **51.1 µs** |
| [`haar`](haar/) | 81.2 µs | 82.2 µs | **54.6 µs** |
| [`goertzel`](goertzel/) | 378.3 µs | 365.0 µs | **354.2 µs** |
| [`adpcm`](adpcm/) | 162.9 µs | 190.0 µs | **143.9 µs** |
| [`echo_cancel`](echo_cancel/) | 131.9 µs | 137.2 µs | **126.8 µs** |
| [`compressor`](compressor/) | 159.2 µs | 110.4 µs | **76.1 µs** |
| [`reverb`](reverb/) | 94.1 µs | 85.7 µs | **48.1 µs** |
| [`traffic_ring`](traffic_ring/) | 69.7 µs | 101.6 µs | **48.2 µs** |
| [`sandpile`](sandpile/) | 147.4 µs | 177.0 µs | **81.8 µs** |
| [`forest_fire`](forest_fire/) | 548.7 µs | 526.1 µs | **510.4 µs** |
| [`epidemic`](epidemic/) | 99.6 µs | 148.5 µs | **87.3 µs** |
| [`diffusion_walk`](diffusion_walk/) | 1,187.0 µs | 1,777.9 µs | **461.1 µs** |
| [`ising`](ising/) | 1,720.0 µs | 1,738.4 µs | **1,291.5 µs** |
| [`coupled_phases`](coupled_phases/) | 116.1 µs | 124.9 µs | **109.0 µs** |
| [`queue_servers`](queue_servers/) | 357.5 µs | 346.9 µs | **172.6 µs** |
| [`pid_plant`](pid_plant/) | 100.2 µs | 111.0 µs | **98.3 µs** |
| [`string_wave`](string_wave/) | 63.1 µs | 56.1 µs | **52.0 µs** |
| [`kmeans`](kmeans/) | 60.6 µs | 60.9 µs | **55.3 µs** |
| [`k_neighbors`](k_neighbors/) | 57.8 µs | 81.3 µs | **49.4 µs** |
| [`perceptron`](perceptron/) | 71.8 µs | 118.0 µs | **54.0 µs** |
| [`ridge_regression`](ridge_regression/) | 47.6 µs | 56.1 µs | **38.1 µs** |
| [`som`](som/) | 211.3 µs | 200.9 µs | **133.2 µs** |
| [`decision_stump`](decision_stump/) | 278.0 µs | 280.3 µs | **126.5 µs** |
| [`dbscan`](dbscan/) | 110.5 µs | 186.0 µs | **100.8 µs** |
| [`viterbi`](viterbi/) | 124.3 µs | 134.0 µs | **107.5 µs** |
| [`naive_bayes`](naive_bayes/) | **58.5 µs** | 85.9 µs | 58.9 µs |
| [`matrix_factor`](matrix_factor/) | 96.1 µs | 121.1 µs | **95.5 µs** |
| [`sparse_matvec`](sparse_matvec/) | 277.9 µs | 276.8 µs | **147.0 µs** |
| [`conjugate_gradient`](conjugate_gradient/) | 102.9 µs | 112.7 µs | **98.6 µs** |
| [`thomas`](thomas/) | 130.1 µs | 130.8 µs | **80.8 µs** |
| [`householder_qr`](householder_qr/) | 44.6 µs | 45.0 µs | **24.5 µs** |
| [`natural_spline`](natural_spline/) | 33.3 µs | 33.0 µs | **28.6 µs** |
| [`simpson`](simpson/) | 95.2 µs | 111.5 µs | **32.1 µs** |
| [`lorenz_rk4`](lorenz_rk4/) | 155.9 µs | 151.1 µs | **142.7 µs** |
| [`bisect_roots`](bisect_roots/) | 427.5 µs | 415.0 µs | **106.3 µs** |
| [`barycentric`](barycentric/) | 90.1 µs | 89.1 µs | **78.6 µs** |
| [`power_iteration`](power_iteration/) | 73.0 µs | 72.5 µs | **37.3 µs** |
| [`point_in_polygon`](point_in_polygon/) | 112.2 µs | 89.5 µs | **78.5 µs** |
| [`hull`](hull/) | 43.2 µs | 41.9 µs | **40.9 µs** |
| [`segment_intersections`](segment_intersections/) | 478.7 µs | 489.8 µs | **130.7 µs** |
| [`line_clip`](line_clip/) | 318.0 µs | 248.1 µs | **172.2 µs** |
| [`bezier_length`](bezier_length/) | 68.5 µs | 66.9 µs | **64.0 µs** |
| [`closest_pair`](closest_pair/) | 65.3 µs | 99.7 µs | **47.6 µs** |
| [`bresenham`](bresenham/) | 269.4 µs | 294.4 µs | **237.0 µs** |
| [`simplify_path`](simplify_path/) | 108.9 µs | 218.9 µs | **95.2 µs** |
| [`rotated_boxes`](rotated_boxes/) | 159.8 µs | 146.5 µs | **131.7 µs** |
| [`hough_lines`](hough_lines/) | 196.2 µs | 224.6 µs | **189.8 µs** |
