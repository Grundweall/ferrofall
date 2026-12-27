# Speed and accuracy

Measured on an Intel Core Ultra 5 225U (Arrow Lake, integrated GPU with 64 execution units at 2.0 GHz) with
15 GB of memory under Fedora 45 with Mesa 26.3.2, on mains power and with an otherwise idle desktop. Each row is
the middle one of three runs, whose step times differed by less than 1 % in 16 of the 19 rows and by 2.1 %
at most. CPU and GPU of a laptop share one power budget: with three CPU-heavy programs next to it, the GPU
fell to 350 MHz and the window from 16 steps per second to between 1 and 7. With all cores busy, the picture
stuttered as well.

`cargo run --release -- bench` prints the first three tables for the machine at hand in about three
minutes. Times are GPU milliseconds per complete step from timestamp queries, averaged over at least 3.5
seconds after a warm-up. Errors are |a − a_exact| / |a_exact| over eight random samples of 512 bodies, where
the exact forces are sums over all bodies.

| Bodies (`merger`) | sort | tree | walk | far | near | other | step | steps/s | median | 99 % |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 65,536 | 0.55 | 0.16 | 2.22 | 0.55 | 0.79 | 0.23 | 4.51 | 206.6 | 0.15 % | 2.1 % |
| 262,144 | 1.84 | 0.70 | 2.91 | 2.66 | 2.31 | 0.61 | 11.03 | 86.8 | 0.15 % | 1.4 % |
| 1,048,576 | 6.30 | 2.67 | 12.02 | 12.07 | 8.30 | 1.83 | 43.20 | 22.5 | 0.10 % | 0.59 % |
| 4,194,304 | 23.91 | 10.91 | 46.73 | 49.86 | 31.26 | 7.49 | 170.16 | 5.7 | 0.098 % | 0.44 % |
| 8,388,608 | 48.05 | 23.58 | 93.52 | 104.13 | 62.25 | 15.50 | 347.01 | 2.8 | 0.094 % | 0.42 % |
| 16,777,216 | 108.88 | 53.42 | 180.44 | 215.42 | 122.09 | 45.02 | 725.27 | 1.3 | 0.093 % | 0.37 % |

| Tolerance (`merger`, 1M) | sort | tree | walk | far | near | other | step | steps/s | median | 99 % |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 6.38 | 2.64 | 10.46 | 10.71 | 7.46 | 1.76 | 39.40 | 24.7 | 0.15 % | 0.81 % |
| 0.5 | 6.33 | 2.63 | 12.01 | 12.07 | 8.29 | 1.83 | 43.16 | 22.5 | 0.10 % | 0.59 % |
| 0.1 | 6.33 | 2.63 | 16.33 | 14.96 | 11.25 | 1.81 | 53.31 | 18.3 | 0.058 % | 0.41 % |
| 0.02 | 6.34 | 2.67 | 24.70 | 19.91 | 17.48 | 1.92 | 73.02 | 13.4 | 0.029 % | 0.19 % |
| 0.004 | 6.31 | 2.63 | 50.65 | 28.33 | 30.37 | 1.97 | 120.26 | 8.1 | 0.014 % | 0.097 % |
| 0.001 | 6.35 | 2.64 | 90.21 | 39.96 | 52.36 | 2.10 | 193.62 | 5.1 | 0.0069 % | 0.052 % |

| Scenario, 1M bodies | sort | tree | walk | far | near | other | step | steps/s | median | 99 % |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Galaxy merger | 6.32 | 2.63 | 12.03 | 12.10 | 8.34 | 1.84 | 43.27 | 22.5 | 0.10 % | 0.59 % |
| Disk galaxy | 6.30 | 2.63 | 13.01 | 13.10 | 8.43 | 1.84 | 45.31 | 21.4 | 0.12 % | 0.53 % |
| Compact group | 6.30 | 2.63 | 12.65 | 11.81 | 8.60 | 1.82 | 43.83 | 22.2 | 0.12 % | 0.81 % |
| Shell galaxy | 6.35 | 2.64 | 9.79 | 12.63 | 7.61 | 1.82 | 40.83 | 23.8 | 0.14 % | 1.4 % |
| Cosmic web | 6.22 | 2.64 | 36.13 | 15.50 | 14.30 | 2.34 | 77.14 | 12.7 | 0.051 % | 0.36 % |
| Cold collapse | 6.16 | 2.63 | 14.80 | 8.99 | 7.33 | 1.97 | 41.89 | 23.1 | 0.23 % | 1.4 % |
| Plummer sphere | 6.34 | 2.64 | 9.43 | 12.78 | 7.32 | 1.83 | 40.33 | 24.1 | 0.064 % | 0.57 % |

Largest energy error |ΔE / E₀| at any time during a run. For the comoving run it is the violation of
the Layzer–Irvine equation.

| Scenario | Bodies | Steps | Largest energy error |
|:---|---:|---:|---:|
| `merger` | 1,048,576 | 504 | 5.3 × 10⁻⁴ |
| `cosmic` | 131,072 | 400 | 3.2 × 10⁻⁴ |
| `collapse` | 262,144 | 692 | 5.7 × 10⁻³ |
| `plummer` | 262,144 | 1,004 | 1.0 × 10⁻⁴ |
| `spiral` | 262,144 | 1,500 | 3.4 × 10⁻⁴ |
| `shells` | 262,144 | 1,500 | 2.5 × 10⁻⁴ |
| `group` | 262,144 | 2,000 | 4.3 × 10⁻⁴ |
| `merger` | 262,144 | 2,804 | 8.5 × 10⁻⁴ |

[How it works](how-it-works.md) explains the method. [Back to the README](../README.md)
