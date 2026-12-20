# Mathematics

## Runtime estimate

One eligible source run supplies measured runtime `T₀`, worker count `N₀`, task slots per worker `s`, total successful-task runtime `W+F`, and first-wave warm-up estimate `F`. `W` is the task time after removing that warm-up. The supported extrapolation changes only worker count, keeping the executor layout, input, hardware and Spark settings comparable.

$$A=\frac{W}{s},\qquad B=T_0-\frac{A}{N_0},\qquad T(N)=B+\frac{A}{N}$$

Parallel work per worker is `A = W/s`. The fixed-time residual is `B = T₀ − A/N₀`. Tula computes `T(N) = B + A/N`, equivalently `T₀ + A(1/N − 1/N₀)`. The alternative treats first-wave warm-up as scalable work: `T′(N) = T₀ + (W+F)/s × (1/N − 1/N₀)`. The low and high of these two readings form a warm-up range, not a statistical interval. Tula rejects an incomplete or dynamically allocated run, a nonpositive slot count, or a negative residual when all task time is treated as work. Changes in task count, stragglers and cluster speed can still defeat either reading.

In the demo: `N₀=6`, `s=4`, `T₀=45.2 s`, `W≈352.2 task-s`, `F≈168.5 task-s`. Thus `A≈88.05 s`, `B≈30.52 s`, `T(4)≈52.5 s`, and `T′(4)≈56.0 s`. The default shuffle-heavy guard multiplies the range end by about `1.283`, giving `≈71.9 s`. This guard came from in-sample benchmark errors of a different stage estimator; it is neither a calibrated p95 nor a promise of meeting the limit.

## Cost and break-even

For a given billing basis, `rate(N) = (N × worker node-hour rate + master count × master node-hour rate)/3600`. Node rates include the configured platform fee. `billed(t) = max(t + overhead, minimum)`, so `cost(N,t) = rate(N) × billed(t)`. `window` uses zero overhead and minimum; `lifecycle` uses stated overhead and the price file's minimum; `window+min` applies the minimum to application runtime. A baseline is the median priced cost of eligible runs at the source configuration. Candidate cost is evaluated at the runtime range end. Estimated saving is baseline minus candidate cost. The runtime guard is used for the SLA check, and a candidate may lose its saving at guarded runtime.

For positive candidate rate, break-even runtime is `baseline_cost/rate(N) − overhead` if the billing minimum or overhead alone costs less than baseline. Saving requires runtime **strictly below** break-even; equality gives zero saving. The maximum affordable slowdown is break-even divided by the measured baseline runtime. An SLA passes at equality. With no binding minimum, the continuous economic optimum is `sqrt(A × master_rate/worker_rate / (B+overhead))` when its terms are positive. The billing minimum may move the optimum. Tula therefore enumerates the allowed integer counts and applies resource, guarded-SLA and cost checks, breaking exact cost ties by guarded runtime and then smaller change from the source count. The continuous optimum only explains the economics.

## Checking a prediction

A stored prediction retains its point estimate, range, guard, price source, billing label and baseline cost. The next ingested run of the same job and configuration that started after that prediction checks it. `accuracy` reports point error, whether the actual runtime fell in the range and guard, SLA outcome, and list-price savings where the price source and billing basis are comparable. One observed run is not a repeatability claim.
