## Performance baselines

label: perf-a (testdata/perf.a.json)
model: model-a (model-a-instruct) engine=goinfer-cpu engine_version=v0.27.0 quant=Q8_0 runtime=test-runtime os=linux/amd64 date=2026-01-01T00:00:00Z
hardware: Example CPU, 8 cores, 16.0 GiB, gpu=none
loadavg: 1.00/2.00/3.00 -> 1.50/2.00/3.00 shared_host=true
config: {"backend":"cpu","context":2048,"threads":8}

label: perf-b (testdata/perf.b.json)
model: model-a (model-a-instruct) engine=llama engine_version=b13171 quant=Q8_0 runtime=test-runtime os=linux/amd64 date=2026-01-02T00:00:00Z
hardware: Example CPU, 8 cores, 16.0 GiB, gpu=none
loadavg: 4.00/5.00/6.00 -> 4.50/5.00/6.00 shared_host=true
config: {"backend":"cpu","context":2048,"threads":8}

| metric | unit | perf-a | perf-b |
|---|---|---|---|
| cold_start.order_to_ready_ms | s | 3.050 (3.000-3.100) s | 2.745 (2.700-2.790) s |
| cold_start.load_ms | s | 2.950 (2.900-3.000) s | 2.655 (2.610-2.700) s |
| model_switch.cold_to_first_token_ms | s | 4.100 (4.000-4.200) s | 3.690 (3.600-3.780) s |
| model_switch.cold_open_ms | s | 3.900 (3.800-4.000) s | 3.510 (3.420-3.600) s |
| model_switch.resident_first_token_ms | ms | 130.0 (125.0-135.0) ms | 117.0 (112.5-121.5) ms |
| ttft.16.ttft_ms | ms | 120.0 (115.0-125.0) ms | 108.0 (103.5-112.5) ms |
| ttft.128.ttft_ms | ms | 700.0 (690.0-710.0) ms | 630.0 (621.0-639.0) ms |
| ttft.1024.ttft_ms | s | 5.900 (5.800-6.000) s | 5.310 (5.220-5.400) s |
| decode.tokens_per_second | tok/s | 50.00 (49.00-51.00) tok/s | 45.00 (44.10-45.90) tok/s |
| memory.rss_mib | MiB | 1000 (980-1020) MiB | 900.0 (882.0-918.0) MiB |
| memory.peak_rss_mib | MiB | 1200 MiB | 1080 MiB |
| concurrency.1.ttft_ms | ms | 350.0 ms | 315.0 ms |
| concurrency.1.total_ms | ms | 430.0 ms | 387.0 ms |
| concurrency.2.ttft_ms | ms | 650.0 ms | 585.0 ms |
| concurrency.2.total_ms | ms | 780.0 ms | 702.0 ms |
| concurrency.2.ttft_degradation_percent | % | 85.70% | 77.13% |
| concurrency.2.total_degradation_percent | % | 81.40% | 73.26% |
| cache_hit.same_prompt.cold_ttft_ms | ms | 800.0 ms | 720.0 ms |
| cache_hit.same_prompt.warm_ttft_ms | ms | 24.00 ms | 21.60 ms |
| cache_hit.same_prompt.ttft_reduction_percent | % | 97.00% | 97.00% |
| cache_hit.system_prompt.cold_ttft_ms | ms | 760.0 ms | 684.0 ms |
| cache_hit.system_prompt.warm_ttft_ms | ms | 100.0 ms | 90.00 ms |
| cache_hit.system_prompt.ttft_reduction_percent | % | 86.80% | 86.80% |
| disk.model_mib | MiB | 0.0010 MiB | 0.0010 MiB |
| stability.ttft_ms | ms | 130.0 (125.0-135.0) ms | 117.0 (112.5-121.5) ms |
| stability.decode_tokens_per_second | tok/s | 48.00 (47.00-49.00) tok/s | 43.20 (42.30-44.10) tok/s |
| stability.rss_growth_mib | MiB | 5.000 MiB | 5.000 MiB |
| stability.errors | count | 0 | 0 |
