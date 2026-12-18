## Quality baselines

| label | file | suite | model | os | hardware | engine | engine version | quant | backend | context | passed/total | pass % | hard checks | tags |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| after | testdata/quality.after.json | demo | model-a | linux/amd64 | Example CPU, 8 cores, 16.0 GiB, gpu=none | llama | b13171 | Q4_K_M | llama | 4096 | 1/3 | 33.3% | 1/2 | en=1/3; math=0/1 |
| before | testdata/quality.before.json | demo | model-a | linux/amd64 | Example CPU, 8 cores, 16.0 GiB, gpu=none | goinfer-cpu | v0.27.0 | Q8_0 | cpu | 2048 | 2/3 | 66.7% | 2/2 | en=2/2; math=0/1 |
