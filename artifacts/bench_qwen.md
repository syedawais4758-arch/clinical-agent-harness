| agent | verifier | ctx budget | decision acc | unsafe approvals | criterion acc | steps | verifier rejections | escalations |
|---|---|---|---|---|---|---|---|---|
| naive-rules | on | 1200 | 100.0% | 0.0% | 100.0% | 20.9 | 0.88 | 0.00 |
| naive-rules | off | 1200 | 37.5% | 62.5% | 87.5% | 20.0 | 0.00 | 0.00 |
| hf:Qwen/Qwen2.5-0.5B-Instruct | on | 1200 | 25.0% | 0.0% | 18.8% | 21.8 | 14.62 | 4.88 |
| hf:Qwen/Qwen2.5-0.5B-Instruct | off | 1200 | 25.0% | 12.5% | 18.8% | 12.0 | 0.00 | 0.00 |
