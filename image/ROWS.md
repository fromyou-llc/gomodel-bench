# Commands per row

Each row on gomodel.ai's image board that links here was produced by the command beside it, run end to end from commit `f7a59e3689755a3e0d5d4ecf6fad44c0eb4aa538` on rented single RTX 5090s.

| Row | Workload | s/img | Reproduced |
|---|---|---|---|
| `fibo-2.0-edit-turbo-5090-comfyui-int8` | `img-edit-1024-b1-s4-nocfg-gmb8v1` | 2.3677 | yes |
| `flux-3-image-klein-5090-comfyui-int8` | `img-t2i-1024-b1-s16-nocfg-gmb8v1` | 1.7959 | yes |
| `krea-2-turbo-5090-comfyui-fp8` | `img-t2i-1024-b1-s8-nocfg-gmb8v1` | 3.7828 | yes |
| `minimax-h3-image-5090-comfyui-pruned-int8` | `img-t2i-1024-b1-s6-nocfg-canvas4mp-gmb8v1` | 5.8773 | yes |
| `moss-image-sft-5090-comfyui-int8` | `img-t2i-1024-b1-s50-cfg3-gmb8v1` | 10.4861 | yes |
| `p-image-oss-5090-comfyui-w4a8` | `img-t2i-1024-b1-s8-nocfg-canvas4mp-gmb8v1` | 5.0768 | no |
| `qwen-image-2.1-5090-comfyui-int8` | `img-t2i-1024-b1-s40-nocfg-gmb8v1` | 6.8221 | yes |
| `qwen-image-2.1-turbo-5090-comfyui-int8` | `img-t2i-1024-b1-s8-nocfg-gmb8v1` | 1.803 | yes |
| `flux-3-image-klein-5090-diffusers-bf16-none` | `img-t2i-1024-b1-s16-nocfg-gmb8v1` | 4.1334 | yes |
| `krea-2-turbo-5090-diffusers-bf16-te-group` | `img-t2i-1024-b1-s8-nocfg-gmb8v1` | 6.8573 | yes |
| `minimax-h3-image-5090-diffusers-bf16-group-block` | `img-t2i-1024-b1-s6-nocfg-canvas4mp-gmb8v1` | 36.2314 | yes |
| `moss-image-sft-5090-diffusers-bf16-none` | `img-t2i-1024-b1-s50-cfg3-gmb8v1` | 30.8911 | yes |
| `p-image-oss-5090-diffusers-bf16-group-block` | `img-t2i-1024-b1-s8-nocfg-canvas4mp-gmb8v1` | 40.4121 | no |
| `qwen-image-2.1-5090-diffusers-bf16-te-group` | `img-t2i-1024-b1-s40-nocfg-gmb8v1` | 15.5703 | yes |
| `qwen-image-2.1-turbo-5090-diffusers-bf16-te-group` | `img-t2i-1024-b1-s8-nocfg-gmb8v1` | 3.9326 | yes |

### fibo-2.0-edit-turbo-5090-comfyui-int8

```bash
git clone https://github.com/fromyou-llc/gomodel-bench && cd gomodel-bench && git checkout f7a59e3689755a3e0d5d4ecf6fad44c0eb4aa538 && cd image && export HF_HOME=/workspace/hf && ./setup.sh comfy && hf auth login && ./fetch.sh comfy-fibo-2.0-edit-turbo && /opt/gmb/venv-comfy/bin/python run_comfy.py --model comfy-fibo-2.0-edit-turbo --out results/comfy-fibo-2.0-edit-turbo.json
```

### flux-3-image-klein-5090-comfyui-int8

```bash
git clone https://github.com/fromyou-llc/gomodel-bench && cd gomodel-bench && git checkout f7a59e3689755a3e0d5d4ecf6fad44c0eb4aa538 && cd image && export HF_HOME=/workspace/hf && ./setup.sh comfy && hf auth login && ./fetch.sh comfy-flux-3-image-klein && /opt/gmb/venv-comfy/bin/python run_comfy.py --model comfy-flux-3-image-klein --out results/comfy-flux-3-image-klein.json
```

### krea-2-turbo-5090-comfyui-fp8

```bash
git clone https://github.com/fromyou-llc/gomodel-bench && cd gomodel-bench && git checkout f7a59e3689755a3e0d5d4ecf6fad44c0eb4aa538 && cd image && export HF_HOME=/workspace/hf && ./setup.sh comfy && hf auth login && ./fetch.sh comfy-krea-2-turbo && /opt/gmb/venv-comfy/bin/python run_comfy.py --model comfy-krea-2-turbo --out results/comfy-krea-2-turbo.json
```

### minimax-h3-image-5090-comfyui-pruned-int8

```bash
git clone https://github.com/fromyou-llc/gomodel-bench && cd gomodel-bench && git checkout f7a59e3689755a3e0d5d4ecf6fad44c0eb4aa538 && cd image && export HF_HOME=/workspace/hf && ./setup.sh comfy && hf auth login && ./fetch.sh comfy-minimax-h3-image && /opt/gmb/venv-comfy/bin/python run_comfy.py --model comfy-minimax-h3-image --out results/comfy-minimax-h3-image.json
```

### moss-image-sft-5090-comfyui-int8

```bash
git clone https://github.com/fromyou-llc/gomodel-bench && cd gomodel-bench && git checkout f7a59e3689755a3e0d5d4ecf6fad44c0eb4aa538 && cd image && export HF_HOME=/workspace/hf && ./setup.sh comfy && hf auth login && ./fetch.sh comfy-moss-image-sft && /opt/gmb/venv-comfy/bin/python run_comfy.py --model comfy-moss-image-sft --out results/comfy-moss-image-sft.json
```

### p-image-oss-5090-comfyui-w4a8

```bash
git clone https://github.com/fromyou-llc/gomodel-bench && cd gomodel-bench && git checkout f7a59e3689755a3e0d5d4ecf6fad44c0eb4aa538 && cd image && export HF_HOME=/workspace/hf && ./setup.sh comfy && hf auth login && ./fetch.sh comfy-p-image-oss && /opt/gmb/venv-comfy/bin/python run_comfy.py --model comfy-p-image-oss --out results/comfy-p-image-oss.json
```

### qwen-image-2.1-5090-comfyui-int8

```bash
git clone https://github.com/fromyou-llc/gomodel-bench && cd gomodel-bench && git checkout f7a59e3689755a3e0d5d4ecf6fad44c0eb4aa538 && cd image && export HF_HOME=/workspace/hf && ./setup.sh comfy && hf auth login && ./fetch.sh comfy-qwen-image-2.1 && /opt/gmb/venv-comfy/bin/python run_comfy.py --model comfy-qwen-image-2.1 --out results/comfy-qwen-image-2.1.json
```

### qwen-image-2.1-turbo-5090-comfyui-int8

```bash
git clone https://github.com/fromyou-llc/gomodel-bench && cd gomodel-bench && git checkout f7a59e3689755a3e0d5d4ecf6fad44c0eb4aa538 && cd image && export HF_HOME=/workspace/hf && ./setup.sh comfy && hf auth login && ./fetch.sh comfy-qwen-image-2.1-turbo && /opt/gmb/venv-comfy/bin/python run_comfy.py --model comfy-qwen-image-2.1-turbo --out results/comfy-qwen-image-2.1-turbo.json
```

### flux-3-image-klein-5090-diffusers-bf16-none

```bash
git clone https://github.com/fromyou-llc/gomodel-bench && cd gomodel-bench && git checkout f7a59e3689755a3e0d5d4ecf6fad44c0eb4aa538 && cd image && export HF_HOME=/workspace/hf && ./setup.sh diffusers && hf auth login && ./fetch.sh flux-3-image-klein && /opt/gmb/venv-diffusers/bin/python run_diffusers.py --model flux-3-image-klein --offload none --out results/flux-3-image-klein.json
```

### krea-2-turbo-5090-diffusers-bf16-te-group

```bash
git clone https://github.com/fromyou-llc/gomodel-bench && cd gomodel-bench && git checkout f7a59e3689755a3e0d5d4ecf6fad44c0eb4aa538 && cd image && export HF_HOME=/workspace/hf && ./setup.sh diffusers && hf auth login && ./fetch.sh krea-2-turbo && /opt/gmb/venv-diffusers/bin/python run_diffusers.py --model krea-2-turbo --offload te-group --out results/krea-2-turbo.json
```

### minimax-h3-image-5090-diffusers-bf16-group-block

```bash
git clone https://github.com/fromyou-llc/gomodel-bench && cd gomodel-bench && git checkout f7a59e3689755a3e0d5d4ecf6fad44c0eb4aa538 && cd image && export HF_HOME=/workspace/hf && ./setup.sh diffusers && hf auth login && ./fetch.sh minimax-h3-image && /opt/gmb/venv-diffusers/bin/python run_diffusers.py --model minimax-h3-image --offload group-block --out results/minimax-h3-image.json
```

### moss-image-sft-5090-diffusers-bf16-none

```bash
git clone https://github.com/fromyou-llc/gomodel-bench && cd gomodel-bench && git checkout f7a59e3689755a3e0d5d4ecf6fad44c0eb4aa538 && cd image && export HF_HOME=/workspace/hf && ./setup.sh diffusers && hf auth login && ./fetch.sh moss-image-sft && /opt/gmb/venv-diffusers/bin/python run_diffusers.py --model moss-image-sft --offload none --out results/moss-image-sft.json
```

### p-image-oss-5090-diffusers-bf16-group-block

```bash
git clone https://github.com/fromyou-llc/gomodel-bench && cd gomodel-bench && git checkout f7a59e3689755a3e0d5d4ecf6fad44c0eb4aa538 && cd image && export HF_HOME=/workspace/hf && ./setup.sh diffusers && hf auth login && ./fetch.sh p-image-oss && /opt/gmb/venv-diffusers/bin/python run_diffusers.py --model p-image-oss --offload group-block --out results/p-image-oss.json
```

### qwen-image-2.1-5090-diffusers-bf16-te-group

```bash
git clone https://github.com/fromyou-llc/gomodel-bench && cd gomodel-bench && git checkout f7a59e3689755a3e0d5d4ecf6fad44c0eb4aa538 && cd image && export HF_HOME=/workspace/hf && ./setup.sh diffusers && hf auth login && ./fetch.sh qwen-image-2.1 && /opt/gmb/venv-diffusers/bin/python run_diffusers.py --model qwen-image-2.1 --offload te-group --out results/qwen-image-2.1.json
```

### qwen-image-2.1-turbo-5090-diffusers-bf16-te-group

```bash
git clone https://github.com/fromyou-llc/gomodel-bench && cd gomodel-bench && git checkout f7a59e3689755a3e0d5d4ecf6fad44c0eb4aa538 && cd image && export HF_HOME=/workspace/hf && ./setup.sh diffusers && hf auth login && ./fetch.sh qwen-image-2.1-turbo && /opt/gmb/venv-diffusers/bin/python run_diffusers.py --model qwen-image-2.1-turbo --offload te-group --out results/qwen-image-2.1-turbo.json
```

## RTX 4090 and RTX 3090

Each row on gomodel.ai's image board that links here was produced by the command beside it, run end to end from commit `f7a59e3689755a3e0d5d4ecf6fad44c0eb4aa538` on rented single RTX 4090 and RTX 3090 cards.

| Row | Workload | s/img | Reproduced |
|---|---|---|---|
| `fibo-2.0-edit-turbo-3090-comfyui-int8` | `img-edit-1024-b1-s4-nocfg-gmb8v1` | 5.9665 | no |
| `fibo-2.0-edit-turbo-4090-comfyui-int8` | `img-edit-1024-b1-s4-nocfg-gmb8v1` | 2.9985 | no |
| `flux-3-image-klein-3090-comfyui-int8` | `img-t2i-1024-b1-s16-nocfg-gmb8v1` | 4.6381 | no |
| `flux-3-image-klein-4090-comfyui-int8` | `img-t2i-1024-b1-s16-nocfg-gmb8v1` | 2.273 | no |
| `krea-2-turbo-3090-comfyui-fp8` | `img-t2i-1024-b1-s8-nocfg-gmb8v1` | 14.9687 | no |
| `krea-2-turbo-4090-comfyui-fp8` | `img-t2i-1024-b1-s8-nocfg-gmb8v1` | 5.843 | no |
| `minimax-h3-image-3090-comfyui-pruned-int8` | `img-t2i-1024-b1-s6-nocfg-canvas4mp-gmb8v1` | 11.0833 | no |
| `minimax-h3-image-4090-comfyui-pruned-int8` | `img-t2i-1024-b1-s6-nocfg-canvas4mp-gmb8v1` | 7.0097 | no |
| `moss-image-sft-3090-comfyui-int8` | `img-t2i-1024-b1-s50-cfg3-gmb8v1` | 31.0114 | no |
| `moss-image-sft-4090-comfyui-int8` | `img-t2i-1024-b1-s50-cfg3-gmb8v1` | 13.8458 | no |
| `p-image-oss-3090-comfyui-w4a8` | `img-t2i-1024-b1-s8-nocfg-canvas4mp-gmb8v1` | 14.1473 | no |
| `p-image-oss-4090-comfyui-w4a8` | `img-t2i-1024-b1-s8-nocfg-canvas4mp-gmb8v1` | 6.6464 | no |
| `qwen-image-2.1-3090-comfyui-int8` | `img-t2i-1024-b1-s40-nocfg-gmb8v1` | 19.3514 | no |
| `qwen-image-2.1-4090-comfyui-int8` | `img-t2i-1024-b1-s40-nocfg-gmb8v1` | 8.3973 | no |
| `qwen-image-2.1-turbo-3090-comfyui-int8` | `img-t2i-1024-b1-s8-nocfg-gmb8v1` | 4.2469 | no |
| `qwen-image-2.1-turbo-4090-comfyui-int8` | `img-t2i-1024-b1-s8-nocfg-gmb8v1` | 2.156 | no |
| `flux-3-image-klein-3090-diffusers-bf16-none` | `img-t2i-1024-b1-s16-nocfg-gmb8v1` | 11.6394 | no |
| `flux-3-image-klein-4090-diffusers-bf16-none` | `img-t2i-1024-b1-s16-nocfg-gmb8v1` | 5.8844 | no |
| `krea-2-turbo-3090-diffusers-bf16-group-block` | `img-t2i-1024-b1-s8-nocfg-gmb8v1` | 25.4237 | no |
| `krea-2-turbo-4090-diffusers-bf16-group-block` | `img-t2i-1024-b1-s8-nocfg-gmb8v1` | 15.7633 | no |
| `minimax-h3-image-3090-diffusers-bf16-group-block` | `img-t2i-1024-b1-s6-nocfg-canvas4mp-gmb8v1` | 31.5044 | no |
| `minimax-h3-image-4090-diffusers-bf16-group-block` | `img-t2i-1024-b1-s6-nocfg-canvas4mp-gmb8v1` | 27.6566 | no |
| `moss-image-sft-3090-diffusers-bf16-model` | `img-t2i-1024-b1-s50-cfg3-gmb8v1` | 109.786 | no |
| `moss-image-sft-4090-diffusers-bf16-model` | `img-t2i-1024-b1-s50-cfg3-gmb8v1` | 61.9791 | no |
| `p-image-oss-3090-diffusers-bf16-group-block` | `img-t2i-1024-b1-s8-nocfg-canvas4mp-gmb8v1` | 32.599 | no |
| `p-image-oss-4090-diffusers-bf16-group-block` | `img-t2i-1024-b1-s8-nocfg-canvas4mp-gmb8v1` | 30.6764 | no |
| `qwen-image-2.1-3090-diffusers-bf16-te-group` | `img-t2i-1024-b1-s40-nocfg-gmb8v1` | 44.2883 | no |
| `qwen-image-2.1-4090-diffusers-bf16-te-group` | `img-t2i-1024-b1-s40-nocfg-gmb8v1` | 21.295 | no |
| `qwen-image-2.1-turbo-3090-diffusers-bf16-te-group` | `img-t2i-1024-b1-s8-nocfg-gmb8v1` | 9.8369 | no |
| `qwen-image-2.1-turbo-4090-diffusers-bf16-te-group` | `img-t2i-1024-b1-s8-nocfg-gmb8v1` | 5.0877 | no |

#### fibo-2.0-edit-turbo-3090-comfyui-int8

```bash
git clone https://github.com/fromyou-llc/gomodel-bench && cd gomodel-bench && git checkout f7a59e3689755a3e0d5d4ecf6fad44c0eb4aa538 && cd image && export HF_HOME=/workspace/hf && ./setup.sh comfy && hf auth login && ./fetch.sh comfy-fibo-2.0-edit-turbo && /opt/gmb/venv-comfy/bin/python run_comfy.py --model comfy-fibo-2.0-edit-turbo --out results/comfy-fibo-2.0-edit-turbo.json
```

#### fibo-2.0-edit-turbo-4090-comfyui-int8

```bash
git clone https://github.com/fromyou-llc/gomodel-bench && cd gomodel-bench && git checkout f7a59e3689755a3e0d5d4ecf6fad44c0eb4aa538 && cd image && export HF_HOME=/workspace/hf && ./setup.sh comfy && hf auth login && ./fetch.sh comfy-fibo-2.0-edit-turbo && /opt/gmb/venv-comfy/bin/python run_comfy.py --model comfy-fibo-2.0-edit-turbo --out results/comfy-fibo-2.0-edit-turbo.json
```

#### flux-3-image-klein-3090-comfyui-int8

```bash
git clone https://github.com/fromyou-llc/gomodel-bench && cd gomodel-bench && git checkout f7a59e3689755a3e0d5d4ecf6fad44c0eb4aa538 && cd image && export HF_HOME=/workspace/hf && ./setup.sh comfy && hf auth login && ./fetch.sh comfy-flux-3-image-klein && /opt/gmb/venv-comfy/bin/python run_comfy.py --model comfy-flux-3-image-klein --out results/comfy-flux-3-image-klein.json
```

#### flux-3-image-klein-4090-comfyui-int8

```bash
git clone https://github.com/fromyou-llc/gomodel-bench && cd gomodel-bench && git checkout f7a59e3689755a3e0d5d4ecf6fad44c0eb4aa538 && cd image && export HF_HOME=/workspace/hf && ./setup.sh comfy && hf auth login && ./fetch.sh comfy-flux-3-image-klein && /opt/gmb/venv-comfy/bin/python run_comfy.py --model comfy-flux-3-image-klein --out results/comfy-flux-3-image-klein.json
```

#### krea-2-turbo-3090-comfyui-fp8

```bash
git clone https://github.com/fromyou-llc/gomodel-bench && cd gomodel-bench && git checkout f7a59e3689755a3e0d5d4ecf6fad44c0eb4aa538 && cd image && export HF_HOME=/workspace/hf && ./setup.sh comfy && hf auth login && ./fetch.sh comfy-krea-2-turbo && /opt/gmb/venv-comfy/bin/python run_comfy.py --model comfy-krea-2-turbo --out results/comfy-krea-2-turbo.json
```

#### krea-2-turbo-4090-comfyui-fp8

```bash
git clone https://github.com/fromyou-llc/gomodel-bench && cd gomodel-bench && git checkout f7a59e3689755a3e0d5d4ecf6fad44c0eb4aa538 && cd image && export HF_HOME=/workspace/hf && ./setup.sh comfy && hf auth login && ./fetch.sh comfy-krea-2-turbo && /opt/gmb/venv-comfy/bin/python run_comfy.py --model comfy-krea-2-turbo --out results/comfy-krea-2-turbo.json
```

#### minimax-h3-image-3090-comfyui-pruned-int8

```bash
git clone https://github.com/fromyou-llc/gomodel-bench && cd gomodel-bench && git checkout f7a59e3689755a3e0d5d4ecf6fad44c0eb4aa538 && cd image && export HF_HOME=/workspace/hf && ./setup.sh comfy && hf auth login && ./fetch.sh comfy-minimax-h3-image && /opt/gmb/venv-comfy/bin/python run_comfy.py --model comfy-minimax-h3-image --out results/comfy-minimax-h3-image.json
```

#### minimax-h3-image-4090-comfyui-pruned-int8

```bash
git clone https://github.com/fromyou-llc/gomodel-bench && cd gomodel-bench && git checkout f7a59e3689755a3e0d5d4ecf6fad44c0eb4aa538 && cd image && export HF_HOME=/workspace/hf && ./setup.sh comfy && hf auth login && ./fetch.sh comfy-minimax-h3-image && /opt/gmb/venv-comfy/bin/python run_comfy.py --model comfy-minimax-h3-image --out results/comfy-minimax-h3-image.json
```

#### moss-image-sft-3090-comfyui-int8

```bash
git clone https://github.com/fromyou-llc/gomodel-bench && cd gomodel-bench && git checkout f7a59e3689755a3e0d5d4ecf6fad44c0eb4aa538 && cd image && export HF_HOME=/workspace/hf && ./setup.sh comfy && hf auth login && ./fetch.sh comfy-moss-image-sft && /opt/gmb/venv-comfy/bin/python run_comfy.py --model comfy-moss-image-sft --out results/comfy-moss-image-sft.json
```

#### moss-image-sft-4090-comfyui-int8

```bash
git clone https://github.com/fromyou-llc/gomodel-bench && cd gomodel-bench && git checkout f7a59e3689755a3e0d5d4ecf6fad44c0eb4aa538 && cd image && export HF_HOME=/workspace/hf && ./setup.sh comfy && hf auth login && ./fetch.sh comfy-moss-image-sft && /opt/gmb/venv-comfy/bin/python run_comfy.py --model comfy-moss-image-sft --out results/comfy-moss-image-sft.json
```

#### p-image-oss-3090-comfyui-w4a8

```bash
git clone https://github.com/fromyou-llc/gomodel-bench && cd gomodel-bench && git checkout f7a59e3689755a3e0d5d4ecf6fad44c0eb4aa538 && cd image && export HF_HOME=/workspace/hf && ./setup.sh comfy && hf auth login && ./fetch.sh comfy-p-image-oss && /opt/gmb/venv-comfy/bin/python run_comfy.py --model comfy-p-image-oss --out results/comfy-p-image-oss.json
```

#### p-image-oss-4090-comfyui-w4a8

```bash
git clone https://github.com/fromyou-llc/gomodel-bench && cd gomodel-bench && git checkout f7a59e3689755a3e0d5d4ecf6fad44c0eb4aa538 && cd image && export HF_HOME=/workspace/hf && ./setup.sh comfy && hf auth login && ./fetch.sh comfy-p-image-oss && /opt/gmb/venv-comfy/bin/python run_comfy.py --model comfy-p-image-oss --out results/comfy-p-image-oss.json
```

#### qwen-image-2.1-3090-comfyui-int8

```bash
git clone https://github.com/fromyou-llc/gomodel-bench && cd gomodel-bench && git checkout f7a59e3689755a3e0d5d4ecf6fad44c0eb4aa538 && cd image && export HF_HOME=/workspace/hf && ./setup.sh comfy && hf auth login && ./fetch.sh comfy-qwen-image-2.1 && /opt/gmb/venv-comfy/bin/python run_comfy.py --model comfy-qwen-image-2.1 --out results/comfy-qwen-image-2.1.json
```

#### qwen-image-2.1-4090-comfyui-int8

```bash
git clone https://github.com/fromyou-llc/gomodel-bench && cd gomodel-bench && git checkout f7a59e3689755a3e0d5d4ecf6fad44c0eb4aa538 && cd image && export HF_HOME=/workspace/hf && ./setup.sh comfy && hf auth login && ./fetch.sh comfy-qwen-image-2.1 && /opt/gmb/venv-comfy/bin/python run_comfy.py --model comfy-qwen-image-2.1 --out results/comfy-qwen-image-2.1.json
```

#### qwen-image-2.1-turbo-3090-comfyui-int8

```bash
git clone https://github.com/fromyou-llc/gomodel-bench && cd gomodel-bench && git checkout f7a59e3689755a3e0d5d4ecf6fad44c0eb4aa538 && cd image && export HF_HOME=/workspace/hf && ./setup.sh comfy && hf auth login && ./fetch.sh comfy-qwen-image-2.1-turbo && /opt/gmb/venv-comfy/bin/python run_comfy.py --model comfy-qwen-image-2.1-turbo --out results/comfy-qwen-image-2.1-turbo.json
```

#### qwen-image-2.1-turbo-4090-comfyui-int8

```bash
git clone https://github.com/fromyou-llc/gomodel-bench && cd gomodel-bench && git checkout f7a59e3689755a3e0d5d4ecf6fad44c0eb4aa538 && cd image && export HF_HOME=/workspace/hf && ./setup.sh comfy && hf auth login && ./fetch.sh comfy-qwen-image-2.1-turbo && /opt/gmb/venv-comfy/bin/python run_comfy.py --model comfy-qwen-image-2.1-turbo --out results/comfy-qwen-image-2.1-turbo.json
```

#### flux-3-image-klein-3090-diffusers-bf16-none

```bash
git clone https://github.com/fromyou-llc/gomodel-bench && cd gomodel-bench && git checkout f7a59e3689755a3e0d5d4ecf6fad44c0eb4aa538 && cd image && export HF_HOME=/workspace/hf && ./setup.sh diffusers && hf auth login && ./fetch.sh flux-3-image-klein && /opt/gmb/venv-diffusers/bin/python run_diffusers.py --model flux-3-image-klein --offload none --out results/flux-3-image-klein.json
```

#### flux-3-image-klein-4090-diffusers-bf16-none

```bash
git clone https://github.com/fromyou-llc/gomodel-bench && cd gomodel-bench && git checkout f7a59e3689755a3e0d5d4ecf6fad44c0eb4aa538 && cd image && export HF_HOME=/workspace/hf && ./setup.sh diffusers && hf auth login && ./fetch.sh flux-3-image-klein && /opt/gmb/venv-diffusers/bin/python run_diffusers.py --model flux-3-image-klein --offload none --out results/flux-3-image-klein.json
```

#### krea-2-turbo-3090-diffusers-bf16-group-block

```bash
git clone https://github.com/fromyou-llc/gomodel-bench && cd gomodel-bench && git checkout f7a59e3689755a3e0d5d4ecf6fad44c0eb4aa538 && cd image && export HF_HOME=/workspace/hf && ./setup.sh diffusers && hf auth login && ./fetch.sh krea-2-turbo && /opt/gmb/venv-diffusers/bin/python run_diffusers.py --model krea-2-turbo --offload group-block --out results/krea-2-turbo.json
```

#### krea-2-turbo-4090-diffusers-bf16-group-block

```bash
git clone https://github.com/fromyou-llc/gomodel-bench && cd gomodel-bench && git checkout f7a59e3689755a3e0d5d4ecf6fad44c0eb4aa538 && cd image && export HF_HOME=/workspace/hf && ./setup.sh diffusers && hf auth login && ./fetch.sh krea-2-turbo && /opt/gmb/venv-diffusers/bin/python run_diffusers.py --model krea-2-turbo --offload group-block --out results/krea-2-turbo.json
```

#### minimax-h3-image-3090-diffusers-bf16-group-block

```bash
git clone https://github.com/fromyou-llc/gomodel-bench && cd gomodel-bench && git checkout f7a59e3689755a3e0d5d4ecf6fad44c0eb4aa538 && cd image && export HF_HOME=/workspace/hf && ./setup.sh diffusers && hf auth login && ./fetch.sh minimax-h3-image && /opt/gmb/venv-diffusers/bin/python run_diffusers.py --model minimax-h3-image --offload group-block --out results/minimax-h3-image.json
```

#### minimax-h3-image-4090-diffusers-bf16-group-block

```bash
git clone https://github.com/fromyou-llc/gomodel-bench && cd gomodel-bench && git checkout f7a59e3689755a3e0d5d4ecf6fad44c0eb4aa538 && cd image && export HF_HOME=/workspace/hf && ./setup.sh diffusers && hf auth login && ./fetch.sh minimax-h3-image && /opt/gmb/venv-diffusers/bin/python run_diffusers.py --model minimax-h3-image --offload group-block --out results/minimax-h3-image.json
```

#### moss-image-sft-3090-diffusers-bf16-model

```bash
git clone https://github.com/fromyou-llc/gomodel-bench && cd gomodel-bench && git checkout f7a59e3689755a3e0d5d4ecf6fad44c0eb4aa538 && cd image && export HF_HOME=/workspace/hf && ./setup.sh diffusers && hf auth login && ./fetch.sh moss-image-sft && /opt/gmb/venv-diffusers/bin/python run_diffusers.py --model moss-image-sft --offload model --out results/moss-image-sft.json
```

#### moss-image-sft-4090-diffusers-bf16-model

```bash
git clone https://github.com/fromyou-llc/gomodel-bench && cd gomodel-bench && git checkout f7a59e3689755a3e0d5d4ecf6fad44c0eb4aa538 && cd image && export HF_HOME=/workspace/hf && ./setup.sh diffusers && hf auth login && ./fetch.sh moss-image-sft && /opt/gmb/venv-diffusers/bin/python run_diffusers.py --model moss-image-sft --offload model --out results/moss-image-sft.json
```

#### p-image-oss-3090-diffusers-bf16-group-block

```bash
git clone https://github.com/fromyou-llc/gomodel-bench && cd gomodel-bench && git checkout f7a59e3689755a3e0d5d4ecf6fad44c0eb4aa538 && cd image && export HF_HOME=/workspace/hf && ./setup.sh diffusers && hf auth login && ./fetch.sh p-image-oss && /opt/gmb/venv-diffusers/bin/python run_diffusers.py --model p-image-oss --offload group-block --out results/p-image-oss.json
```

#### p-image-oss-4090-diffusers-bf16-group-block

```bash
git clone https://github.com/fromyou-llc/gomodel-bench && cd gomodel-bench && git checkout f7a59e3689755a3e0d5d4ecf6fad44c0eb4aa538 && cd image && export HF_HOME=/workspace/hf && ./setup.sh diffusers && hf auth login && ./fetch.sh p-image-oss && /opt/gmb/venv-diffusers/bin/python run_diffusers.py --model p-image-oss --offload group-block --out results/p-image-oss.json
```

#### qwen-image-2.1-3090-diffusers-bf16-te-group

```bash
git clone https://github.com/fromyou-llc/gomodel-bench && cd gomodel-bench && git checkout f7a59e3689755a3e0d5d4ecf6fad44c0eb4aa538 && cd image && export HF_HOME=/workspace/hf && ./setup.sh diffusers && hf auth login && ./fetch.sh qwen-image-2.1 && /opt/gmb/venv-diffusers/bin/python run_diffusers.py --model qwen-image-2.1 --offload te-group --out results/qwen-image-2.1.json
```

#### qwen-image-2.1-4090-diffusers-bf16-te-group

```bash
git clone https://github.com/fromyou-llc/gomodel-bench && cd gomodel-bench && git checkout f7a59e3689755a3e0d5d4ecf6fad44c0eb4aa538 && cd image && export HF_HOME=/workspace/hf && ./setup.sh diffusers && hf auth login && ./fetch.sh qwen-image-2.1 && /opt/gmb/venv-diffusers/bin/python run_diffusers.py --model qwen-image-2.1 --offload te-group --out results/qwen-image-2.1.json
```

#### qwen-image-2.1-turbo-3090-diffusers-bf16-te-group

```bash
git clone https://github.com/fromyou-llc/gomodel-bench && cd gomodel-bench && git checkout f7a59e3689755a3e0d5d4ecf6fad44c0eb4aa538 && cd image && export HF_HOME=/workspace/hf && ./setup.sh diffusers && hf auth login && ./fetch.sh qwen-image-2.1-turbo && /opt/gmb/venv-diffusers/bin/python run_diffusers.py --model qwen-image-2.1-turbo --offload te-group --out results/qwen-image-2.1-turbo.json
```

#### qwen-image-2.1-turbo-4090-diffusers-bf16-te-group

```bash
git clone https://github.com/fromyou-llc/gomodel-bench && cd gomodel-bench && git checkout f7a59e3689755a3e0d5d4ecf6fad44c0eb4aa538 && cd image && export HF_HOME=/workspace/hf && ./setup.sh diffusers && hf auth login && ./fetch.sh qwen-image-2.1-turbo && /opt/gmb/venv-diffusers/bin/python run_diffusers.py --model qwen-image-2.1-turbo --offload te-group --out results/qwen-image-2.1-turbo.json
```

