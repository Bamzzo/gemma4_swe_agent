# main_lora weight slot

This directory is the mount point the scorer discovers when `agent.yaml` sets `adapter: main_lora`.

The weight file is not in this repository. Place a locally trained export here before a run that needs the adapter:

- `adapter_config.json`
- `adapter_model.safetensors`

Export contract, measured on the 4x L4 native BF16 run:

- 820 tensors, 244,982,384 bytes (233.6 MiB)
- key shape: `base_model.model.model.language_model.layers.{i}.{self_attn|mlp}.{proj}.lora_{A|B}.weight`
- 410 wrapped projections times two matrices. Vision and audio projections are not wrapped
- rank 16, alpha 32, dropout 0.05, bias none, dtype bfloat16
- `base_model_name_or_path` in the config must stay `google/gemma-4-31b-it-qat-w4a16-ct`

`training/train_bf16_lora.py` writes this pair and checks the key count before saving. A bundle that claims the adapter but does not contain both files will not compile.
