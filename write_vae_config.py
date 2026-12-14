import json
BASE = "D:/信息安全技术/.cache/modelscope/stable-diffusion-2-1-base"
cfg = {
    "_class_name": "AutoencoderKL",
    "_diffusers_version": "0.19.3",
    "act_fn": "silu",
    "block_out_channels": [128, 256, 512, 512],
    "down_block_types": ["DownEncoderBlock2D"] * 4,
    "in_channels": 3,
    "latent_channels": 4,
    "layers_per_block": 2,
    "norm_num_groups": 32,
    "out_channels": 3,
    "sample_size": 64,
    "up_block_types": ["UpDecoderBlock2D"] * 4,
    "double_conv": True,
}
json.dump(cfg, open(BASE + "/vae/config.json", "w", encoding="utf-8"), indent=2)
print("vae config written")
