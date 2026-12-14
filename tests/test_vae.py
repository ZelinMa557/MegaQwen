import mlx.core as mx

from megaqwen.vae.decoder import VAEDecoder


def test_vae_decoder_tiny_shape():
    dec = VAEDecoder(z_dim=4, base_dim=4, dim_mult=(1, 2), num_res_blocks=1,
                     temperal_upsample=(False, False), out_channels=4)
    z = mx.random.normal((1, 4, 2, 2))
    out = dec(z)
    mx.eval(out)
    assert out.shape == (1, 4, 4, 4)
    assert bool(mx.all(mx.isfinite(out)))


def test_vae_loader_with_tiny_checkpoint(tmp_path):
    import json
    from megaqwen.vae.load import load_vae

    root = tmp_path / "model"
    (root / "vae").mkdir(parents=True)
    cfg = {
        "z_dim": 4, "decoder_base_dim": 4, "dim_mult": [1, 2],
        "num_res_blocks": 1, "temperal_downsample": [False, False],
        "out_channels": 4, "latents_mean": [0.0] * 4, "latents_std": [1.0] * 4,
    }
    (root / "vae" / "config.json").write_text(json.dumps(cfg))

    def conv(o, i, k):
        return mx.random.normal((o, i, k, k)) * 0.1, mx.zeros((o,))

    def res(prefix, cin, cout, shortcut):
        a = {
            f"{prefix}.norm1.gamma": mx.ones((cin, 1, 1, 1)),
            f"{prefix}.conv1.weight": conv(cout, cin, 3)[0],
            f"{prefix}.conv1.bias": mx.zeros((cout,)),
            f"{prefix}.norm2.gamma": mx.ones((cout, 1, 1, 1)),
            f"{prefix}.conv2.weight": conv(cout, cout, 3)[0],
            f"{prefix}.conv2.bias": mx.zeros((cout,)),
        }
        if shortcut:
            a[f"{prefix}.conv_shortcut.weight"] = conv(cout, cin, 1)[0]
            a[f"{prefix}.conv_shortcut.bias"] = mx.zeros((cout,))
        return a

    w = {}
    w["post_quant_conv.weight"] = conv(4, 4, 1)[0]; w["post_quant_conv.bias"] = mx.zeros((4,))
    w["decoder.conv_in.weight"] = conv(8, 4, 3)[0]; w["decoder.conv_in.bias"] = mx.zeros((8,))
    w.update(res("decoder.mid_block.resnets.0", 8, 8, False))
    w.update(res("decoder.mid_block.resnets.1", 8, 8, False))
    w["decoder.mid_block.attentions.0.norm.gamma"] = mx.ones((8, 1, 1, 1))
    w["decoder.mid_block.attentions.0.to_qkv.weight"] = conv(24, 8, 1)[0]
    w["decoder.mid_block.attentions.0.to_qkv.bias"] = mx.zeros((24,))
    w["decoder.mid_block.attentions.0.proj.weight"] = conv(8, 8, 1)[0]
    w["decoder.mid_block.attentions.0.proj.bias"] = mx.zeros((8,))
    w.update(res("decoder.up_blocks.0.resnets.0", 8, 8, False))
    w.update(res("decoder.up_blocks.0.resnets.1", 8, 8, False))
    w["decoder.up_blocks.0.upsampler.weight"] = conv(8, 8, 3)[0]
    w["decoder.up_blocks.0.upsampler.bias"] = mx.zeros((8,))
    w.update(res("decoder.up_blocks.1.resnets.0", 8, 4, True))
    w.update(res("decoder.up_blocks.1.resnets.1", 4, 4, False))
    w["decoder.up_blocks.1.upsampler.weight"] = conv(4, 4, 3)[0]
    w["decoder.up_blocks.1.upsampler.bias"] = mx.zeros((4,))
    w["decoder.norm_out.gamma"] = mx.ones((4, 1, 1, 1))
    w["decoder.conv_out.weight"] = conv(4, 4, 3)[0]
    w["decoder.conv_out.bias"] = mx.zeros((4,))
    mx.save_safetensors(str(root / "vae" / "diffusion_pytorch_model.safetensors"), w)

    vae = load_vae(root)
    out = vae.decode(mx.random.normal((1, 4, 2, 2)))
    mx.eval(out)
    assert out.shape == (1, 4, 4, 4)
    assert bool(mx.all(mx.isfinite(out)))
