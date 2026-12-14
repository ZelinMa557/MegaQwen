import mlx.core as mx

from megaqwen.quant.safetensors_io import SafeTensorsFile


def test_bf16_f16_i8_roundtrip(tmp_path):
    path = tmp_path / "t.safetensors"
    arrays = {
        "bf": mx.array([[1.0, 2.0], [3.0, 4.0]], dtype=mx.bfloat16),
        "f16": mx.array([0.5, -1.5], dtype=mx.float16),
        "i8": mx.array([[1, -2], [3, -4]], dtype=mx.int8),
    }
    mx.save_safetensors(str(path), arrays)

    with SafeTensorsFile(path) as f:
        assert set(f.keys()) == set(arrays)
        bf = f.get("bf")
        assert bf.dtype == mx.bfloat16
        assert bf.shape == (2, 2)
        assert mx.array_equal(bf, arrays["bf"])
        assert mx.array_equal(f.get("f16"), arrays["f16"])
        assert mx.array_equal(f.get("i8"), arrays["i8"])
        assert f.info("bf").dtype == "BF16"
        assert f.info("bf").nbytes == 8
