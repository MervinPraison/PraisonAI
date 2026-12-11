"""task: image — adapter registry, column mapping, folder captions, splits,
routing, and (when diffusers + peft are installed) real tiny LoRA runs on a
Stable Diffusion (UNet, DDPM), SDXL, SD3 and Flux / Qwen-Image (transformers,
flow matching on packed latents) and PixArt (DiT, PEFT LoRA) pipeline built
locally in tmp_path."""
import json

import pytest

from praisonai_train.train.image import adapters
from praisonai_train.train.image import trainer as img
from praisonai_train.train.llm.launch import trainer_invocation


@pytest.mark.parametrize("name", ["image", "image-lora", "text-to-image", "diffusion_lora"])
def test_every_name_routes_to_the_image_trainer(name):
    assert trainer_invocation({"task": name, "model_name": "m"}) == [
        "-m", "praisonai_train.train.image.trainer", "train"]


def test_adapter_chosen_by_pipeline_class_and_family_override():
    assert isinstance(adapters.adapter_for("StableDiffusionPipeline"), adapters.UNetAdapter)
    sdxl = adapters.adapter_for("StableDiffusionPipeline", "SDXL")
    assert isinstance(sdxl, adapters.SDXLAdapter) and sdxl.denoiser == "unet"
    sd3 = adapters.adapter_for("StableDiffusion3Pipeline")
    assert (sd3.denoiser, sd3.objective) == ("transformer", "flow")


@pytest.mark.parametrize("cls, family, adapter, denoiser, objective", [
    ("FluxPipeline", "flux", "FluxAdapter", "transformer", "flow"),
    ("QwenImagePipeline", "qwen-image", "QwenImageAdapter", "transformer", "flow"),
    ("PixArtSigmaPipeline", "pixart", "PixArtAdapter", "transformer", "ddpm"),
    ("PixArtAlphaPipeline", "pixart_alpha", "PixArtAdapter", "transformer", "ddpm"),
])
def test_new_families_by_class_and_short_name(cls, family, adapter, denoiser, objective):
    for ad in (adapters.adapter_for(cls), adapters.adapter_for("", family)):
        assert type(ad).__name__ == adapter
        assert (ad.denoiser, ad.objective) == (denoiser, objective)


def test_unknown_family_lists_the_known_ones():
    with pytest.raises(ValueError, match="flux.*pixart.*qwen-image"):
        adapters.adapter_for("KandinskyPipeline")


def test_flow_timesteps_go_to_the_transformer_in_the_scale_it_expects():
    # SD3's pipeline passes sigma * 1000; Flux and Qwen-Image transformers take sigma
    # (diffusers' scripts pass timesteps / 1000) and scale it themselves.
    assert adapters.adapter_for("StableDiffusion3Pipeline").timestep_scale == 1000.0
    assert adapters.adapter_for("FluxPipeline").timestep_scale == 1.0
    assert adapters.adapter_for("QwenImagePipeline").timestep_scale == 1.0


def test_flow_shift_static_or_none_when_the_scheduler_shifts_by_size():
    assert adapters.flow_shift({"shift": 3.0}) == 3.0
    assert adapters.flow_shift({"shift": 3.0, "use_dynamic_shifting": True}) == 1.0
    assert adapters.flow_shift({}) == 1.0


def test_shift_sigma_maths():
    assert adapters.shift_sigma(0.5, 1.0) == 0.5
    assert adapters.shift_sigma(0.5, 3.0) == pytest.approx(0.75)  # 1.5 / 2
    assert adapters.shift_sigma(0.0, 3.0) == 0.0 and adapters.shift_sigma(1.0, 3.0) == 1.0
    assert adapters.shift_sigma(0.2, 3.0) > 0.2  # shifting pushes towards noise


def test_packed_shape_and_odd_latents_refused():
    assert adapters.packed_shape(16, 128, 128) == (64 * 64, 64)  # Flux at 1024 px
    assert adapters.packed_shape(4, 2, 6) == (3, 16)
    with pytest.raises(ValueError, match="multiple of 16"):
        adapters.packed_shape(16, 63, 64)


def test_learned_sigma_and_size_conditioning():
    assert adapters.learned_sigma(8, 4) and not adapters.learned_sigma(4, 4)
    assert adapters.size_condition(512) == ((512.0, 512.0), (1.0,))


def test_adapter_options_reach_the_prompt_encoder():
    assert adapters.adapter_for("FluxPipeline", options={"max_sequence_length": 77}
                                )._seq_kwargs() == {"max_sequence_length": 77}
    assert adapters.adapter_for("FluxPipeline")._seq_kwargs() == {}
    assert adapters.adapter_for("PixArtSigmaPipeline").sample_kwargs == {
        "use_resolution_binning": False}


def test_pack_matches_diffusers_and_unpack_inverts():
    torch = pytest.importorskip("torch")
    x = torch.randn(2, 4, 6, 8)
    packed = adapters.pack_latents(x)
    assert packed.shape == (2, 12, 16)
    assert torch.equal(adapters.unpack_latents(packed, 6, 8), x)
    try:
        from diffusers import FluxPipeline
    except Exception as exc:  # missing, or a broken transformers underneath
        pytest.skip(f"diffusers' FluxPipeline not importable: {exc}")
    assert torch.equal(packed, FluxPipeline._pack_latents(x, 2, 4, 6, 8))
    assert torch.equal(FluxPipeline._unpack_latents(packed, 6 * 8, 8 * 8, 8), x)


def test_flow_mix_endpoints_and_target():
    torch = pytest.importorskip("torch")
    x0, noise = torch.randn(2, 4, 2, 2), torch.randn(2, 4, 2, 2)
    noisy, target = adapters.flow_mix(x0, noise, torch.tensor([0.0, 1.0]))
    assert torch.equal(noisy[0], x0[0]) and torch.equal(noisy[1], noise[1])
    assert torch.equal(target, noise - x0)
    s = adapters.flow_sigmas(1000, torch.Generator().manual_seed(0), 3.0)
    assert 0 < float(s.min()) and float(s.max()) < 1 and float(s.mean()) > 0.6


def test_cat_padded_pads_prompt_length_with_zeros():
    torch = pytest.importorskip("torch")
    a, b = torch.ones(1, 3, 2), torch.ones(1, 5, 2)
    out = img.cat_padded([a, b])
    assert out.shape == (2, 5, 2) and float(out[0, 3:].abs().sum()) == 0
    masks = img.cat_padded([torch.ones(1, 3, dtype=torch.long), torch.ones(1, 5, dtype=torch.long)])
    assert masks.tolist() == [[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]]
    assert img.cat_padded([torch.ones(1, 6), torch.ones(1, 6)]).shape == (2, 6)


def test_pipeline_class_read_from_model_index(tmp_path):
    (tmp_path / "model_index.json").write_text(json.dumps(
        {"_class_name": "StableDiffusionXLPipeline"}))
    assert adapters.pipeline_class_name(str(tmp_path)) == "StableDiffusionXLPipeline"


def test_columns_by_alias_and_caption_optional_with_instance_prompt():
    assert img.resolve_columns(["file", "caption", "id"]) == {"image": "file", "caption": "caption"}
    assert img.resolve_columns(["path", "prompt"]) == {"image": "path", "caption": "prompt"}
    with pytest.raises(ValueError, match="caption.*instance_prompt"):
        img.resolve_columns(["image", "label"])
    assert img.resolve_columns(["image"], {"instance_prompt": "a sks dog"}) == {"image": "image"}
    assert img.resolve_columns(["pic", "text"], {"image_column": "pic"})["image"] == "pic"


def test_records_fill_missing_captions_from_instance_prompt():
    rows = [{"image": "a.png", "text": "red"}, {"image": "b.png", "text": ""}, {"image": "c.png"}]
    assert img.records(rows, {"instance_prompt": "sks"}) == [
        ("a.png", "red"), ("b.png", "sks"), ("c.png", "sks")]
    with pytest.raises(ValueError, match="no caption"):
        img.records(rows, {})


def test_folder_rows_from_metadata_or_sidecar_text(tmp_path):
    for n in ("a.png", "b.jpg", "notes.md"):
        (tmp_path / n).write_bytes(b"")
    (tmp_path / "a.txt").write_text("a red square\n")
    rows = img.folder_rows(str(tmp_path))
    assert [r.get("text") for r in rows] == ["a red square", None]
    assert rows[1]["image"].endswith("b.jpg")
    (tmp_path / "metadata.jsonl").write_text(json.dumps({"file_name": "b.jpg", "caption": "blue"}))
    rows = img.folder_rows(str(tmp_path))
    assert rows == [{"file_name": str(tmp_path / "b.jpg"), "caption": "blue"}]
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="No images"):
        img.folder_rows(str(tmp_path / "empty"))


def test_split_is_seeded_disjoint_and_keeps_a_train_row():
    train, held = img.split_indices(8, 0.25, 1)
    assert len(held) == 2 and not set(train) & set(held) and len(train) + len(held) == 8
    assert img.split_indices(8, 0.25, 1) == (train, held)
    assert len(img.split_indices(8, 3, 1)[1]) == 3
    assert img.split_indices(2, 0.9, 1)[0] and img.split_indices(5, 0, 1)[1] == []


def test_eval_prompts_default_to_heldout_captions_then_instance_prompt():
    assert img.eval_prompts({"eval_prompts": "x"}, ["a"]) == ["x"]
    assert img.eval_prompts({"eval_num_prompts": 2}, ["a", "a", "b", "c"]) == ["a", "b"]
    assert img.eval_prompts({"instance_prompt": "sks"}, []) == ["sks"]


def test_config_defaults_and_checks():
    t = img.ImageTrainer(config={"model": "m", "dataset": "d"})
    assert t.config["model_name"] == "m" and t.config["cache_latents"] is True
    with pytest.raises(ValueError, match="mixed_precision"):
        img.ImageTrainer(config={"model": "m", "dataset": "d", "mixed_precision": "fp8"})
    with pytest.raises(ValueError, match="dataset"):
        img.ImageTrainer(config={"model": "m"})


# -- real tiny runs ------------------------------------------------------------
def _tokenizer(path):
    """A CLIP BPE tokenizer over single letters, written locally (no network)."""
    from transformers import CLIPTokenizer
    letters = "abcdefghijklmnopqrstuvwxyz"
    vocab = {"<|startoftext|>": 0, "<|endoftext|>": 1, "!": 2}
    for ch in letters:
        vocab[ch] = len(vocab)
        vocab[ch + "</w>"] = len(vocab)
    path.mkdir(parents=True, exist_ok=True)
    (path / "vocab.json").write_text(json.dumps(vocab))
    (path / "merges.txt").write_text("#version: 0.2\n")
    return CLIPTokenizer(str(path / "vocab.json"), str(path / "merges.txt"),
                         pad_token="!", model_max_length=16), len(vocab)


def _clip_config(vocab, **kw):
    from transformers import CLIPTextConfig
    return CLIPTextConfig(bos_token_id=0, eos_token_id=1, pad_token_id=2, vocab_size=vocab,
                          hidden_size=16, intermediate_size=32, num_attention_heads=2,
                          num_hidden_layers=1, max_position_embeddings=16, **kw)


def _vae(blocks):
    from diffusers import AutoencoderKL
    return AutoencoderKL(in_channels=3, out_channels=3, latent_channels=4, norm_num_groups=2,
                         block_out_channels=blocks, layers_per_block=1,
                         down_block_types=["DownEncoderBlock2D"] * len(blocks),
                         up_block_types=["UpDecoderBlock2D"] * len(blocks))


def _sd_pipeline(root):
    import torch
    from diffusers import DDPMScheduler, StableDiffusionPipeline, UNet2DConditionModel
    from transformers import CLIPTextModel
    torch.manual_seed(0)
    tok, vocab = _tokenizer(root / "tok")
    unet = UNet2DConditionModel(
        sample_size=8, in_channels=4, out_channels=4, layers_per_block=1,
        block_out_channels=(8, 16), norm_num_groups=4, cross_attention_dim=16,
        attention_head_dim=4,
        down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"),
        up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"))
    pipe = StableDiffusionPipeline(
        vae=_vae((4, 8)), text_encoder=CLIPTextModel(_clip_config(vocab)), tokenizer=tok,
        unet=unet, scheduler=DDPMScheduler(num_train_timesteps=100), safety_checker=None,
        feature_extractor=None, requires_safety_checker=False)
    pipe.save_pretrained(root / "sd")
    return StableDiffusionPipeline, root / "sd"


def _sdxl_pipeline(root):
    import torch
    from diffusers import (EulerDiscreteScheduler, StableDiffusionXLPipeline,
                           UNet2DConditionModel)
    from transformers import CLIPTextModel, CLIPTextModelWithProjection
    torch.manual_seed(0)
    tok, vocab = _tokenizer(root / "tok")
    unet = UNet2DConditionModel(
        sample_size=8, in_channels=4, out_channels=4, layers_per_block=1,
        block_out_channels=(8, 16), norm_num_groups=4, cross_attention_dim=32,
        attention_head_dim=4, addition_embed_type="text_time", addition_time_embed_dim=8,
        projection_class_embeddings_input_dim=8 * 6 + 16,
        down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"),
        up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"))
    pipe = StableDiffusionXLPipeline(
        vae=_vae((4, 8)), text_encoder=CLIPTextModel(_clip_config(vocab)), tokenizer=tok,
        text_encoder_2=CLIPTextModelWithProjection(_clip_config(vocab, projection_dim=16)),
        tokenizer_2=tok, unet=unet,
        scheduler=EulerDiscreteScheduler(num_train_timesteps=100,
                                         prediction_type="v_prediction"))
    pipe.save_pretrained(root / "sdxl")
    return StableDiffusionXLPipeline, root / "sdxl"


# SD3 without its T5 encoder, the way it is commonly loaded to save memory.
NO_T5 = {"text_encoder_3": None, "tokenizer_3": None}


def _sd3_pipeline(root):
    import torch
    from diffusers import (FlowMatchEulerDiscreteScheduler, SD3Transformer2DModel,
                           StableDiffusion3Pipeline)
    from transformers import CLIPTextModelWithProjection
    torch.manual_seed(0)
    tok, vocab = _tokenizer(root / "tok")
    transformer = SD3Transformer2DModel(
        sample_size=16, patch_size=1, in_channels=4, out_channels=4, num_layers=1,
        attention_head_dim=8, num_attention_heads=2, caption_projection_dim=16,
        joint_attention_dim=32, pooled_projection_dim=32)
    enc = [CLIPTextModelWithProjection(_clip_config(vocab, projection_dim=16)) for _ in "ab"]
    vae = _vae((4,))
    vae.register_to_config(shift_factor=0.06, scaling_factor=1.5)
    pipe = StableDiffusion3Pipeline(
        transformer=transformer, scheduler=FlowMatchEulerDiscreteScheduler(shift=3.0),
        vae=vae, text_encoder=enc[0], tokenizer=tok, text_encoder_2=enc[1],
        tokenizer_2=tok, text_encoder_3=None, tokenizer_3=None)
    pipe.save_pretrained(root / "sd3")
    return StableDiffusion3Pipeline, root / "sd3"


def _images(folder, captions):
    from PIL import Image
    folder.mkdir()
    colours = [(200, 30, 30), (30, 200, 30), (30, 30, 200), (200, 200, 30)]
    meta = []
    for i in range(8):
        name = f"{i}.png"
        Image.new("RGB", (20 + i, 18), colours[i % 4]).save(folder / name)
        if captions:
            meta.append(json.dumps({"file_name": name, "text": f"a {'rgby'[i % 4]} square"}))
    if captions:
        (folder / "metadata.jsonl").write_text("\n".join(meta))
    return folder


def _clip_model(root, vocab_tok_dir):
    from transformers import (CLIPImageProcessor, CLIPModel, CLIPProcessor,
                              CLIPConfig, CLIPVisionConfig)
    tok, vocab = _tokenizer(vocab_tok_dir)
    cfg = CLIPConfig(text_config=_clip_config(vocab).to_dict(), projection_dim=8,
                     vision_config=CLIPVisionConfig(hidden_size=16, intermediate_size=32,
                                                    num_attention_heads=2, num_hidden_layers=1,
                                                    image_size=16, patch_size=8).to_dict())
    CLIPModel(cfg).save_pretrained(root)
    proc = CLIPImageProcessor(size={"shortest_edge": 16}, crop_size={"height": 16, "width": 16})
    CLIPProcessor(image_processor=proc, tokenizer=tok).save_pretrained(root)
    return str(root)


def _run(tmp_path, pipeline_dir, data, **extra):
    config = {"model_name": str(pipeline_dir), "dataset": str(data), "resolution": 16,
              "max_steps": 2, "learning_rate": 5e-2, "lora_r": 4, "eval_size": 0.25,
              "eval_inference_steps": 2, "train_batch_size": 2, "device": "cpu",
              "output_dir": str(tmp_path / "out"), "logging_steps": 1, **extra}
    report = img.ImageTrainer(config=config).train()
    out = tmp_path / "out" / "final"
    saved = json.loads((out / "eval.json").read_text())
    assert saved["base"]["denoise_loss"] > 0 and saved["tuned"]["denoise_loss"] > 0
    assert saved == json.loads(json.dumps(report, default=float))
    assert (out / "samples_base.png").exists() and (out / "samples_tuned.png").exists()
    card = (out / "README.md").read_text()
    assert "tags: [praisonai-train, image]" in card and "| denoise_loss |" in card
    return out, saved


def _reloads_and_changes_output(cls, pipeline_dir, out, denoiser, prompt, **load):
    import numpy as np
    import torch
    pipe = cls.from_pretrained(str(pipeline_dir), **load)
    pipe.set_progress_bar_config(disable=True)

    def sample():
        return np.asarray(pipe(prompt, num_inference_steps=2, height=16, width=16,
                               generator=torch.Generator().manual_seed(0),
                               output_type="np").images)

    before = sample()
    pipe.load_lora_weights(str(out))
    assert any("lora" in n for n, _ in getattr(pipe, denoiser).named_modules())
    assert not np.allclose(before, sample())


def test_tiny_stable_diffusion_lora_trains_evaluates_and_reloads(tmp_path):
    pytest.importorskip("diffusers")
    pytest.importorskip("peft")
    cls, sd = _sd_pipeline(tmp_path)
    clip = _clip_model(tmp_path / "clip", tmp_path / "cliptok")
    out, report = _run(tmp_path, sd, _images(tmp_path / "data", captions=True),
                       eval_clip_model=clip)
    assert report["adapter"] == "UNetAdapter" and report["train_rows"] == 6
    assert report["eval_prompts"] and set(report["base"]) == {"denoise_loss", "clip_score"}
    assert 0 <= report["tuned"]["clip_score"] <= 100
    assert (out / "pytorch_lora_weights.safetensors").exists()
    _reloads_and_changes_output(cls, sd, out, "unet", "a r square")


def test_tiny_sd3_flow_matching_lora_with_instance_prompt(tmp_path):
    pytest.importorskip("diffusers")
    pytest.importorskip("peft")
    cls, sd3 = _sd3_pipeline(tmp_path)
    out, report = _run(tmp_path, sd3, _images(tmp_path / "data", captions=False),
                       instance_prompt="a sks square", random_flip=True,
                       cache_latents=False, image_family="sd3", model_kwargs=NO_T5)
    assert report["adapter"] == "FlowTransformerAdapter"
    assert report["eval_prompts"] == ["a sks square"]
    _reloads_and_changes_output(cls, sd3, out, "transformer", "a sks square", **NO_T5)


def test_tiny_sdxl_v_prediction_lora_trains_and_reloads(tmp_path):
    pytest.importorskip("diffusers")
    pytest.importorskip("peft")
    cls, sdxl = _sdxl_pipeline(tmp_path)
    out, report = _run(tmp_path, sdxl, _images(tmp_path / "data", captions=True))
    assert report["adapter"] == "SDXLAdapter"
    _reloads_and_changes_output(cls, sdxl, out, "unet", "a g square")


# -- Flux, Qwen-Image, PixArt ----------------------------------------------------
def _byte_tokenizer(path, max_len, **specials):
    """A byte-level BPE tokenizer (any text, no merges), written locally."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast
    alphabet = pre_tokenizers.ByteLevel.alphabet()
    vocab = {t: i for i, t in enumerate(list(specials.values()) + sorted(alphabet))}
    tok = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, model_max_length=max_len, **specials)
    fast.save_pretrained(path)
    return PreTrainedTokenizerFast.from_pretrained(path), len(vocab)


def _t5(path, d_model):
    from transformers import T5Config, T5EncoderModel
    tok, vocab = _byte_tokenizer(path, 32, pad_token="<pad>", eos_token="</s>",
                                 unk_token="<unk>")
    cfg = T5Config(vocab_size=vocab, d_model=d_model, d_kv=8, d_ff=32, num_layers=1,
                   num_heads=2, pad_token_id=0, eos_token_id=1, decoder_start_token_id=0)
    return tok, T5EncoderModel(cfg)


def _flux_pipeline(root):
    import torch
    from diffusers import FlowMatchEulerDiscreteScheduler, FluxPipeline, FluxTransformer2DModel
    from transformers import CLIPTextModel
    torch.manual_seed(0)
    tok, vocab = _tokenizer(root / "tok")
    t5_tok, t5 = _t5(root / "t5tok", 32)
    transformer = FluxTransformer2DModel(
        patch_size=1, in_channels=16, num_layers=1, num_single_layers=1, attention_head_dim=16,
        num_attention_heads=2, joint_attention_dim=32, pooled_projection_dim=16,
        guidance_embeds=True, axes_dims_rope=[4, 4, 8])
    vae = _vae((4,))
    vae.register_to_config(shift_factor=0.06, scaling_factor=1.5)
    pipe = FluxPipeline(
        scheduler=FlowMatchEulerDiscreteScheduler(shift=3.0, use_dynamic_shifting=True),
        vae=vae, text_encoder=CLIPTextModel(_clip_config(vocab)), tokenizer=tok,
        text_encoder_2=t5, tokenizer_2=t5_tok, transformer=transformer)
    pipe.save_pretrained(root / "flux")
    return FluxPipeline, root / "flux"


def _qwen_pipeline(root):
    import torch
    from diffusers import (AutoencoderKLQwenImage, FlowMatchEulerDiscreteScheduler,
                           QwenImagePipeline, QwenImageTransformer2DModel)
    from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration
    torch.manual_seed(0)
    tok, vocab = _byte_tokenizer(root / "qtok", 64, pad_token="<|endoftext|>")
    transformer = QwenImageTransformer2DModel(
        patch_size=2, in_channels=16, out_channels=4, num_layers=1, attention_head_dim=16,
        num_attention_heads=3, joint_attention_dim=16, guidance_embeds=False,
        axes_dims_rope=(8, 4, 4))
    vae = AutoencoderKLQwenImage(base_dim=24, z_dim=4, dim_mult=[1, 2, 4], num_res_blocks=1,
                                 temperal_downsample=[False, True],
                                 latents_mean=[0.1, -0.2, 0.0, 0.3],
                                 latents_std=[1.5, 0.8, 1.0, 2.0])
    cfg = Qwen2_5_VLConfig(
        text_config={"hidden_size": 16, "intermediate_size": 16, "num_hidden_layers": 1,
                     "num_attention_heads": 2, "num_key_value_heads": 2, "vocab_size": vocab,
                     "rope_scaling": {"mrope_section": [1, 1, 2], "rope_type": "default",
                                      "type": "default"}, "rope_theta": 1000000.0},
        vision_config={"depth": 1, "hidden_size": 16, "intermediate_size": 16, "num_heads": 2,
                       "out_hidden_size": 16},
        hidden_size=16, vocab_size=vocab)
    pipe = QwenImagePipeline(
        scheduler=FlowMatchEulerDiscreteScheduler(shift=3.0, use_dynamic_shifting=True),
        vae=vae, text_encoder=Qwen2_5_VLForConditionalGeneration(cfg).eval(), tokenizer=tok,
        transformer=transformer)
    pipe.save_pretrained(root / "qwen")
    return QwenImagePipeline, root / "qwen"


def _pixart_pipeline(root, alpha):
    import torch
    from diffusers import (DDIMScheduler, PixArtAlphaPipeline, PixArtSigmaPipeline,
                           PixArtTransformer2DModel)
    torch.manual_seed(0)
    tok, t5 = _t5(root / "t5tok", 32)
    transformer = PixArtTransformer2DModel(
        # sample_size 128 (PixArt-alpha 1024) switches on resolution/aspect conditioning
        sample_size=128 if alpha else 8, num_layers=1, patch_size=2, attention_head_dim=8, num_attention_heads=3,
        caption_channels=32, in_channels=4, cross_attention_dim=24, out_channels=8,
        attention_bias=True, activation_fn="gelu-approximate", num_embeds_ada_norm=1000,
        norm_type="ada_norm_single", norm_elementwise_affine=False, norm_eps=1e-6)
    assert transformer.use_additional_conditions == alpha
    cls = PixArtAlphaPipeline if alpha else PixArtSigmaPipeline
    sched = DDIMScheduler(num_train_timesteps=100,
                          prediction_type="v_prediction" if alpha else "epsilon")
    pipe = cls(tokenizer=tok, text_encoder=t5, vae=_vae((4, 8)), transformer=transformer,
               scheduler=sched)
    pipe.save_pretrained(root / "pixart")
    return cls, root / "pixart"


def _matches_pipeline_step(cls, pipeline_dir, family, prompt, **call):
    """The adapter's prediction (encode -> predict at sigma * timestep_scale, in VAE
    latent shape) equals the transformer output inside the pipeline's own first
    denoising step: packing, position ids, guidance, timestep scale and mask."""
    import torch
    pipe = cls.from_pretrained(str(pipeline_dir))
    pipe.set_progress_bar_config(disable=True)
    ad = adapters.adapter_for("", family, {"max_sequence_length": 16,
                                           "train_guidance_scale": 3.5})
    seen = {}

    def hook(_mod, args, kwargs, output):
        seen.setdefault("call", (kwargs, output[0]))

    handle = pipe.transformer.register_forward_hook(hook, with_kwargs=True)
    pipe(prompt, num_inference_steps=1, height=16, width=16, max_sequence_length=16,
         generator=torch.Generator().manual_seed(0), output_type="latent", **call)
    handle.remove()
    kwargs, expected = seen["call"]
    packed, sigma = kwargs["hidden_states"], kwargs["timestep"]  # the transformer gets sigma
    lat_hw = int(round((packed.shape[1]) ** 0.5)) * 2
    noisy = adapters.unpack_latents(packed, lat_hw, lat_hw)
    if family == "qwen-image":
        noisy = noisy.unsqueeze(2)
    with torch.no_grad():
        cond = ad.encode(pipe, [prompt], 16)
        pred = ad.predict(pipe, noisy, sigma * ad.timestep_scale, cond)
    want = adapters.unpack_latents(expected, lat_hw, lat_hw)
    assert torch.allclose(pred.reshape(want.shape), want, atol=1e-5)


def test_tiny_flux_lora_with_guidance_embedding_trains_and_reloads(tmp_path):
    pytest.importorskip("diffusers")
    pytest.importorskip("peft")
    cls, flux = _flux_pipeline(tmp_path)
    out, report = _run(tmp_path, flux, _images(tmp_path / "data", captions=True),
                       max_sequence_length=16, eval_guidance_scale=3.5)
    assert report["adapter"] == "FluxAdapter"
    _reloads_and_changes_output(cls, flux, out, "transformer", "a b square",
                                max_sequence_length=16)
    _matches_pipeline_step(cls, flux, "flux", "a b square", guidance_scale=3.5)


def test_tiny_qwen_image_lora_trains_and_reloads(tmp_path):
    pytest.importorskip("diffusers")
    pytest.importorskip("peft")
    cls, qwen = _qwen_pipeline(tmp_path)
    out, report = _run(tmp_path, qwen, _images(tmp_path / "data", captions=True),
                       cache_latents=False, random_flip=True)
    assert report["adapter"] == "QwenImageAdapter"
    _reloads_and_changes_output(cls, qwen, out, "transformer", "a y square")
    _matches_pipeline_step(cls, qwen, "qwen-image", "a y square")


@pytest.mark.parametrize("alpha", [False, True], ids=["sigma-epsilon", "alpha-v-sizecond"])
def test_tiny_pixart_peft_lora_trains_and_reloads(tmp_path, alpha):
    pytest.importorskip("diffusers")
    peft = pytest.importorskip("peft")
    import numpy as np
    import torch
    cls, pixart = _pixart_pipeline(tmp_path, alpha)
    out, report = _run(tmp_path, pixart, _images(tmp_path / "data", captions=True),
                       max_sequence_length=16)
    assert report["adapter"] == "PixArtAdapter"
    assert (out / "adapter_config.json").exists()
    pipe = cls.from_pretrained(str(pixart))
    pipe.set_progress_bar_config(disable=True)

    def sample():
        return np.asarray(pipe("a r square", num_inference_steps=2, height=16, width=16,
                               use_resolution_binning=False, max_sequence_length=16,
                               generator=torch.Generator().manual_seed(0),
                               output_type="np").images)

    before = sample()
    pipe.transformer = peft.PeftModel.from_pretrained(pipe.transformer, str(out))
    tuned = sample()
    assert not np.allclose(before, tuned)


def test_tiny_stable_diffusion_bf16_with_an_upcast_vae_samples_and_trains(tmp_path):
    """bf16 run of an SD 1.5 pipeline whose VAE asks for force_upcast (the
    AutoencoderKL default): the pipeline hands the VAE bf16 latents when it
    samples, which a float32 VAE refused (seen on segmind/tiny-sd)."""
    pytest.importorskip("diffusers")
    pytest.importorskip("peft")
    _, sd = _sd_pipeline(tmp_path)
    _, report = _run(tmp_path, sd, _images(tmp_path / "data", captions=True),
                     mixed_precision="bf16")
    assert report["adapter"] == "UNetAdapter"


def test_tiny_sd_killed_mid_loop_resumes_to_the_same_weights(tmp_path, capsys):
    """Killed at step 3 of 4 (checkpoints every 2): the rerun resumes from
    checkpoint-2, skips the base eval and ends on exactly the weights of an
    uninterrupted run."""
    pytest.importorskip("diffusers")
    pytest.importorskip("peft")
    from safetensors.torch import load_file
    _, sd = _sd_pipeline(tmp_path)
    data = _images(tmp_path / "data", captions=True)
    base = {"model_name": str(sd), "dataset": str(data), "resolution": 16, "max_steps": 4,
            "save_steps": 2, "learning_rate": 5e-2, "lora_r": 4, "eval_size": 0.25,
            "eval_inference_steps": 2, "train_batch_size": 2, "device": "cpu",
            "logging_steps": 1}
    img.ImageTrainer(config={**base, "output_dir": str(tmp_path / "whole")}).train()

    cfg = {**base, "output_dir": str(tmp_path / "out")}
    calls, real = [], img.ImageTrainer.denoise_loss

    def crashing(self, *a, **kw):
        import torch
        calls.append(torch.is_grad_enabled())  # True only in training steps
        if sum(calls) == 3:
            raise KeyboardInterrupt("killed")
        return real(self, *a, **kw)

    img.ImageTrainer.denoise_loss = crashing
    try:
        with pytest.raises(KeyboardInterrupt):
            img.ImageTrainer(config=cfg).train()
    finally:
        img.ImageTrainer.denoise_loss = real
    evals = []
    real_eval = img.ImageTrainer.heldout_loss
    img.ImageTrainer.heldout_loss = lambda self, items: evals.append(1) or real_eval(self, items)
    try:
        capsys.readouterr()
        report = img.ImageTrainer(config=cfg).train()
    finally:
        img.ImageTrainer.heldout_loss = real_eval
    assert "checkpoint-2" in capsys.readouterr().out
    assert len(evals) == 1 and report["train"] == {"global_step": 4}  # tuned eval only
    name = "pytorch_lora_weights.safetensors"
    whole = load_file(str(tmp_path / "whole" / "final" / name))
    resumed = load_file(str(tmp_path / "out" / "final" / name))
    assert whole.keys() == resumed.keys()
    assert all(torch_equal(whole[k], resumed[k]) for k in whole)


def torch_equal(a, b):
    import torch
    return torch.allclose(a.float(), b.float(), atol=1e-6)


# ---- Z-Image (Turbo) and Qwen-Image-2.1, diffusers 0.43 ------------------------------
CHAT = ("{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n"
        "{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")


def _zimage_pipeline(root):
    import torch
    from diffusers import (FlowMatchEulerDiscreteScheduler, ZImagePipeline,
                           ZImageTransformer2DModel)
    from transformers import Qwen3Config, Qwen3Model
    torch.manual_seed(0)
    tok, vocab = _byte_tokenizer(root / "ztok", 600, pad_token="<|endoftext|>")
    tok.chat_template = CHAT
    tok.save_pretrained(root / "ztok")
    transformer = ZImageTransformer2DModel(
        in_channels=4, dim=32, n_layers=1, n_refiner_layers=1, n_heads=2, n_kv_heads=2,
        cap_feat_dim=16, axes_dims=[4, 6, 6], axes_lens=[512, 32, 32])
    text = Qwen3Model(Qwen3Config(vocab_size=vocab, hidden_size=16, intermediate_size=16,
                                  num_hidden_layers=2, num_attention_heads=2,
                                  num_key_value_heads=2, head_dim=8,
                                  max_position_embeddings=1024)).eval()
    vae = _vae((4,))
    vae.register_to_config(shift_factor=0.06, scaling_factor=1.5)
    pipe = ZImagePipeline(scheduler=FlowMatchEulerDiscreteScheduler(shift=3.0), vae=vae,
                          text_encoder=text, tokenizer=tok, transformer=transformer)
    pipe.save_pretrained(root / "zimage")
    return ZImagePipeline, root / "zimage"


def test_zimage_and_qwen_image_21_by_class_and_short_name():
    for cls, family, adapter in [("ZImagePipeline", "z-image", "ZImageAdapter"),
                                 ("QwenImage21Pipeline", "qwen-image-2.1", "QwenImage21Adapter")]:
        for ad in (adapters.adapter_for(cls), adapters.adapter_for("", family)):
            assert type(ad).__name__ == adapter and (ad.denoiser, ad.objective) == (
                "transformer", "flow")
    assert adapters.adapter_for("", "Z_Image").eval_steps == 8  # Turbo is distilled
    assert adapters.adapter_for("StableDiffusionPipeline").eval_steps == 25


def test_tiny_zimage_lora_trains_and_reloads_and_matches_the_pipeline_step(tmp_path):
    pytest.importorskip("diffusers")
    pytest.importorskip("peft")
    import torch
    cls, zimage = _zimage_pipeline(tmp_path)
    out, report = _run(tmp_path, zimage, _images(tmp_path / "data", captions=True),
                       max_sequence_length=16, eval_inference_steps=2, cache_latents=True)
    assert report["adapter"] == "ZImageAdapter"
    _reloads_and_changes_output(cls, zimage, out, "transformer", "a g square",
                                guidance_scale=0.0)

    pipe = cls.from_pretrained(str(zimage))
    pipe.set_progress_bar_config(disable=True)
    seen = {}

    def hook(_mod, args, kwargs, output):
        seen.setdefault("call", (args, output[0]))

    handle = pipe.transformer.register_forward_hook(hook, with_kwargs=True)
    pipe("a g square", num_inference_steps=1, height=16, width=16, guidance_scale=0.0,
         max_sequence_length=16, generator=torch.Generator().manual_seed(0),
         output_type="latent")
    handle.remove()
    (xs, t, _caps), expected = seen["call"]
    sigma = 1 - t  # the pipeline feeds the transformer 1 - sigma
    ad = adapters.adapter_for("", "z-image", {"max_sequence_length": 16})
    with torch.no_grad():
        pred = ad.predict(pipe, torch.stack(xs).squeeze(2), sigma * ad.timestep_scale,
                          ad.encode(pipe, ["a g square"], 16))
    # the scheduler steps with -transformer output, which is what predict returns
    assert torch.allclose(pred, -torch.stack(expected).squeeze(2), atol=1e-5)


def _qwen21_pipeline(root):
    pytest.importorskip("torchvision")  # transformers' Qwen3-VL video processor needs it
    import torch
    from diffusers import (AutoencoderKLQwenImage21, FlowMatchEulerDiscreteScheduler,
                           QwenImage21Pipeline, QwenImage21Transformer2DModel)
    from transformers import (Qwen2VLImageProcessor, Qwen3VLConfig,
                              Qwen3VLForConditionalGeneration, Qwen3VLProcessor,
                              Qwen3VLVideoProcessor)
    torch.manual_seed(0)
    tok, _ = _byte_tokenizer(root / "q21tok", 600, pad_token="<|endoftext|>")
    tok.add_special_tokens({"additional_special_tokens": [
        "<|im_start|>", "<|im_end|>", "<|image_pad|>", "<|vision_start|>", "<|vision_end|>",
        "<|video_pad|>"]})
    chat = ("{% for m in messages %}<|im_start|>{{ m['role'] }}\n{% if m['content'] is string %}"
            "{{ m['content'] }}{% else %}{% for c in m['content'] %}{{ c['text'] }}{% endfor %}"
            "{% endif %}<|im_end|>\n{% endfor %}")
    tok.chat_template = chat
    proc = Qwen3VLProcessor(image_processor=Qwen2VLImageProcessor(), tokenizer=tok,
                            video_processor=Qwen3VLVideoProcessor(), chat_template=chat)
    ids = {n: tok.convert_tokens_to_ids(t) for n, t in (
        ("image_token_id", "<|image_pad|>"), ("video_token_id", "<|video_pad|>"),
        ("vision_start_token_id", "<|vision_start|>"), ("vision_end_token_id", "<|vision_end|>"))}
    text = Qwen3VLForConditionalGeneration(Qwen3VLConfig(
        text_config={"vocab_size": len(tok), "hidden_size": 16, "intermediate_size": 16,
                     "num_hidden_layers": 2, "num_attention_heads": 2, "num_key_value_heads": 2,
                     "head_dim": 8, "rope_scaling": {"rope_type": "default",
                                                     "mrope_section": [2, 1, 1]}},
        vision_config={"depth": 1, "hidden_size": 16, "intermediate_size": 16, "num_heads": 2,
                       "out_hidden_size": 16, "deepstack_visual_indexes": [0]}, **ids)).eval()
    vae = AutoencoderKLQwenImage21(
        base_dim=8, decoder_base_dim=8, z_dim=4, dim_mult=[1, 1, 1, 1, 1], num_res_blocks=1,
        temperal_downsample=[False, True, True, True], latents_mean=[0.1, -0.2, 0.0, 0.3],
        latents_std=[1.5, 0.8, 1.0, 2.0])
    transformer = QwenImage21Transformer2DModel(
        in_channels=4, out_channels=4, num_layers=1, attention_head_dim=16,
        num_attention_heads=2, context_in_dim=16, axes_dims_rope=(4, 6, 6))
    pipe = QwenImage21Pipeline(
        scheduler=FlowMatchEulerDiscreteScheduler(shift=3.0, use_dynamic_shifting=True),
        vae=vae, text_encoder=text, processor=proc, transformer=transformer)
    pipe.save_pretrained(root / "qwen21")
    return QwenImage21Pipeline, root / "qwen21"


def test_tiny_qwen_image_21_lora_trains_and_reloads_and_matches_the_pipeline_step(tmp_path):
    pytest.importorskip("diffusers")
    pytest.importorskip("peft")
    import torch
    cls, qwen = _qwen21_pipeline(tmp_path)
    out, report = _run(tmp_path, qwen, _images(tmp_path / "data", captions=True),
                       resolution=32, eval_inference_steps=2, cache_latents=False)
    assert report["adapter"] == "QwenImage21Adapter"

    pipe = cls.from_pretrained(str(qwen))
    pipe.set_progress_bar_config(disable=True)

    def sample():
        return pipe("a y square", num_inference_steps=2, height=32, width=32,
                    generator=torch.Generator().manual_seed(0), output_type="np").images

    import numpy as np
    before = np.asarray(sample())
    pipe.load_lora_weights(str(out))
    assert any("lora" in n for n, _ in pipe.transformer.named_modules())
    assert not np.allclose(before, np.asarray(sample()))

    seen = {}

    def hook(_mod, args, kwargs, output):
        seen.setdefault("call", (kwargs, output[0]))

    pipe = cls.from_pretrained(str(qwen))
    pipe.set_progress_bar_config(disable=True)
    handle = pipe.transformer.register_forward_hook(hook, with_kwargs=True)
    pipe("a y square", num_inference_steps=1, height=32, width=32,
         generator=torch.Generator().manual_seed(0), output_type="latent")
    handle.remove()
    kwargs, expected = seen["call"]
    tokens = kwargs["hidden_states"]  # (1, 4 tokens, C): the unpatched latents
    noisy = tokens.transpose(1, 2).reshape(1, tokens.shape[2], 1, 2, 2)
    ad = adapters.adapter_for("", "qwen-image-2.1")
    with torch.no_grad():
        pred = ad.predict(pipe, noisy, kwargs["timestep"] * ad.timestep_scale,
                          ad.encode(pipe, ["a y square"], 32))
    want = expected[:, -tokens.shape[1]:]  # the pipeline keeps the target image's tokens
    assert torch.allclose(pred.reshape(1, tokens.shape[2], 4).transpose(1, 2), want, atol=1e-5)


# ---- a diffusers too old for the pipeline class is refused up front ------------------
@pytest.mark.parametrize("family, cls", [("z-image", "ZImagePipeline"),
                                         ("qwen-image-2.1", "QwenImage21Pipeline")])
def test_old_diffusers_without_the_pipeline_class_is_refused_with_versions(
        monkeypatch, family, cls):
    import sys
    import types
    fake = types.ModuleType("diffusers")
    fake.__version__ = "0.41.2"
    monkeypatch.setitem(sys.modules, "diffusers", fake)
    ad = adapters.adapter_for("", family)
    with pytest.raises(RuntimeError, match=rf"{cls}.*diffusers>=0\.43\.0.*installed 0\.41\.2"):
        adapters.require_pipeline_class(ad)
    setattr(fake, cls, object)  # a diffusers that has it passes
    adapters.require_pipeline_class(ad)


def test_families_with_older_pipelines_need_no_class_check():
    assert adapters.require_pipeline_class(adapters.adapter_for("", "flux")) is None
