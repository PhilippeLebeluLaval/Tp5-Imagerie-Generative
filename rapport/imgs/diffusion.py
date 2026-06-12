import numpy as np
import torch
from PIL import Image
from tqdm.auto import tqdm


@torch.no_grad()
def generate_image(
    pipe,
    prompt: str,
    image,  # Image PIL d'entrée
    mask,   # Masque PIL (blanc = régénérer, noir = conserver)
    num_inference_steps: int = 25,
    guidance_scale: float = 7.5,
    height: int = 512,
    width: int = 512,
    generator: torch.Generator | None = None,
):
    device = pipe.device

    # =========================
    # 1. ENCODAGE DU TEXTE
    # =========================
    text_inputs = pipe.tokenizer(
        prompt,
        padding="max_length",
        max_length=pipe.tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt",
    )
    text_embeddings = pipe.text_encoder(text_inputs.input_ids.to(device))[0]

    uncond_input = pipe.tokenizer(
        [""],
        padding="max_length",
        max_length=pipe.tokenizer.model_max_length,
        return_tensors="pt",
    )
    uncond_embeddings = pipe.text_encoder(uncond_input.input_ids.to(device))[0]

    prompt_embeds = torch.cat([uncond_embeddings, text_embeddings])

    # =========================
    # 2. PRÉPARATION IMAGE + MASQUE
    # =========================
    image = image.resize((width, height), Image.Resampling.LANCZOS)
    mask = mask.resize((width, height), Image.Resampling.LANCZOS)

    # Image -> tensor [-1, 1]
    img_array = np.array(image.convert("RGB")).astype(np.float32) / 127.5 - 1.0
    img_tensor = torch.from_numpy(img_array).permute(2, 0, 1).unsqueeze(0).to(
        device, dtype=text_embeddings.dtype
    )

    # Encoder image -> latents
    init_latents_orig = pipe.vae.encode(img_tensor).latent_dist.sample(generator=generator)
    init_latents_orig = init_latents_orig * pipe.vae.config.scaling_factor

    # Masque -> tensor [0,1]
    mask_array = np.array(mask.convert("L")).astype(np.float32) / 255.0
    mask_tensor = torch.from_numpy(mask_array).unsqueeze(0).unsqueeze(0).to(
        device, dtype=text_embeddings.dtype
    )

    # Resize masque -> espace latent
    mask_latent = torch.nn.functional.interpolate(
        mask_tensor,
        size=(height // 8, width // 8),
        mode="nearest"
    )

    # =========================
    # 3. TIMESTEPS
    # =========================
    pipe.scheduler.set_timesteps(num_inference_steps, device=device)
    timesteps = pipe.scheduler.timesteps

    # =========================
    # 4. LATENTS INITIAUX (BRUIT)
    # =========================
    latents = torch.randn(
        (1, pipe.unet.config.in_channels, height // 8, width // 8),
        generator=generator,
        device=device,
        dtype=text_embeddings.dtype,
    )
    latents = latents * pipe.scheduler.init_noise_sigma

    # =========================
    # 5. DENOISING LOOP + INPAINTING
    # =========================
    for i, t in enumerate(tqdm(timesteps, desc="Denoising")):

        # CFG
        latent_model_input = torch.cat([latents] * 2)
        latent_model_input = pipe.scheduler.scale_model_input(latent_model_input, t)

        noise_pred = pipe.unet(
            latent_model_input,
            t,
            encoder_hidden_states=prompt_embeds,
        ).sample

        noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
        noise_pred = noise_pred_uncond + guidance_scale * (
            noise_pred_text - noise_pred_uncond
        )

        # Étape du scheduler
        latents = pipe.scheduler.step(noise_pred, t, latents).prev_sample

        # =========================
        # 🔥 INPAINTING
        # =========================
        if i < len(timesteps) - 1:
            t_prev = timesteps[i + 1]

            noise = torch.randn_like(init_latents_orig)
            t_prev_tensor = torch.tensor([t_prev.item()], device=device)

            noisy_orig_latents = pipe.scheduler.add_noise(
                init_latents_orig,
                noise,
                t_prev_tensor
            )

            # Fusion :
            # - zones noires (0) -> garder original
            # - zones blanches (1) -> générer
            latents = (1 - mask_latent) * noisy_orig_latents + mask_latent * latents

    # =========================
    # 6. DÉCODAGE
    # =========================
    latents = latents / pipe.vae.config.scaling_factor
    image = pipe.vae.decode(latents).sample

    image = (image / 2 + 0.5).clamp(0, 1)

    image = image.cpu().permute(0, 2, 3, 1).numpy()
    pil_image = pipe.numpy_to_pil(image)[0]

    return pil_image
