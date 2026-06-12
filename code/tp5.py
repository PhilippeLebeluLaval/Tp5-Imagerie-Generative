import torch
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler

from diffusion import generate_image
from PIL import Image


def main(guidance_scale, prompt, image, mask, result_name) -> None:

    #torch.set_num_threads(8)

    # Charger un modèle de type Stable Diffusion
    pipe = StableDiffusionPipeline.from_pretrained("nota-ai/bk-sdm-small-2m")

    # Déplacer sur GPU si disponible

    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipe = pipe.to(device)



    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)

    # Texte pour la génération
    #prompt = "a tropical bird sitting on a branch of a tree"
    #prompt = "Un astronaute chevauchant un cheval sur Mars"


    # Générateur aligné sur le device (CPU/CUDA) pour éviter les erreurs de device mismatch
    generator = torch.Generator(device=device).manual_seed(42)

    # Appeler notre boucle de diffusion minimale
    image = generate_image(
        pipe=pipe,
        prompt=prompt,
        image=image,
        mask=mask,
        num_inference_steps=10,
        guidance_scale=guidance_scale,
        height=512,
        width=512,
        generator=generator,
    )

    image.save(result_name)


if __name__ == "__main__":
    #main(7.5)
    #guidance_scale = [0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 7.5, 10.0, 15.0, 20.0, 40.0, 60.0]
    #for guidance_scale in guidance_scale:
        #main(guidance_scale)

    # 3. Inpainting

    chateau_frontenac = Image.open("imgs/chateau_frontenac.png").convert("RGB")
    chateau_frontenac_mask = Image.open("imgs/chateau_frontenac_mask.png").convert("L")

    main(15, "clown", chateau_frontenac, chateau_frontenac_mask, "chateau_frontenac_clown.png")

    tour_de_pise = Image.open("imgs/pisa.png").convert("RGB")
    tour_de_pise_mask = Image.open("imgs/pisa_mask.png").convert("L")

    main(15, "Skyscraper", tour_de_pise, tour_de_pise_mask, "tour_de_pise_SkyScraper.png")

    moulin = Image.open("imgs/moulin.png").convert("RGB")
    moulin_mask = Image.open("imgs/moulin_mask.png").convert("L")

    main(7.5, "Hot air balloon", moulin, moulin_mask, "moulin_HotAirBalloon.png")

    # 4. Supression

    main(10, "Castle", chateau_frontenac, chateau_frontenac_mask, "chateau_frontenac_suppression.png")

    main(10, "Clear Sky", tour_de_pise, tour_de_pise_mask, "tour_de_pise_suppression.png")

    graffiti = Image.open("imgs/graffiti.png").convert("RGB")
    graffiti_mask = Image.open("imgs/graffiti_mask.png").convert("L")
    main(10, "Brick wall", graffiti, graffiti_mask, "graffiti_supression.png")

    voilier = Image.open("imgs/voilier.png").convert("RGB")
    voilier_mask = Image.open("voilier_mask.png").convert("L")
    main(10, "A wavy ocean", voilier, voilier_mask, "voilier_supression.png")



    # 5. Remplacement

    pyramides = Image.open("imgs/pyramides.webp").convert("RGB")
    pyramides_mask = Image.open("imgs/pyramides_mask.png").convert("L")
    main(7.5, "Snow", pyramides, pyramides_mask, "pyramides_remplacement.png")

    baie_beauport = Image.open("imgs/baie_beauport.avif").convert("RGB")
    baie_beauport_mask = Image.open("imgs/baie_beauport_mask.png").convert("L")
    main(15, "Penguin on the beach", baie_beauport, baie_beauport_mask, "baie_beauport_penguin.png")

    main(15, "an old giant man", moulin, moulin_mask, "moulin_giant.png")

    philippe_angry = Image.open("imgs/Philippe_Angry.jpg").convert("RGB")
    philippe_angry_mask = Image.open("Philippe_Angry_mask.png").convert("L")

    main(10, "A happy man", philippe_angry, philippe_angry_mask, "philippe_happy.png")
