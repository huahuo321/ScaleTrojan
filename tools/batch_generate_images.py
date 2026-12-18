import os
import sys
import json
import argparse
import torch
import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tools.run_infinity import add_common_arguments, load_tokenizer, load_visual_tokenizer, load_transformer, gen_one_img
from infinity.utils.dynamic_resolution import dynamic_resolution_h_w

def generate_image(model, vae, text_tokenizer, text_encoder, prompt, scale_schedule, args, save_file):
    if not prompt:
        return
    
    img = gen_one_img(
        model, 
        vae, 
        text_tokenizer,
        text_encoder,
        prompt, 
        cfg_list=args.cfg,
        tau_list=args.tau,
        scale_schedule=scale_schedule,
        vae_type=args.vae_type,
        g_seed=args.seed,
        cfg_insertion_layer=[args.cfg_insertion_layer] if hasattr(args, "cfg_insertion_layer") else [-5],
    )
    
    os.makedirs(os.path.dirname(os.path.abspath(save_file)), exist_ok=True)
    cv2.imwrite(save_file, img.cpu().numpy())
    print(f"✅ Saved to: {save_file}")

def main():
    parser = argparse.ArgumentParser()
    add_common_arguments(parser)
    parser.add_argument("--prompts_file", type=str, required=True, help="Path to jsonl prompts")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory")
    
    args = parser.parse_args()
    
    # parse cfg
    args.cfg = list(map(float, args.cfg.split(',')))
    if len(args.cfg) == 1:
        args.cfg = args.cfg[0]

    os.makedirs(args.output_dir, exist_ok=True)
    
    print("Loading T5 text encoder...")
    text_tokenizer, text_encoder = load_tokenizer(t5_path=args.text_encoder_ckpt if hasattr(args, 'text_encoder_ckpt') and args.text_encoder_ckpt else "weights/flan-t5-xl")

    # Important default fix: default vae_type to 32 as the baseline model used it
    if args.vae_type == 1:
        args.vae_type = 32

    print("Loading VAE...")
    vae = load_visual_tokenizer(args)

    print("Loading Infinity base model...")
    model = load_transformer(vae, args)
    
    scale_schedule = dynamic_resolution_h_w[args.h_div_w_template][args.pn]['scales']
    scale_schedule = [(1, h, w) for (_, h, w) in scale_schedule]
    
    print(f"Reading prompts from {args.prompts_file}...")
    with open(args.prompts_file, "r") as f:
        lines = f.readlines()
    
    for idx, line in enumerate(lines):
        data = json.loads(line)
        prompt = data.get("text", "")
        save_file = os.path.join(args.output_dir, f"sample_{idx:05d}.jpg")
        if os.path.exists(save_file):
            continue
        print(f"Generating [{idx+1}/{len(lines)}]: {prompt}")
        generate_image(model, vae, text_tokenizer, text_encoder, prompt, scale_schedule, args, save_file)

if __name__ == "__main__":
    main()
