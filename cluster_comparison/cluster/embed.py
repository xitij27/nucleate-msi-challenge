"""Tile embeddings with pathology foundation models (GPU job).

Usage: python embed.py <model> [--nct]
Writes to $MSI_HACK/emb/:
  <model>_1x.npy     (N, D) float16   native tile (224 px, ~1.1 um/px)
  <model>_2x.npy     (N, 4, D) float16 tile upscaled 2x (448 px, ~0.55 um/px) split in four 224 crops
  <model>_nct.npz    NCT-CRC-HE-100K subset + CRC-VAL-HE-7K, degraded to ~1.1 um/px then upscaled x2
                     (equivalent to our 2x crops)  [with --nct]
  status/<model>.json  load ok / error (e.g. gated repo without token), timings, GPU
Row order = data/train_metadata.csv rows then data/test_metadata.csv rows.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

B = Path(os.environ.get("MSI_HACK", "/scratch/heinzlmeier/msi_hack"))
OUT = B / "emb"
(OUT / "status").mkdir(parents=True, exist_ok=True)
IMNET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))


def load_model(name):
    """Return (forward(x)->(n,D) tensor, mean, std)."""
    import timm
    if name in ("phikon", "phikon2"):
        from transformers import AutoModel
        m = AutoModel.from_pretrained({"phikon": "owkin/phikon", "phikon2": "owkin/phikon-v2"}[name])
        return (lambda x: m(pixel_values=x).last_hidden_state[:, 0]), m, IMNET
    if name == "hoptimus0":
        m = timm.create_model("hf-hub:bioptimus/H-optimus-0", pretrained=True, init_values=1e-5,
                              dynamic_img_size=False)
        return m, m, ((0.707223, 0.578729, 0.703617), (0.211883, 0.230117, 0.177517))
    if name == "hoptimus1":
        m = timm.create_model("hf-hub:bioptimus/H-optimus-1", pretrained=True, init_values=1e-5,
                              dynamic_img_size=False)
        return m, m, ((0.707223, 0.578729, 0.703617), (0.211883, 0.230117, 0.177517))
    if name == "uni":
        m = timm.create_model("hf-hub:MahmoodLab/uni", pretrained=True, init_values=1e-5, dynamic_img_size=True)
        return m, m, IMNET
    if name == "uni2":
        kw = dict(img_size=224, patch_size=14, depth=24, num_heads=24, init_values=1e-5, embed_dim=1536,
                  mlp_ratio=2.66667 * 2, num_classes=0, no_embed_class=True, mlp_layer=timm.layers.SwiGLUPacked,
                  act_layer=torch.nn.SiLU, reg_tokens=8, dynamic_img_size=True)
        m = timm.create_model("hf-hub:MahmoodLab/UNI2-h", pretrained=True, **kw)
        return m, m, IMNET
    if name == "virchow2":
        m = timm.create_model("hf-hub:paige-ai/Virchow2", pretrained=True, mlp_layer=timm.layers.SwiGLUPacked,
                              act_layer=torch.nn.SiLU)

        def f(x):
            o = m(x)
            return torch.cat([o[:, 0], o[:, 5:].mean(1)], dim=-1)
        return f, m, IMNET
    if name == "hibou_b":
        from transformers import AutoModel
        m = AutoModel.from_pretrained("histai/hibou-b", trust_remote_code=True)
        return (lambda x: m(pixel_values=x).pooler_output), m, ((0.7068, 0.5755, 0.722), (0.195, 0.2316, 0.1816))
    if name == "midnight":
        from transformers import AutoModel
        m = AutoModel.from_pretrained("kaiko-ai/midnight")

        def f(x):
            h = m(pixel_values=x).last_hidden_state
            return torch.cat([h[:, 0], h[:, 1:].mean(1)], dim=-1)
        return f, m, ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    timm_open = {"lunits8": "hf-hub:1aurent/vit_small_patch8_224.lunit_dino",
                 "kaikos16": "hf-hub:1aurent/vit_small_patch16_224.kaiko_ai_towards_large_pathology_fms",
                 "kaikob8": "hf-hub:1aurent/vit_base_patch8_224.kaiko_ai_towards_large_pathology_fms",
                 "kaikol14": "hf-hub:1aurent/vit_large_patch14_reg4_224.kaiko_ai_towards_large_pathology_fms"}
    if name in timm_open:
        m = timm.create_model(timm_open[name], pretrained=True, num_classes=0, dynamic_img_size=True)
        cfg = timm.data.resolve_data_config({}, model=m)
        npref = getattr(m, "num_prefix_tokens", 1)

        def f(x):
            h = m.forward_features(x)
            return torch.cat([h[:, 0], h[:, npref:].mean(1)], dim=-1)  # CLS + mean patch tokens
        return f, m, (tuple(cfg["mean"]), tuple(cfg["std"]))
    if name == "ctranspath":
        class ConvStem(torch.nn.Module):
            def __init__(self, img_size=224, patch_size=4, in_chans=3, embed_dim=768, norm_layer=None, **kw):
                super().__init__()
                img_size = img_size[0] if isinstance(img_size, (list, tuple)) else img_size
                patch_size = patch_size[0] if isinstance(patch_size, (list, tuple)) else patch_size
                self.img_size, self.patch_size = (img_size, img_size), (patch_size, patch_size)
                self.grid_size = (img_size // patch_size, img_size // patch_size)
                self.num_patches = self.grid_size[0] * self.grid_size[1]
                stem, i, o = [], 3, embed_dim // 8
                for _ in range(2):
                    stem += [torch.nn.Conv2d(i, o, 3, 2, 1, bias=False), torch.nn.BatchNorm2d(o), torch.nn.ReLU(True)]
                    i, o = o, o * 2
                stem.append(torch.nn.Conv2d(i, embed_dim, 1))
                self.proj = torch.nn.Sequential(*stem)
                self.norm = norm_layer(embed_dim) if norm_layer else torch.nn.Identity()

            def forward(self, x):
                return self.norm(self.proj(x).permute(0, 2, 3, 1))
        m = timm.create_model("hf-hub:1aurent/swin_tiny_patch4_window7_224.CTransPath", pretrained=True,
                              embed_layer=ConvStem, num_classes=0)
        return m, m, IMNET
    if name == "phikoncm":  # Phikon CLS + mean patch tokens
        from transformers import AutoModel
        m = AutoModel.from_pretrained("owkin/phikon")

        def f(x):
            h = m(pixel_values=x).last_hidden_state
            return torch.cat([h[:, 0], h[:, 1:].mean(1)], dim=-1)
        return f, m, IMNET
    if name == "midnighttta":  # Midnight, 8 dihedral views averaged (test-time augmentation)
        fwd, m, norm = load_model("midnight")

        def f(x):
            outs = []
            for k in range(4):
                xr = torch.rot90(x, k, dims=(2, 3))
                outs += [fwd(xr), fwd(torch.flip(xr, dims=(3,)))]
            return torch.stack(outs).mean(0)
        return f, m, norm
    if name == "plip":
        from transformers import CLIPModel
        m = CLIPModel.from_pretrained("vinid/plip")
        return (lambda x: torch.nn.functional.normalize(
            m.visual_projection(m.vision_model(pixel_values=x).pooler_output), dim=-1)), m, \
            ((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))
    if name == "conch":
        from conch.open_clip_custom import create_model_from_pretrained
        m, _ = create_model_from_pretrained("conch_ViT-B-16", "hf_hub:MahmoodLab/conch")
        return (lambda x: m.encode_image(x, proj_contrast=True, normalize=True)), m, \
            ((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))
    raise ValueError(name)


class Tiles(Dataset):
    def __init__(self, paths, mean, std, mode, degrade=False):
        self.paths, self.mode, self.degrade = paths, mode, degrade
        self.mean = torch.tensor(mean).view(3, 1, 1)
        self.std = torch.tensor(std).view(3, 1, 1)

    def __len__(self):
        return len(self.paths)

    def _t(self, im):
        x = torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0).permute(2, 0, 1)
        return (x - self.mean) / self.std

    def __getitem__(self, i):
        im = Image.open(self.paths[i]).convert("RGB")
        if self.degrade:  # NCT 0.5 um/px 224 px -> ~1.1 um/px (102 px) -> back to 224 (= our 2x crop)
            im = im.resize((224, 224), Image.BICUBIC).resize((102, 102), Image.BICUBIC).resize((224, 224),
                                                                                              Image.BICUBIC)
            return self._t(im)[None]
        if im.size != (224, 224):
            im = im.resize((224, 224), Image.BICUBIC)
        if self.mode == "1x":
            return self._t(im)[None]
        big = im.resize((448, 448), Image.BICUBIC)
        crops = [big.crop((x, y, x + 224, y + 224)) for y in (0, 224) for x in (0, 224)]
        return torch.stack([self._t(c) for c in crops])


@torch.no_grad()
def run(fwd, ds, dev, bs):
    dl = DataLoader(ds, batch_size=bs, num_workers=int(os.environ.get("SLURM_CPUS_PER_TASK", 8)), pin_memory=True)
    out = []
    for x in dl:
        n, k = x.shape[:2]
        x = x.flatten(0, 1).to(dev, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16):
            z = fwd(x).float()
        out.append(z.view(n, k, -1).cpu().numpy().astype(np.float16))
    return np.concatenate(out)


def main():
    name = sys.argv[1]
    nct = "--nct" in sys.argv
    st = {"model": name, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
    t0 = time.time()
    try:
        fwd, m, (mean, std) = load_model(name)
    except Exception as e:  # gated repo / missing package
        st.update(ok=False, error=f"{type(e).__name__}: {str(e)[:500]}")
        (OUT / "status" / f"{name}.json").write_text(json.dumps(st, indent=1))
        print(st)
        return
    dev = "cuda"
    m.eval().to(dev)
    tr = pd.read_csv(B / "data/train_metadata.csv")
    te = pd.read_csv(B / "data/test_metadata.csv")
    paths = [str(B / "data/images_train" / i) for i in tr.image_id] + [str(B / "data/images_test" / i)
                                                                        for i in te.image_id]
    bs = int(os.environ.get("BS", 64))
    modes = ("1x",) if name == "midnighttta" or "--1x" in sys.argv else ("1x", "2x")
    for mode in modes:
        f = OUT / f"{name}_{mode}.npy"
        if f.exists():
            continue
        t1 = time.time()
        z = run(fwd, Tiles(paths, mean, std, mode), dev, bs if mode == "1x" else max(bs // 4, 8))
        np.save(f, z[:, 0] if mode == "1x" else z)
        st[f"min_{mode}"] = round((time.time() - t1) / 60, 2)
        print(name, mode, z.shape, st[f"min_{mode}"], "min", flush=True)
    if nct:
        f = OUT / f"{name}_nct.npz"
        if not f.exists():
            t1 = time.time()
            res = {}
            rng = np.random.default_rng(0)
            for split, d, per in (("train", "NCT-CRC-HE-100K", 800), ("val", "CRC-VAL-HE-7K", 10 ** 6)):
                root = B / "nct" / d
                ps, ls = [], []
                for c in sorted(p.name for p in root.iterdir() if p.is_dir()):
                    fs = sorted((root / c).glob("*.tif"))
                    fs = list(rng.choice(fs, min(per, len(fs)), replace=False))
                    ps += [str(x) for x in fs]
                    ls += [c] * len(fs)
                z = run(fwd, Tiles(ps, mean, std, "nct", degrade=True), dev, bs)[:, 0]
                res[f"{split}_x"], res[f"{split}_y"] = z, np.array(ls)
            np.savez(f, **res)
            st["min_nct"] = round((time.time() - t1) / 60, 2)
    st.update(ok=True, total_min=round((time.time() - t0) / 60, 2))
    old = OUT / "status" / f"{name}.json"
    if old.exists():
        prev = json.loads(old.read_text())
        prev.update(st)
        st = prev
    old.write_text(json.dumps(st, indent=1))
    print(st)


if __name__ == "__main__":
    main()
