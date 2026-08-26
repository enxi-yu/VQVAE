"""Generate matched baseline-vs-one-model cases without external image packages."""
import struct
import zlib
from pathlib import Path
import h5py
import numpy as np
import torch
from models import VQVAE

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "model_pair_report_cases"
BASELINE = ROOT / "model300 (1).pt"
TARGETS = [
    ("denoise", ROOT / "results" / "vqvae_denoise_vil_conservative" / "model_epoch_1.pt"),
    ("patch_v2", ROOT / "results" / "vqvae_patch_sensitive_v2" / "model_epoch_1.pt"),
    ("atom_v3", ROOT / "results" / "vqvae_atom_aware_v3" / "model_epoch_1.pt"),
]
PANEL, GAP = 210, 10
COLORS = np.array([[0,0,0],[77,77,77],[40,190,40],[25,150,25],[10,105,10],
    [10,75,10],[245,245,0],[237,172,0],[240,110,0],[160,0,0],[231,0,255]], dtype=np.uint8)
LEVELS = np.array([0,16,31,59,74,100,133,160,181,219,255])

def save_png(path, rgb):
    height, width, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[row].tobytes() for row in range(height))
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
    path.write_bytes(png + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))

def resize_nearest(array, size=PANEL):
    ys = np.minimum(np.arange(size) * array.shape[0] // size, array.shape[0] - 1)
    xs = np.minimum(np.arange(size) * array.shape[1] // size, array.shape[1] - 1)
    return array[ys[:, None], xs[None, :]]

def colorize(image):
    indices = np.searchsorted(LEVELS, image, side="right") - 1
    return COLORS[np.clip(indices, 0, len(COLORS) - 1)]

def create_model(path, device):
    model = VQVAE(in_channels=1, hid_channels_1=128, hid_channels_2=512,
        out_channels=256, down_samples=3, num_groups=16, num_atoms=512,
        num_dims=256, beta=0.25).to(device)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    model.eval()
    return model

def encode(model, image, device):
    tensor = torch.from_numpy(image.astype(np.float32) / 255.0)[None, None].to(device)
    with torch.no_grad():
        return model.encode_to_indices(tensor)[0].cpu().numpy()

def reconstruct(model, image, device):
    tensor = torch.from_numpy(image.astype(np.float32) / 255.0)[None, None].to(device)
    with torch.no_grad():
        reconstruction, _, _ = model(tensor)
    return np.clip(reconstruction[0,0].cpu().numpy() * 255.0, 0, 255)

def atom_panel(mask):
    panel = np.full((16, 16, 3), (45,48,55), dtype=np.uint8)
    panel[mask] = (238,74,70)
    return resize_nearest(panel)

def add_box(panel, row, col, size):
    panel = panel.copy(); scale = PANEL / 128
    top,left = int(row*scale),int(col*scale); bottom,right = int((row+size)*scale),int((col+size)*scale)
    panel[top:top+3,left:right]=255; panel[max(bottom-3,top):bottom,left:right]=255
    panel[top:bottom,left:left+3]=255; panel[top:bottom,max(right-3,left):right]=255
    return panel

def save_case(model_name, case_name, original, changed, baseline, target, device, diff_scale, box=None):
    base_mask = encode(baseline, original, device) != encode(baseline, changed, device)
    target_mask = encode(target, original, device) != encode(target, changed, device)
    original_panel, changed_panel = resize_nearest(colorize(original)), resize_nearest(colorize(changed))
    if box:
        original_panel, changed_panel = add_box(original_panel,*box), add_box(changed_panel,*box)
    strength = np.clip(np.abs(changed-original)*diff_scale,0,255).astype(np.uint8)
    difference = np.stack((strength,strength//3,np.zeros_like(strength)),axis=-1)
    panels = [original_panel,changed_panel,resize_nearest(difference),atom_panel(base_mask),atom_panel(target_mask)]
    canvas = np.full((PANEL,5*PANEL+4*GAP,3),18,dtype=np.uint8)
    for index,panel in enumerate(panels):
        left=index*(PANEL+GAP); canvas[:,left:left+PANEL]=panel
    save_png(OUT/f"{model_name}_{case_name}.png",canvas)
    return int(base_mask.sum()),int(target_mask.sum())

def save_reconstruction_case(model_name, case_name, original, changed, baseline, target, device):
    panels = [
        resize_nearest(colorize(original)),
        resize_nearest(colorize(changed)),
        resize_nearest(colorize(reconstruct(baseline, original, device))),
        resize_nearest(colorize(reconstruct(baseline, changed, device))),
        resize_nearest(colorize(reconstruct(target, original, device))),
        resize_nearest(colorize(reconstruct(target, changed, device))),
    ]
    canvas = np.full((PANEL,6*PANEL+5*GAP,3),18,dtype=np.uint8)
    for index,panel in enumerate(panels):
        left=index*(PANEL+GAP); canvas[:,left:left+PANEL]=panel
    save_png(OUT/f"{model_name}_{case_name}_reconstruction.png",canvas)

def brightest_patch(image,size):
    grid=image.reshape(128//size,size,128//size,size).mean(axis=(1,3)); flat=int(grid.argmax())
    return (flat//grid.shape[1])*size,(flat%grid.shape[1])*size

def main():
    OUT.mkdir(parents=True,exist_ok=True); device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    baseline=create_model(BASELINE,device); targets=[(n,create_model(p,device)) for n,p in TARGETS]
    with h5py.File(ROOT/"data"/"vil_val.h5","r") as dataset:
        originals = {
            "relative_5pct_pm1": np.asarray(dataset["IN"][8707,:,:,6],dtype=np.float32),
            "gaussian_sigma05": np.asarray(dataset["IN"][8015,:,:,12],dtype=np.float32),
            "gaussian_sigma1": np.asarray(dataset["IN"][6543,:,:,0],dtype=np.float32),
            "patch16_plus10": np.asarray(dataset["IN"][5289,:,:,0],dtype=np.float32),
            "patch16_plus20": np.asarray(dataset["IN"][8092,:,:,6],dtype=np.float32),
        }
    rng=np.random.default_rng(42)
    relative_original=originals["relative_5pct_pm1"]
    selected=rng.random(relative_original.shape)<0.05
    signs=np.where(rng.random(relative_original.shape)<0.5,-1.0,1.0)
    relative=np.clip(relative_original*(1.0+selected*signs*0.01),0,255)
    gaussian05_original=originals["gaussian_sigma05"]
    gaussian05=np.clip(gaussian05_original+0.5*rng.normal(0,1,gaussian05_original.shape),0,255)
    gaussian1_original=originals["gaussian_sigma1"]
    gaussian=np.clip(gaussian1_original+rng.normal(0,1,gaussian1_original.shape),0,255)
    patch10_original=originals["patch16_plus10"]
    row10,col10=brightest_patch(patch10_original,16); patch10=patch10_original.copy()
    patch10[row10:row10+16,col10:col10+16]*=1.10
    patch20_original=originals["patch16_plus20"]
    row20,col20=brightest_patch(patch20_original,16); patch20=patch20_original.copy()
    patch20[row20:row20+16,col20:col20+16]*=1.20
    cases=[("relative_5pct_pm1",relative_original,relative,100,None),
        ("gaussian_sigma05",gaussian05_original,gaussian05,40,None),
        ("gaussian_sigma1",gaussian1_original,gaussian,25,None),
        ("patch16_plus10",patch10_original,np.clip(patch10,0,255),10,(row10,col10,16)),
        ("patch16_plus20",patch20_original,np.clip(patch20,0,255),6,(row20,col20,16))]
    for model_name,target in targets:
        for case_name,original,changed,scale,box in cases:
            base_count,target_count=save_case(model_name,case_name,original,changed,baseline,target,device,scale,box)
            save_reconstruction_case(model_name,case_name,original,changed,baseline,target,device)
            print(f"{model_name} {case_name}: baseline={base_count}, model={target_count}")
    print(OUT.resolve())

if __name__ == "__main__": main()
