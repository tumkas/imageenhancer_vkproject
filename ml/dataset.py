import random
from pathlib import Path
import torch
from PIL import Image
from torch.utils.data import Dataset
from ops import THUMB_SIZE

WORK = 256
RESAMPLERS = [Image.BOX, Image.BILINEAR, Image.BICUBIC]

def _to_tensor(img: Image.Image) -> torch.Tensor:
    t = torch.frombuffer(bytearray(img.tobytes()), dtype=torch.uint8)
    return t.reshape(img.height, img.width, 3).permute(2, 0, 1).float() / 255.0

class EnhanceDataset(Dataset):
    def __init__(self, low_dir: str, high_dir: str, train: bool = True):
        self.low_files = sorted(list(Path(low_dir).glob("*.jpg")) + list(Path(low_dir).glob("*.png")))
        self.high_dir = Path(high_dir)
        self.train = train
        self.valid_files = [f for f in self.low_files if (self.high_dir / f.name).exists()]
        if not self.valid_files:
            raise FileNotFoundError(f"No matching files in {low_dir} and {high_dir}")

    def __len__(self):
        return len(self.valid_files)

    def __getitem__(self, idx: int):
        low_path = self.valid_files[idx]
        high_path = self.high_dir / low_path.name
        img_low = Image.open(low_path).convert("RGB")
        img_high = Image.open(high_path).convert("RGB")
        
        clean = _to_tensor(img_high.resize((WORK, WORK), Image.BOX))
        deg = _to_tensor(img_low.resize((WORK, WORK), Image.BOX))
        
        resampler = random.choice(RESAMPLERS) if self.train else Image.BOX
        thumb = _to_tensor(img_low.resize((THUMB_SIZE, THUMB_SIZE), resampler))
        
        mu0 = (0.299 * thumb[0] + 0.587 * thumb[1] + 0.114 * thumb[2]).mean()
        
        return {
            "thumb": thumb,
            "x_deg": deg,
            "x_clean": clean,
            "mu0": mu0,
            "is_clean": torch.tensor(0.0),
        }