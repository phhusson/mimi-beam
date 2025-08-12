import torch
from pathlib import Path
import random
import torchaudio

samples = [p.name
           for p in Path("/mnt/speechseparation/datasets/dnr_v3/multi/flac/train").iterdir() if p.is_dir()
           if Path(f"dataset/{p.name}_mimi.torch").exists()]

def load_sample(sample_name):
   original_embedding = Path(f"dataset/{sample_name}_mimi.torch")
   if not original_embedding.exists():
       return None
   original_embedding = torch.load(original_embedding)
   original_embedding = original_embedding.to('cuda')
   audio = torch.load(f"dataset/{sample_name}_audios.torch")
   audio = audio.to('cuda')
   return original_embedding, audio

class MyDataSet(torch.utils.data.Dataset):
    def __init__(self):
        super(MyDataSet, self).__init__()

    def __len__(self):
        return len(samples)

    def __getitem__(self, idx):
        a = load_sample(samples[idx])
        original_embedding, audio = a
        original_embedding = original_embedding.detach()
        audio = audio.detach()
        return original_embedding, audio
