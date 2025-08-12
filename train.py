#!/usr/bin/env python3

import torch
import torchaudio
import random
from torch.optim.lr_scheduler import ReduceLROnPlateau
from pathlib import Path
from tqdm import tqdm
from mimi_beam import BeamMimi
import moshi.models

samples = [p.name
           for p in Path("/mnt/speechseparation/datasets/dnr_v3/multi/flac/train").iterdir() if p.is_dir()
           if Path(f"dataset/{p.name}_mimi.torch").exists()]

model_orig = BeamMimi()
info = moshi.models.loaders.CheckpointInfo.from_hf_repo("kyutai/stt-1b-en_fr")
mimi = info.get_mimi()
mimi.eval()
model_orig.initialize(mimi)
model_orig.eval()
model_orig = model_orig.to('cuda')
del mimi
torch.save(model_orig.state_dict(), "model.pth")

# Our init of BeamMimi is clunky (replaces layers), ensure we can save/unload
# This at least ensures that all weights have proper sizes
model = BeamMimi()
model.load_state_dict(torch.load("model.pth"))
model = model.to('cuda')
#for p in model.parameters():
#    print(p.requires_grad)

l2loss = torch.nn.MSELoss(reduction='mean')
#optimizer = torch.optim.SGD(model.parameters(), lr =0.001)
optimizer = torch.optim.AdamW(model.parameters(), lr =0.001)
scheduler = ReduceLROnPlateau(optimizer, "min", factor=0.2)

def load_sample(sample_name):
   original_embedding = Path(f"dataset/{sample_name}_mimi.torch")
   if not original_embedding.exists():
       return None
   original_embedding = torch.load(original_embedding)
   original_embedding = original_embedding.to('cuda')
   audio = torch.load(f"dataset/{sample_name}_audios.torch")
   audio = audio.to('cuda')
   return original_embedding, audio

while True:
    loss = 0.
    random.shuffle(samples)
    for sample_name in tqdm(samples):
        a = load_sample(sample_name)
        if not a:
            continue
        original_embedding, audio = a

        audio = audio.unsqueeze(0)
        emb = model(audio)
        l = l2loss(emb, original_embedding)
        l.backward()
        loss += l.item()

        optimizer.step()
        optimizer.zero_grad()

    torch.save(model.state_dict(), "model.pth")
    print("Epoch loss", loss)
    with torch.no_grad():
        loss1 = 0.
        loss2 = 0.
        # Yes this is val on train, will do proper val later
        for sample_name in samples[:10]:
            a = load_sample(sample_name)
            if not a:
                continue
            original_embedding, audio = a

            audio = audio.unsqueeze(0)
            emb = model(audio)
            emb2 = model_orig(audio)
            loss1 += l2loss(emb, original_embedding).item()
            loss2 += l2loss(emb2, original_embedding).item()
        scheduler.step(loss1)
        print("Vals", loss1, loss2)
    print()
