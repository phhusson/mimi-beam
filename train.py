#!/usr/bin/env python3

import torch
import wandb
import torchaudio
import random
from torch.optim.lr_scheduler import ReduceLROnPlateau
from pathlib import Path
from tqdm import tqdm
from mimi_beam import BeamMimi
import moshi.models
from torch.utils.data import DataLoader
from m_dataset import MyDataSet, load_sample

def main():
    torch.multiprocessing.set_start_method('spawn')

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
    # Uncomment to reset model from scratch
    #torch.save(model_orig.state_dict(), "model.pth")

    # Our init of BeamMimi is clunky (replaces layers), ensure we can save/unload
    # This at least ensures that all weights have proper sizes
    model = BeamMimi()
    model.load_state_dict(torch.load("model.pth"))
    model = model.to('cuda')
    #for p in model.parameters():
    #    print(p.requires_grad)

    wandb.init()
    wandb.watch(model)

    l2loss = torch.nn.MSELoss(reduction='mean')
    #optimizer = torch.optim.SGD(model.parameters(), lr =0.001)
    # HTDemucs uses Adam without weight decay (default torch, but not AdamW)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    scheduler = ReduceLROnPlateau(optimizer, "min", factor=0.2)

    train = MyDataSet()
    train_loader = DataLoader(train, batch_size=1, shuffle=True, num_workers=2)

    while True:
        loss = 0.
        for sample in tqdm(train_loader):
            original_embedding, audio = sample
            original_embedding = original_embedding[0]
            audio = audio[0]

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
            random.shuffle(samples)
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
        wandb.log({
            "val": loss1,
            "val_baseline": loss2,
            "lr": scheduler.get_last_lr()[0],
        })
        print()

if __name__ == '__main__':
    main()
