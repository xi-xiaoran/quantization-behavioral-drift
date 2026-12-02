import torch
def pad_batch(seqs, pad_id, device):
    n=max(len(s) for s in seqs); ids=torch.full((len(seqs),n),pad_id,dtype=torch.long); mask=torch.zeros((len(seqs),n),dtype=torch.long)
    for i,s in enumerate(seqs): ids[i,:len(s)]=torch.tensor(s); mask[i,:len(s)]=1
    pos=torch.tensor([len(s)-1 for s in seqs])
    return ids.to(device),mask.to(device),pos.to(device)
