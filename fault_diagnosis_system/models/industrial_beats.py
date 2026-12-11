"""Frozen BEATs features retain frequency positions for subtle machine changes."""
from pathlib import Path
import numpy as np

WEIGHTS=Path(__file__).resolve().parents[1]/'checkpoints/pretrained/BEATs_iter3_plus_AS2M_cpt2.pt'

class BEATsEncoder:
    kind="beats"
    def __init__(self,threads=3):
        import torch
        from models.vendor.beats import BEATs,BEATsConfig
        torch.set_num_threads(threads)
        checkpoint=torch.load(WEIGHTS,map_location='cpu',weights_only=True)
        self.model=BEATs(BEATsConfig(checkpoint['cfg'])).eval()
        self.model.load_state_dict(checkpoint['model'])
        self.model.predictor=None
        self.torch=torch

    def encode(self,windows,batch_size=8):
        outputs=[]
        with self.torch.inference_mode():
            for start in range(0,len(windows),batch_size):
                batch=np.asarray(windows[start:start+batch_size],dtype=np.float32)
                batch=batch/np.maximum(np.max(np.abs(batch),axis=1,keepdims=True),1e-7)
                tokens=self.model.extract_features(self.torch.from_numpy(batch))[0]
                if tokens.shape[1]%8:raise ValueError('Unexpected BEATs patch layout')
                frequency=tokens.reshape(len(batch),-1,8,tokens.shape[-1]).mean(dim=1)
                pooled=self.torch.cat((frequency.flatten(1),tokens.std(dim=1)),dim=1)
                outputs.append(pooled.cpu().numpy())
        return np.concatenate(outputs)


    def tokens_from_fbank(self,fbank):
        model=self.model
        features=model.patch_embedding(fbank.unsqueeze(1)).flatten(2).transpose(1,2)
        features=model.layer_norm(features)
        if model.post_extract_proj is not None:features=model.post_extract_proj(features)
        return model.encoder(model.dropout_input(features),padding_mask=None)[0]

    def token_batches(self,windows,batch_size=8):
        for start in range(0,len(windows),batch_size):
            with self.torch.inference_mode():
                batch=np.asarray(windows[start:start+batch_size],dtype=np.float32)
                batch=batch/np.maximum(np.max(np.abs(batch),axis=1,keepdims=True),1e-7)
                fbank=self.model.preprocess(self.torch.from_numpy(batch))
                tokens=self.tokens_from_fbank(fbank)
                frequency=tokens.reshape(len(batch),-1,8,tokens.shape[-1]).mean(dim=1)
                pooled=self.torch.cat((frequency.flatten(1),tokens.std(dim=1)),dim=1)
                result=(tokens.cpu().numpy(),fbank.cpu().numpy(),pooled.cpu().numpy())
            yield start,*result
