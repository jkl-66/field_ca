"""How txt_encoding_pants.npy was made: the repository's pretrained_weights/clip_embedding.py (CLIP ViT-B/32, its prompt) with the
28 PanTS classes in the order of their official ids. Names already used by the authors are kept ('Pancreas Tumor').
Needs: pip install git+https://github.com/openai/CLIP.git"""
import clip
import numpy as np
import torch

NAMES = ['Left Adrenal Gland', 'Right Adrenal Gland', 'Aorta', 'Bladder', 'Celiac Artery', 'Colon', 'Common Bile Duct', 'Duodenum',
         'Left Head of Femur', 'Right Head of Femur', 'Gall Bladder', 'Left Kidney', 'Right Kidney', 'Liver', 'Left Lung', 'Right Lung',
         'Pancreas', 'Pancreas Body', 'Pancreas Head', 'Pancreas Tail', 'Pancreatic Duct', 'Postcava', 'Prostate', 'Spleen', 'Stomach',
         'Superior Mesenteric Artery', 'Veins', 'Pancreas Tumor']
model, _ = clip.load('ViT-B/32', 'cpu')
with torch.no_grad(): e = model.encode_text(torch.cat([clip.tokenize('A computerized tomography of a ' + n) for n in NAMES]))
np.save('txt_encoding_pants.npy', e.float().numpy()); print(e.shape)
