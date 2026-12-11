#!/usr/bin/env python3
"""Training of SuPreM, Models Genesis and the Universal Model on PanTS with the networks of the original repositories and
the original settings (the table below; sources in docs/HYPERPARAMS.md). usage: train.py suprem|genesis|universal
Continues from latest.pth; a finished training (final.pth present) returns at once.
Output: $PB_WORK/<model>/results/{latest,best,final}.pth, log.txt"""
import math, os, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, RandomSampler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as D  # noqa: E402

NAME = sys.argv[1]; T = Path(os.environ['PB_THIRD']); W = Path(os.environ['PB_WEIGHTS'])
OUT = Path(os.environ['PB_WORK']) / NAME / 'results'; OUT.mkdir(parents=True, exist_ok=True)
CFG = {
    # target_applications/totalsegmentator (= paper App. B.1.3): one epoch = all training cases
    'suprem': dict(repo='SuPreM/target_applications/totalsegmentator', window=(-250, 250), size=(96, 96, 96), batch=2, samples=1,
                   opt='adamw', lr=1e-4, wd=1e-5, epochs=200, warmup=20, steps=None),
    # paper Sec. 3.3 + keras/downstream_tasks: Adam, Dice loss, plateau schedule, early stopping; patch from the PyTorch README
    'genesis': dict(repo='SuPreM/target_applications/totalsegmentator', window=(-1000, 1000), size=(128, 128, 64), batch=4, samples=1,
                    opt='adam', lr=1e-3, wd=0.0, epochs=200, warmup=0, steps=None, patience=20),
    # train.py defaults + README command. One epoch of the original run (about 2,100 volumes on 8 GPUs) is 262 iterations
    'universal': dict(repo='CLIP-Driven-Universal-Model', window=(-175, 250), size=(96, 96, 96), batch=1, samples=4,
                      opt='adamw', lr=1e-4, wd=1e-5, epochs=2000, warmup=100, steps=262),
}[NAME]
sys.path.insert(0, str(T / CFG['repo']))
NC = 29                                             # background + the 28 PanTS classes


def log(*a):
    s = time.strftime('%Y-%m-%d %H:%M:%S ') + ' '.join(str(x) for x in a); print(s, flush=True)
    with open(OUT / 'log.txt', 'a') as f: f.write(s + '\n')


def load(f): return torch.load(str(W / f), map_location='cpu', weights_only=False)


def copy_weights(model, src, rename):
    """Copies every tensor whose renamed key exists with the same shape (the output layer of another class count stays new)."""
    dst = model.state_dict(); n = 0
    for k, v in src.items():
        k = rename(k)
        if k in dst and dst[k].shape == v.shape: dst[k] = v; n += 1
    model.load_state_dict(dst); log('pre-trained weights: %d of %d tensors' % (n, len(dst))); assert n > 0.8 * len(dst)


def build():
    if NAME == 'suprem':
        from model.SwinUNETR import SwinUNETR
        m = SwinUNETR(img_size=CFG['size'], in_channels=1, out_channels=NC, feature_size=48, drop_rate=0.0, attn_drop_rate=0.0, dropout_path_rate=0.0, use_checkpoint=False)
        copy_weights(m, load('supervised_suprem_swinunetr_2100.pth')['net'], lambda k: k.split('backbone.', 1)[-1])
    elif NAME == 'genesis':
        from model.unet3d import UNet3D                  # the Models Genesis U-Net without the final sigmoid
        m = UNet3D(n_class=NC); copy_weights(m, load('Genesis_Chest_CT.pt')['state_dict'], lambda k: k.replace('module.', ''))
    else:
        from model.Universal_model import Universal_model
        m = Universal_model(img_size=CFG['size'], in_channels=1, out_channels=NC - 1, backbone='swinunetr', encoding='word_embedding')
        m.load_params(load('swin_unetr.base_5000ep_f48_lr2e-4_pretrained.pt')['state_dict'])
        e = np.load(str(Path(__file__).resolve().parent.parent / 'universal' / 'txt_encoding_pants.npy')); assert e.shape == (NC - 1, 512)
        m.organ_embedding.data = torch.from_numpy(e).float()
    return m.cuda()


def losses():
    if NAME == 'suprem':
        from monai.losses import DiceCELoss
        f = DiceCELoss(to_onehot_y=True, softmax=True); return lambda p, y: f(p, y.float())
    if NAME == 'genesis':
        def dice(p, y):                                  # soft Dice loss (smooth 1) averaged over the foreground classes
            p = p.softmax(1)[:, 1:]; t = F.one_hot(y[:, 0].long(), NC).movedim(-1, 1)[:, 1:].to(p.dtype); ax = (0, 2, 3, 4)
            return 1 - ((2 * (p * t).sum(ax) + 1) / (p.sum(ax) + t.sum(ax) + 1)).mean()
        return dice

    def uni(p, y):                                       # sum of Dice and BCE, each averaged over crops and classes; p: logits
        t = torch.zeros_like(p); t.scatter_(1, (y.long() - 1).clamp(min=0), (y > 0).to(p.dtype))
        t[:, 16] = (((y >= 17) & (y <= 21)) | (y == 28))[:, 0].to(p.dtype)           # 'pancreas' contains its parts, duct and lesion
        q = p.sigmoid().flatten(3); u = t.flatten(3)                                  # per class and slice, as in the repository's loss
        d = 1 - 2 * (q * u).sum(3) / (q.sum(3) + u.sum(3) + 1)
        return d.mean() + F.binary_cross_entropy_with_logits(p, t)
    return uni


@torch.no_grad()
def val_dice(model, ids):
    """Mean foreground Dice on whole validation volumes (sliding window, overlap 0.5, Gaussian), as in SuPreM's train.py."""
    from monai.inferers import sliding_window_inference
    model.eval(); I = torch.zeros(NC); S = torch.zeros(NC); per = []
    for c in ids:
        x, y = D.whole(c, CFG['window'])
        if NAME == 'universal':
            p = sliding_window_inference(x, CFG['size'], 1, model, overlap=0.5, mode='gaussian', sw_device='cuda', device='cpu')[0, 27].sigmoid() > 0.5
            g = y == 28
            if g.any(): per.append(float(2 * (p & g).sum() / (p.sum() + g.sum())))
            continue
        p = sliding_window_inference(x, CFG['size'], 1, model, overlap=0.5, mode='gaussian', sw_device='cuda', device='cpu').argmax(1)[0].byte(); d = []
        for k in range(1, NC):
            g, q = y == k, p == k; s = int(g.sum())
            if s: d.append(float(2 * (g & q).sum() / (s + int(q.sum()))))
        if d: per.append(float(np.mean(d)))
    model.train(); return float(np.mean(per)) if per else 0.0


def main():
    if (OUT / 'final.pth').exists(): print('TRAINING ALREADY FINISHED:', OUT / 'final.pth'); return
    torch.backends.cudnn.benchmark = True; torch.multiprocessing.set_sharing_strategy('file_system')
    train_ids, val_ids = D.split(); B = CFG['batch']; steps = CFG['steps'] or max(1, len(train_ids) // B)
    model = build(); loss_fn = losses(); model.train()
    opt = (torch.optim.AdamW if CFG['opt'] == 'adamw' else torch.optim.Adam)(model.parameters(), lr=CFG['lr'], weight_decay=CFG['wd'])
    if CFG['warmup']:
        from optimizers.lr_scheduler import LinearWarmupCosineAnnealingLR
        sch = LinearWarmupCosineAnnealingLR(opt, warmup_epochs=CFG['warmup'], max_epochs=CFG['epochs'])
    else: sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=6, min_lr=1e-6)
    st = dict(epoch=0, best=None, bad=0)
    if (OUT / 'latest.pth').exists():
        ck = torch.load(str(OUT / 'latest.pth'), map_location='cpu', weights_only=False)
        model.load_state_dict(ck['net']); opt.load_state_dict(ck['optimizer']); sch.load_state_dict(ck['scheduler']); st = ck['state']; log('CONTINUED at epoch', st['epoch'])
    ds = D.Crops(train_ids, CFG['window'], CFG['size'], CFG['samples']); nw = max(2, int(os.environ.get('PB_CPUS', 8)) - 2)
    dl = DataLoader(ds, batch_size=B, sampler=RandomSampler(ds, replacement=True, num_samples=steps * B) if CFG['steps'] else RandomSampler(ds),
                    num_workers=nw, pin_memory=True, drop_last=not CFG['steps'] and len(ds) >= B, persistent_workers=True, prefetch_factor=4)
    log('%s: %d training and %d validation cases, %d epochs x %d iterations, batch %d x %d crops %s, HU %s, lr %g' % (
        NAME, len(train_ids), len(val_ids), CFG['epochs'], steps, B, CFG['samples'], CFG['size'], CFG['window'], CFG['lr']))

    def save(name, full=True):
        ck = dict(net=model.state_dict(), state=st, config=CFG)
        if full: ck.update(optimizer=opt.state_dict(), scheduler=sch.state_dict())
        torch.save(ck, str(OUT / (name + '.tmp'))); os.replace(str(OUT / (name + '.tmp')), str(OUT / (name + '.pth')))

    every = max(1, round(1000 / steps))                  # epochs between two checkpoints: about every 1000 iterations
    while st['epoch'] < CFG['epochs']:
        e = st['epoch']; t0 = time.time(); tot = n = 0
        if CFG['warmup']: sch.step()                     # at the start of the epoch, as in both repositories
        for x, y in dl:
            x, y = x.flatten(0, 1).cuda(non_blocking=True), y.flatten(0, 1).cuda(non_blocking=True)
            l = loss_fn(model(x), y); opt.zero_grad(set_to_none=True); l.backward(); opt.step()
            if not torch.isfinite(l): raise SystemExit('loss is not finite at epoch %d' % e)
            tot += float(l); n += 1
            if n % 500 == 0: log('epoch %d  iteration %d / %d  loss %.4f  %.2f s/iteration' % (e, n, steps, tot / n, (time.time() - t0) / n))
        st['epoch'] = e + 1; msg = 'epoch %d  loss %.4f  lr %.2e  %.0f s' % (e, tot / max(n, 1), opt.param_groups[0]['lr'], time.time() - t0)
        if NAME == 'genesis':                            # validation loss on fixed crops: plateau schedule, best model, early stopping
            model.eval(); v = []
            with torch.no_grad():
                for x, y in DataLoader(D.Crops(val_ids * 4, CFG['window'], CFG['size'], 1, augment=False, fixed=True), batch_size=B, num_workers=2):
                    v.append(float(loss_fn(model(x.flatten(0, 1).cuda()), y.flatten(0, 1).cuda())))
            model.train(); v = float(np.mean(v)); sch.step(v); msg += '  validation loss %.4f' % v
            if st['best'] is None or v < st['best']: st['best'] = v; st['bad'] = 0; save('best', False)
            else: st['bad'] += 1
        elif (e % 10 == 0 if NAME == 'suprem' else (e % 100 == 0 and e > 0)):
            v = val_dice(model, val_ids); msg += '  validation Dice %.4f' % v
            if st['best'] is None or v > st['best']: st['best'] = v; save('best', False)
        log(msg)
        if st['epoch'] % every == 0 or st['epoch'] == CFG['epochs']: save('latest')
        if NAME == 'genesis' and st['bad'] >= CFG['patience']: log('early stopping: no improvement for %d epochs' % st['bad']); break
    save('final', False)
    print('TRAINING FINISHED: %s (peak GPU memory %.1f GB)' % (OUT / 'final.pth', torch.cuda.max_memory_reserved() / 2 ** 30))


if __name__ == '__main__':
    main()
