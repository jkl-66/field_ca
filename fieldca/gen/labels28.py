"""28-class label space of the official PanTS model (edomerli/nnUNet-PanTS-regions, Dataset003_PanTS_regions).

The model is region-based: dataset.json 'labels' maps every class to one label value except 'pancreas', a region
[17, 18, 19, 20, 21, 28] (gland parts, duct and lesion); 'regions_class_order' gives the value written for each region
when the regions are converted back to a label map (later regions overwrite earlier ones). Synthetic labels are written
in this space: the host's full combined_labels map, lesion = 28, vessel edits only on 5 (celiac), 26 (SMA), 27 (veins),
pancreas parts 17-20 and duct 21 replaced by 28 where the lesion lies. round_trip() is the nnU-Net conversion both ways:
label -> one channel per region (isin(label, region_labels)) -> label (regions_class_order, later wins); a valid label
must come back unchanged."""
import json
from pathlib import Path
import numpy as np

LESION, VESSELS, GLAND, DUCT = 28, (5, 26, 27), (17, 18, 19, 20), 21
EDITABLE_FROM = (0,) + GLAND + (DUCT,) + VESSELS       # host labels a synthetic lesion may replace (+ protected rules)


def load_dataset_json(path):
    d = json.loads(Path(path).read_text())
    labels = d['labels']; order = d.get('regions_class_order')
    regions = []
    for name, v in labels.items():
        if name == 'background': continue
        regions.append((name, tuple(v) if isinstance(v, list) else (v,)))
    return labels, regions, order


def to_regions(lab, regions):
    return np.stack([np.isin(lab, r) for _, r in regions])


def from_regions(ch, order):
    out = np.zeros(ch.shape[1:], np.uint8)
    for i, v in enumerate(order):
        out[ch[i]] = v
    return out


def round_trip(lab, dataset_json):
    """Returns dict(ok, n_diff, values, unknown_values). ok = label values all declared AND conversion is lossless."""
    labels, regions, order = load_dataset_json(dataset_json)
    if order is None or len(order) != len(regions):
        raise ValueError('dataset.json without a regions_class_order matching its regions')
    declared = set()
    for _, r in regions: declared |= set(r)
    vals = set(int(v) for v in np.unique(lab))
    unknown = sorted(vals - declared - {0})
    back = from_regions(to_regions(lab, regions), order)
    nd = int((back != lab).sum())
    return dict(ok=bool(not unknown and nd == 0), n_diff=nd, values=sorted(vals), unknown_values=unknown)


def check_edit(host, syn, extra_ok=None, duct_ok=None):
    """Label-edit rules of the generator: only allowed source labels change, only to 28 (or vessel -> 28). extra_ok: voxels
    absorbed by the no-holes rule (fieldca.gen.fov_duct.close_label), which may come from any non-protected host label.
    duct_ok: P7 dilated duct lumen (fieldca.gen.duct_obstruct): gland voxels there may become duct (21)."""
    ch = host != syn
    dk = np.zeros(ch.shape, bool) if duct_ok is None else (duct_ok & np.isin(host, GLAND) & (syn == DUCT))
    bad_to = sorted(set(int(v) for v in np.unique(syn[ch & ~dk])) - {LESION})
    chf = ch if extra_ok is None else (ch & ~extra_ok)
    bad_from = sorted(set(int(v) for v in np.unique(host[chf & ~dk])) - set(EDITABLE_FROM))
    return dict(ok=not bad_to and not bad_from, changed=int(ch.sum()), bad_to=bad_to, bad_from=bad_from, duct_dilated=int(dk.sum()),
                vessel_to_lesion=int((ch & np.isin(host, VESSELS)).sum()), lesion_voxels=int((syn == LESION).sum()))
