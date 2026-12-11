"""Label spaces used by the benchmark.

OFFICIAL      the 28 PanTS classes with their official integer ids (PanTS data/README.md, and dataset.json of the official
              nnU-Net release). Every NIfTI label map written by this folder uses these ids, so the official plans, the
              official trainer (PanCrop samples on ids 17-21 and 28) and the official checkpoint can be used unchanged.
NPZ channels  the R-Super / MedFormer npz stores one binary channel per structure, in the alphabetical order of the label
              names in <npz_dir>/list/label_names.yaml (the loaders sort that list). When that file is absent the two lists
              shipped by R-Super (rsuper_train/dataset_conversion) are the fallback, selected by the channel count:
              42 names (label_names_mask_dataset.yaml) or 26 names (label_names_mask_dataset_pancreas.yaml).
"""

OFFICIAL = {
    1: 'adrenal_gland_left', 2: 'adrenal_gland_right', 3: 'aorta', 4: 'bladder', 5: 'celiac_artery', 6: 'colon',
    7: 'common_bile_duct', 8: 'duodenum', 9: 'femur_left', 10: 'femur_right', 11: 'gall_bladder', 12: 'kidney_left',
    13: 'kidney_right', 14: 'liver', 15: 'lung_left', 16: 'lung_right', 17: 'pancreas', 18: 'pancreas_body',
    19: 'pancreas_head', 20: 'pancreas_tail', 21: 'pancreatic_duct', 22: 'postcava', 23: 'prostate', 24: 'spleen',
    25: 'stomach', 26: 'superior_mesenteric_artery', 27: 'veins', 28: 'pancreatic_lesion',
}
LESION_ID = 28
PANCREAS_REGION = (17, 18, 19, 20, 21, 28)          # official dataset.json: 'pancreas' is the union of these ids


def pancreas_lesion(a):
    """Official ids -> 0 background, 1 pancreas (with head, body, tail and duct), 2 pancreatic lesion (tumour)."""
    import numpy as np
    t = np.zeros(256, np.uint8); t[list(PANCREAS_REGION)] = 1; t[LESION_ID] = 2
    return t[a]



# channel names that mean the same structure as an official class
ALIASES = {'celiac_artery': ('celiac_artery', 'celiac_trunk', 'celiac_aa'), 'gall_bladder': ('gall_bladder', 'gallbladder')}

# Writing order of the label map (later entries overwrite earlier ones where binary channels overlap):
# all organs in id order, then the whole pancreas, its parts, the duct, and the lesion last. This reproduces the official
# single-label encoding: id 17 = pancreas voxels outside head/body/tail/duct/lesion, id 28 wins everywhere.
WRITE_ORDER = [i for i in sorted(OFFICIAL) if i not in PANCREAS_REGION] + [17, 18, 19, 20, 21, 28]

NAMES_42 = ['adrenal_gland_left', 'adrenal_gland_right', 'aorta', 'bladder', 'celiac_trunk', 'colon', 'common_bile_duct',
            'duodenum', 'esophagus', 'femur_left', 'femur_right', 'gall_bladder', 'hepatic_vessel', 'intestine', 'kidney_left',
            'kidney_lesion', 'kidney_right', 'liver', 'liver_lesion', 'liver_segment_1', 'liver_segment_2', 'liver_segment_3',
            'liver_segment_4', 'liver_segment_5', 'liver_segment_6', 'liver_segment_7', 'liver_segment_8', 'lung_left',
            'lung_right', 'pancreas', 'pancreas_body', 'pancreas_head', 'pancreas_tail', 'pancreatic_lesion',
            'portal_vein_and_splenic_vein', 'postcava', 'prostate', 'rectum', 'spleen', 'stomach', 'superior_mesenteric_artery',
            'veins']
NAMES_26 = ['adrenal_gland_left', 'adrenal_gland_right', 'aorta', 'bladder', 'colon', 'common_bile_duct', 'duodenum',
            'femur_left', 'femur_right', 'gall_bladder', 'kidney_left', 'kidney_right', 'liver', 'lung_left', 'lung_right',
            'pancreas', 'pancreas_body', 'pancreas_head', 'pancreas_tail', 'pancreatic_lesion', 'postcava', 'prostate',
            'spleen', 'stomach', 'superior_mesenteric_artery', 'veins']
assert NAMES_42 == sorted(NAMES_42) and NAMES_26 == sorted(NAMES_26) and len(NAMES_42) == 42 and len(NAMES_26) == 26


def channel_names(npz_dir, n_channels):
    """(names in channel order, source). The loaders of R-Super sort the yaml list, so the channel order is sorted()."""
    import os
    f = os.path.join(str(npz_dir), 'list', 'label_names.yaml')
    if os.path.exists(f):
        import yaml
        with open(f, encoding='utf-8') as h:
            names = sorted(yaml.safe_load(h))
        if len(names) != n_channels:
            raise ValueError('%s lists %d names but the masks have %d channels' % (f, len(names), n_channels))
        return names, 'list/label_names.yaml'
    if n_channels == 42: return list(NAMES_42), 'fallback:R-Super label_names_mask_dataset.yaml (42)'
    if n_channels == 26: return list(NAMES_26), 'fallback:R-Super label_names_mask_dataset_pancreas.yaml (26)'
    raise ValueError('no list/label_names.yaml and no known name list for %d channels' % n_channels)


def channel_of_official(names):
    """official id -> channel index (or None when the npz has no such structure)."""
    out = {}
    for i, n in OFFICIAL.items():
        cand = ALIASES.get(n, (n,))
        hit = [names.index(c) for c in cand if c in names]
        out[i] = hit[0] if hit else None
    return out


def to_label_map(channels, names, shape):
    """Binary (Z, Y, X) channels in the order of `names` -> uint8 label map with the official ids.
    Where channels overlap, the class that comes later in WRITE_ORDER wins. Also returns the voxel count of every channel."""
    import numpy as np
    ch = channel_of_official(names)
    rank = {ch[i]: r + 1 for r, i in enumerate(WRITE_ORDER) if ch[i] is not None}
    best = np.zeros(shape, np.uint8); count = []
    for c, m in enumerate(channels):
        m = m > 0; count.append(int(np.count_nonzero(m)))
        if c in rank and count[-1]: np.maximum(best, m.astype(np.uint8) * np.uint8(rank[c]), out=best)
    return np.array([0] + WRITE_ORDER, np.uint8)[best], count
