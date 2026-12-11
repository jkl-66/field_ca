"""The 28 PanTS classes with their official integer ids (PanTS data/README.md), as stored in combined_labels.nii.gz."""
import numpy as np

OFFICIAL = {
    1: 'adrenal_gland_left', 2: 'adrenal_gland_right', 3: 'aorta', 4: 'bladder', 5: 'celiac_artery', 6: 'colon',
    7: 'common_bile_duct', 8: 'duodenum', 9: 'femur_left', 10: 'femur_right', 11: 'gall_bladder', 12: 'kidney_left',
    13: 'kidney_right', 14: 'liver', 15: 'lung_left', 16: 'lung_right', 17: 'pancreas', 18: 'pancreas_body',
    19: 'pancreas_head', 20: 'pancreas_tail', 21: 'pancreatic_duct', 22: 'postcava', 23: 'prostate', 24: 'spleen',
    25: 'stomach', 26: 'superior_mesenteric_artery', 27: 'veins', 28: 'pancreatic_lesion',
}
LESION_ID = 28
PANCREAS_REGION = (17, 18, 19, 20, 21, 28)          # official nnU-Net dataset.json: 'pancreas' is the union of these ids


def pancreas_lesion(a):
    """Official ids -> 0 background, 1 pancreas (with head, body, tail and duct), 2 pancreatic lesion (tumour)."""
    t = np.zeros(256, np.uint8); t[list(PANCREAS_REGION)] = 1; t[LESION_ID] = 2
    return t[a]
