bash "$PB_ROOT/lib/download.sh" Genesis_Chest_CT.pt 152639120 https://huggingface.co/MrGiovanni/ModelsGenesis/resolve/main/Genesis_Chest_CT.pt
# the same tensors under the names SuPreM's train.py expects; without the output layer, which has another number of classes
"${PB_GENESIS_PYTHON:-$PB_WORK/envs/genesis/bin/python}" -c "
import sys, torch
a = torch.load(sys.argv[1], map_location='cpu', weights_only=False)['state_dict']
b = {'module.backbone.' + k.replace('module.', ''): v for k, v in a.items() if 'out_tr' not in k}
torch.save({'net': b}, sys.argv[2]); print('  Genesis_Chest_CT_for_suprem.pth: %d of %d tensors' % (len(b), len(a)))" "$PB_WEIGHTS/Genesis_Chest_CT.pt" "$PB_WEIGHTS/Genesis_Chest_CT_for_suprem.pth"
