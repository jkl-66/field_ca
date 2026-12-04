"""Wrap-first label interface to the verified, unchanged local field CAV3.
No material transport, binary ProposalCA, mask filling or fragment deletion.
"""
from __future__ import annotations
import copy
from dataclasses import dataclass
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import threading
from types import MappingProxyType
import numpy as np
import torch

ROOT=Path(__file__).resolve().parent
ARCHIVE=ROOT/'engine'
ENGINE=ARCHIVE/'field_ca_v3.py'
SAMPLER=ARCHIVE/'support_categorical_v1.py'
EXPECTED={ENGINE:'97132a1bee25d44a3c39011f745160c96bb753e0fa322b00eb8f6972791324c4',
          SAMPLER:'47a5ea268f0483f7010093fd39d3a673ae143dd4164b78c0c5ea6c255c64a4fd'}
VERSION='final-ca-field-wrap-v1'
SOFT=(0,17,18,19,20)


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def engine():
    for path,digest in EXPECTED.items():
        if sha(path)!=digest: raise RuntimeError('Frozen field source SHA mismatch: '+str(path))
    for name,path in (('support_categorical_v1',SAMPLER),('_final_ca_verified_cav3',ENGINE)):
        if name in sys.modules:
            if Path(sys.modules[name].__file__).resolve()!=path.resolve():
                raise RuntimeError('Conflicting field source import: '+name)
        else:
            spec=importlib.util.spec_from_file_location(name,path)
            module=importlib.util.module_from_spec(spec)
            sys.modules[name]=module
            try: spec.loader.exec_module(module)
            except BaseException:
                sys.modules.pop(name,None)
                raise
    return sys.modules['_final_ca_verified_cav3']


def merged_config(overrides=None):
    """Native driver order: engine defaults -> best[0] -> shape refit -> overrides.
    Protected anatomy always hard in this fixed-vessel label interface.
    """
    cfg=dict(engine().DEFAULTS)
    best_path=ARCHIVE/'calibration/calib_pants_best_v3.json'
    shape_path=ARCHIVE/'calibration/calib_shape_v3.json'
    best=json.loads(best_path.read_text(encoding='utf-8'))
    theta=dict(zip(best['names'],best['best'][0]['theta']))
    cfg.update(lambda_axis=theta['soft_axis_bias'],lambda_tangent=theta['lambda_tangent'],
               lambda_outward=theta['lambda_outward'],c_inv=theta['c_inv'],
               r_growth_thresh=10.**theta['log_rgt'],r_invade_thresh=10.**theta['log_rgt'])
    cfg.update(json.loads(shape_path.read_text(encoding='utf-8'))['knobs'])
    if overrides:
        unknown=set(overrides)-set(cfg)
        if unknown: raise ValueError('Unknown CAV3 config: '+str(sorted(unknown)))
        cfg.update(overrides)
    cfg['hard_block_0x08']=True
    if not 1<=int(cfg['threshold'])<=32767 or int(cfg['threshold'])!=cfg['threshold']:
        raise ValueError('Integer threshold in [1,32767] required')
    if int(cfg['seed_state'])!=cfg['seed_state'] or not 1<=int(cfg['seed_state'])<=int(cfg['threshold']):
        raise ValueError('Seed state must be viable and no larger than threshold')
    for key,value in cfg.items():
        if isinstance(value,(float,int)) and not np.isfinite(value):
            raise ValueError('Finite CA config required: '+key)
    if cfg['temp']<=0 or cfg['noise']<0: raise ValueError('Positive temp and nonnegative noise required')
    return cfg


def readonly(array):
    a=np.ascontiguousarray(array)
    return np.frombuffer(a.tobytes(),dtype=a.dtype).reshape(a.shape)


@dataclass(frozen=True)
class FieldSnapshot:
    labels: np.ndarray
    cell_state: np.ndarray
    step: int
    diagnostics: object


class FieldWrap:
    """Frozen independent anatomy; original 26-neighbour CA state is authoritative.
    Required fields: R, excluded, Bf, normal; sp/axis optional as in CAV3.
    No precomputed tumour support or six-face reaction is applied.
    """
    def __init__(self,labels,fields,seed_mask=None,cfg=None,rng_seed=20261104,surface_tension=0.0):
        lab=np.asarray(labels)
        if lab.ndim!=3 or lab.dtype.kind not in 'iu' or np.any((lab<0)|(lab>28)):
            raise ValueError('3D categorical integer labels 0..28 required')
        if min(lab.shape)<3: raise ValueError('Each spatial dimension must be at least 3')
        self.initial=readonly(lab.astype(np.uint8))
        self.hard=readonly(~np.isin(lab,SOFT+(28,)))
        self.cfg=MappingProxyType(merged_config(cfg))
        f={k:np.array(v,copy=True) for k,v in fields.items()}
        for key in ('R','excluded','Bf','normal'):
            expected=(3,)+lab.shape if key=='normal' else lab.shape
            if key not in f or f[key].shape!=expected or not np.isfinite(f[key]).all():
                raise ValueError('Missing, nonfinite or malformed field: '+key)
        exc=f['excluded']
        if exc.dtype.kind not in 'iu' or np.any((exc<0)|(exc>15)):
            raise ValueError('excluded must contain integer field bits 0..15')
        f['excluded']=exc.astype(np.uint8)
        # These are candidate exclusions BEFORE sampling, never label repairs.
        f['excluded'][self.hard]|=np.uint8(0x08)
        f['excluded'][lab==27]|=np.uint8(0x02)
        sp=np.asarray(f.get('sp',(1.,1.,1.)),float)
        axis=np.asarray(f.get('axis',(0.,0.,1.)),float)
        if sp.shape!=(3,) or not np.isfinite(sp).all() or np.any(sp<=0):
            raise ValueError('Finite positive three-axis spacing required')
        if axis.shape!=(3,) or not np.isfinite(axis).all(): raise ValueError('Finite three-vector axis required')
        f.update(sp=sp,axis=axis)
        self.spacing=readonly(sp)
        self._fields=f
        seed=(lab==28) if seed_mask is None else np.asarray(seed_mask,bool)
        if seed.shape!=lab.shape or not seed.any(): raise ValueError('Nonempty same-grid seed required')
        if np.any((lab==28)&~seed): raise ValueError('All existing tumour must belong to seed')
        blocked=(f['excluded']&0x0b)!=0
        if np.any(seed&blocked): raise ValueError('Seed intersects protected anatomy or field hard exclusion')
        # Surface tension (added 2026-12-03, default 0 = unchanged engine behaviour). The frozen engine is not edited: its
        # own field hook (CAV3.update_fields, 'used by the vessel loop') receives, before every step, the resistance of each
        # free voxel raised or lowered by its count n of occupied 26-neighbours, dR = lambda * (N_FLAT - n) / N_FLAT
        # (N_FLAT = 9 occupied neighbours for a voxel facing a flat front). A tip candidate (few tumour neighbours) costs
        # more, a notch candidate (many) less: the discrete curvature term of an interface with line tension, so the
        # front stays compact instead of fingering voxel by voxel. Occupied voxels keep their resistance (R1 unchanged).
        self.surface_tension=float(surface_tension)
        if not np.isfinite(self.surface_tension) or self.surface_tension<0: raise ValueError('surface_tension must be >= 0')
        self._R0=np.array(f['R'],np.float32,copy=True)
        self._ca=engine().CAV3(f,cfg=dict(self.cfg),seed=int(rng_seed),device='cpu')
        self._ca.seed_from_mask(seed)
        self._lock=threading.RLock()
        self._stepping=False
        self._state=self._snapshot(self._ca,None)

    N_FLAT=9

    def _tension_R(self,ca):
        from scipy import ndimage as ndi
        occ=(ca.state!=0).cpu().numpy()
        n=ndi.convolve(occ.astype(np.int16),np.ones((3,3,3),np.int16),mode='constant')-occ
        dR=self.surface_tension*(self.N_FLAT-n.astype(np.float32))/self.N_FLAT
        dR[occ|(n==0)]=0.0
        return self._R0+dR

    @property
    def state(self): return self._state

    @property
    def fields(self): return {k:readonly(v) for k,v in self._fields.items()}

    def _snapshot(self,ca,old):
        cells=ca.state.detach().cpu().numpy()
        occupied=cells!=0
        if np.any(occupied&((self._fields['excluded']&0x0b)!=0)):
            raise RuntimeError('CA entered protected anatomy; no corrected output is produced')
        lab=self.initial.copy()
        lab[occupied]=28
        if not np.array_equal(lab[self.hard],self.initial[self.hard]):
            raise RuntimeError('Protected anatomical label changed')
        if old is not None and np.any((old.cell_state!=0)&~occupied):
            raise RuntimeError('Growth unexpectedly deleted occupied cells')
        d=dict(ca.snapshot())
        d.update(vessel_changed_voxels=int(np.count_nonzero((lab==27)!=(self.initial==27))),
                 vessel_overlap_voxels=int(np.count_nonzero(occupied&(self.initial==27))),
                 new_occupied_voxels=0 if old is None else int(np.count_nonzero(occupied&(old.cell_state==0))),
                 fixed_vessel=True,displacement_enabled=False)
        # The engine bbox is a nested list; freeze it too, not only the mapping.
        def freeze(value):
            if isinstance(value,dict): return MappingProxyType({k:freeze(v) for k,v in value.items()})
            if isinstance(value,(list,tuple)): return tuple(freeze(v) for v in value)
            return value
        return FieldSnapshot(readonly(lab),readonly(cells),int(ca.n_step),freeze(d))

    def step(self,before_commit=None):
        with self._lock:
            if self._stepping: raise RuntimeError('Reentrant field step forbidden')
            self._stepping=True
            try:
                old=self._state
                candidate=copy.copy(self._ca)
                candidate.state=self._ca.state.clone()
                candidate.pressure=self._ca.pressure.clone()
                candidate.gen=torch.Generator(device='cpu')
                candidate.gen.set_state(self._ca.gen.get_state())
                if self.surface_tension>0: candidate.update_fields(R=self._tension_R(candidate))
                candidate.step()
                state=self._snapshot(candidate,old)
                if before_commit is not None: before_commit(state)
                self._ca=candidate
                self._state=state
                return state
            finally: self._stepping=False


def label_fields(labels,spacing=(1.,1.,1.),resistance=None):
    """Explicit label-only field approximation, not the HU-derived native R.
    Original CAV3 boundary/normal construction is reused without mask editing.
    """
    from scipy import ndimage as ndi
    lab=np.asarray(labels)
    pan=np.isin(lab,(17,18,19,20,28))
    R=np.full(lab.shape,.3,np.float32) if resistance is None else np.asarray(resistance,np.float32).copy()
    if R.shape!=lab.shape: raise ValueError('Resistance shape mismatch')
    exc=np.zeros(lab.shape,np.uint8)
    exc[~pan]|=0x04
    exc[~np.isin(lab,SOFT+(28,))]|=0x08
    # Label 0 is unannotated background/fat, not growable soft tissue. Hardening
    # it here stops the real-label generate leak. The 1-voxel perivascular 0
    # seam lies 1.5 mm from 27, exactly like the seed's leak faces, so no
    # distance threshold can keep the seam soft without keeping the leak soft.
    exc[lab==0]|=0x08
    exc[lab==27]|=0x02
    d=ndi.distance_transform_edt(lab!=27,sampling=spacing)
    R[(d>0)&(d<=.7)]=.8
    return engine().build_fields(R,exc,pan,sp=spacing,bf_mm=5.)


def vessel_qc(labels,spacing=(1.,1.,1.)):
    """Report vessel-label topology without editing the label.

    The real PanTS 27 is not one object (3 cc26 / 5 cc6 components here), and a
    perivascular 0 seam can show up as a crack. A run must not claim
    "vessel preserved" without reporting this.
    """
    from scipy import ndimage as ndi
    lab=np.asarray(labels)
    v=lab==27
    st6=ndi.generate_binary_structure(3,1)
    st26=np.ones((3,3,3),bool)
    n6=ndi.label(v,st6)[1]
    n26=ndi.label(v,st26)[1]
    sizes6=np.bincount(ndi.label(v,st6)[0].ravel())[1:]
    sizes26=np.bincount(ndi.label(v,st26)[0].ravel())[1:]
    p=np.pad(v,1,mode='constant')
    opposite=((p[2:,1:-1,1:-1]&p[:-2,1:-1,1:-1])|
              (p[1:-1,2:,1:-1]&p[1:-1,:-2,1:-1])|
              (p[1:-1,1:-1,2:]&p[1:-1,1:-1,:-2]))
    crack0=int(np.count_nonzero((lab==0)&opposite))
    rim0=int(np.count_nonzero((lab==0)&ndi.binary_dilation(v,st6)))
    return dict(vessel_voxels=int(v.sum()),cc6=int(n6),cc26=int(n26),
                cc6_sizes=sorted((int(s) for s in sizes6),reverse=True),
                cc26_sizes=sorted((int(s) for s in sizes26),reverse=True),
                crack0_voxels=crack0,perivascular0_voxels=rim0,
                ok=bool(n26<=1 and crack0==0))
