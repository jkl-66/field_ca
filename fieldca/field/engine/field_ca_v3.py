"""field_ca_v3.py -- Interaction-Field CA: faithful MSD port + our four mechanisms.

Growth rules are taken verbatim from
``Tumor_Synthesis/cellular/csrc/interaction.cu`` (296 lines, Interaction-Field CA v2,
the kernel that actually produced the MSD theta* results):

  R1 proliferation  a voxel with ``0 < state < T`` and ``resistance <= r_growth_thresh``
                    gains one cell per step.  A voxel whose resistance exceeds the
                    threshold never fills, so it can never become an invasion source.
  R2 invasion       every voxel with ``state == T`` picks ONE of the 26 directions per
                    step (softmax over the scores below, temperature ``T_soft``), then
                    accepts it with probability ``sigmoid(lambda_press*p_accum
                    + lambda_inv*c_inv - R_target)``.  Success seeds the target with one
                    cell and zeroes that (source, direction) pressure counter; failure
                    increments it.
  R3 necrosis       ONE rule (MSD's own settled design, "修复后，P2C 式"): a ONE-SHOT
                    phase AFTER growth, driven by ``CAV3.necrotic_phase()``.  Call it
                    when the growth target is reached.  The seed's interior
                    (``self.seed`` eroded by ``death_rim``) is set to ``state = -1``,
                    then infection passes run: every dead voxel tries up to 3 random
                    directions and converts the FIRST mature neighbour (``state == T``)
                    it finds, at most one per pass
                    (``cellular/csrc/interaction.cu:61-89``, caller ``utils_visual.py:47-82``).
                    The necrotic set is therefore CONNECTED BY CONSTRUCTION -- every new
                    dead voxel touches an existing one, so it can never punch isolated
                    holes -- and its SIZE is set by the pass count, not by a per-voxel
                    probability.  MSD's group-meeting design table
                    (``make_meeting_chart.py:27-34``) measures it at 0-17% of the lesion
                    at trigger, mean ~8%.  There is no oxygen proxy in it and MSD has
                    none either: "hypoxia" is the motivating story, the mechanism is
                    core-seeded spread.
                    The LEGACY per-step crowding rule (``run_interaction_v2.py:277-296``:
                    every ``necrosis_every`` steps, every mature voxel with
                    >= ``occupied_threshold`` mature neighbours in its 3x3x3 box dies at
                    once) was DELETED on the user's instruction (2026-10-08).  It ran
                    INSIDE ``step()``, so it removed invasion sources and therefore DID
                    change the delivered mask; MSD's own audit
                    (``Tumor_Synthesis/necrosis_audit.json``) measured that family as
                    inert -- exactly 0% for one seed at 50/100/200 steps, 5.4-6.9% for
                    the others at 200 steps -- while this port's cohort ran 26-35%
                    (``n_deaths`` / final voxels).  Job 157448 is its record.  Nothing
                    in this module references it any more.
                    ``state < 0`` voxels are excluded from R1 and R2, so the
                    core cannot be re-invaded, and ``mask()`` is ``state != 0``, so the
                    core STAYS IN THE LESION (as it does in the PanTS labels).  That is
                    why the necrotic phase does not by itself change the delivered shape:
                    it rewrites viability, and the viability map is what the HU/texture
                    stage needs.
                    ``interaction.cu``'s own per-voxel R3 (``p_death``) stays OFF
                    (``p_death = 0.0``) -- MSD's own v2 caller does the same
                    (``run_interaction_v2.py:59``: "R3 OFF during growth; necrosis from
                    P2C-style phase").
  hard blocks       ``state < 0`` (dead), ``state >= T`` (already full),
                    ``excluded & 0x03`` (duct / vessel lumen), and R2 also blocks
                    ``R_target > r_invade_thresh``.
  two thresholds    MSD uses ONE resistance threshold in both R1 and R2, and its
                    production arm runs it at ``1e9``, i.e. OFF
                    (``run_interaction_v2.py:212``): resistance never hard-gates a move,
                    it only enters the softmax as ``-R``.  Here it is split into
                    ``r_growth_thresh`` (R1: can a cell MATURE here?) and
                    ``r_invade_thresh`` (R2: may this voxel be seeded at all?), and BOTH
                    DEFAULT TO ``1e9`` to match.  The old ``0.60/0.60`` pair made the port
                    STRICTER than the engine it ports -- a cell inside the capsule (R=0.55)
                    could never mature, so it could never invade again and no cell would
                    ever leave the gland.  The capsule is therefore a *soft* barrier: it
                    costs ``-R`` in the softmax and adds ``lambda_boundary*Bf``, and the way
                    through is the per-direction pressure counter in R2
                    (``lambda_press*p_accum`` eventually beats ``-R - lambda_boundary*Bf``)
                    -- exactly MSD's own breakthrough mechanism (MSD's resistance field has
                    no capsule band at all; its breakthrough is ``B_ext`` +
                    ``lambda_outward``).  Nothing is an absolute barrier by resistance any
                    more.  The only absolute barriers are POSITIONAL: ``excluded & 0x03``,
                    which after the 2026-10-08 vessel edit covers the vessel lumen AND the
                    ``wall_vox``-thick wall band around it (``vessel_layer.to_resistance``
                    with ``vessel_impenetrable=True``), so a vein is pushed and the tumour
                    advances into the vacated space, but the CA never enters the lumen.
  p_death           legacy, UNUSED (kept so older callers do not break).  It drove
                    ``interaction.cu``'s per-voxel-per-step death lottery, which peppers
                    the interior with single-voxel holes; those holes are pure surface and
                    destroy every shape metric (``_probe_shape.py``: a 12 mL mass fell from
                    sphericity 0.760 at p_death=0 to 0.442 at p_death=0.01).  Necrosis is
                    R3 above instead -- and note that the ``0.442`` figure is NOT evidence
                    about R3: the lottery kills surface voxels, whereas every R3 variant
                    only ever kills FULLY SURROUNDED mature voxels, so it cannot produce
                    that roughness.
  scores            ``-R - lambda_boundary*Bf + lambda_press*p + lambda_inv*c_inv
                    + lambda_axis*|off . axis|
                    + lambda_tangent*(1-|off . normal|)
                    - lambda_outward*max(off . normal, 0)
                    - lambda_step*(step - 1) + U(-0.1, +0.1)``
                    (the ``lambda_inv*c_inv`` term is a constant over directions, so it
                    cancels in the softmax but biases the Bernoulli acceptance).

                    There is NO ``lambda_attract*A`` term.  It was ported as dead code
                    (``A`` was always zeros) and has now been DELETED rather than left as
                    a zero -- ``build_fields`` never produced the field either, so the
                    whole ``attract`` key is gone from both the module and the field dict.
                    MSD's plexus attract is not an annotation we lack --
                    ``field_tuning.add_perivascular_channel`` synthesises it as
                    ``dilate(major_vessels, 4) & pancreas`` and feeds ``R *= 0.55``
                    there; the attract half is only ``+0.10``, exactly the noise
                    amplitude.  If it is ever wanted, port the RESISTANCE channel, not
                    this score term.  (The same term is identically zero in the older
                    ``field_ca_torch``: ``docs/field_script_meeting.md`` records that the
                    vessel mask is all-zero there, so ``attract_map`` is all-zero and
                    ``lambda_attract`` never mattered.)

There is no ``dr``, no ``4*pi*r^2*dr/vox`` budget, no ``steps_per_day``, no TVDT, no
cumsum and no carry.  Size is a POST-HOC choice of the step window, exactly as MSD did
in ``pick_steps_window.py``.

Field conventions (``to_resistance`` in ``vessel_layer.py`` supplies R / excluded):
  R           float32   resistance, low = easy to invade (fat 0.10, tumour 0.15,
                        parenchyma 0.30, capsule 0.55, vessel wall 0.85, ...)
  excluded    uint8     bit 0x01 duct lumen, 0x02 vessel lumen, 0x04 extrapancreatic
                        (soft), 0x08 hard (bone / metal / air)
  Bf          float32   boundary proximity 0 deep inside .. 1 on the gland surface
  normal      float32   (3, X, Y, Z) outward unit normal of the gland surface
  axis        float32   (3,) global preferred growth direction (gland long axis)
  pressure    int16     (X, Y, Z, 26) per-(voxel, direction) counter
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

__all__ = ["OFF26", "CAV3", "build_fields", "sphere", "shape_metrics", "steps_to_volume"]

# ----------------------------------------------------------------------------- offsets
def _offsets():
    o = []
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            for dk in (-1, 0, 1):
                if di == dj == dk == 0:
                    continue
                o.append((di, dj, dk))
    return np.asarray(o, np.int64)


OFF26 = _offsets()                       # (26, 3) int64
OFF26_T = torch.as_tensor(OFF26)         # (26, 3)
OFF26_N = np.linalg.norm(OFF26.astype(np.float64), axis=1)   # 1, sqrt2 or sqrt3


# ------------------------------------------------------------------------------- config
DEFAULTS = dict(
    threshold=10,            # T = cells per voxel before it may invade
    # --- NECROSIS ---------------------------------------------------------------
    # ``spread`` is the rule MSD settled on ("修复后，P2C 式"; ``death_mode`` in
    # cellular/csrc/interaction.cu:61-89, caller utils_visual.py:47-82): a ONE-SHOT
    # phase after growth in which dead voxels (state == -1) infect mature neighbours
    # (state == T) one shell at a time.  It is CONNECTED BY CONSTRUCTION -- every new
    # dead voxel is adjacent to an existing one, so it cannot punch isolated holes --
    # and its size is driven to ``death_core_frac``.  No oxygen proxy is used (MSD has
    # none either); the core is the seed's interior.
    #
    # The legacy per-step ``crowding`` rule (run_interaction_v2.py:277-296) was DELETED
    # 2026-10-08 on the user's instruction, along with its ``necrosis_mode`` switch,
    # ``necrosis_start``, ``necrosis_every`` and ``occupied_threshold``.  MSD's own audit
    # (msd/Tumor_Synthesis/necrosis_audit.json) measured that family as inert at 200 steps
    # (0-6.9%) while this port's own cohort ran 26-35% (n_deaths / final voxels) -- and
    # unlike this rule it ran inside step(), so it moved invasion sources and changed the
    # delivered mask.  Job 157448 is its record.  See the module docstring.
    necrosis=True,           # master switch for the phase
    death_steps=None,        # explicit pass count (MSD-faithful).  None (the default)
                             # means "run until death_core_frac is reached".
    death_core_frac=0.10,    # target necrotic fraction of the LESION.  The pass count
                             # cannot be a free constant: a shell of the front is ~1 voxel
                             # thick, so a ball of radius R needs about R*(1 - f**(1/3))
                             # passes.  MSD could use a fixed int(steps/7+1) only because
                             # its step budget was fixed; ours stops at a VOLUME target,
                             # where a fixed count gives 62% necrosis on a 2.7 mL lesion
                             # and 2.7% on an 84 mL one.
    death_start_ml=1.0,      # no necrotic core below this lesion volume
    death_rim=0,             # ``spread``: voxels eroded from the seed to make the core.
                             # 0 by default, because MSD writes ``-1`` at the core points
                             # themselves (``utils_visual.py:66``) without eroding.  An
                             # erosion is only needed to force the core strictly interior,
                             # and it silently ANNIHILATES a small observed lesion:
                             # PanTS_00000133's 98-voxel seed has no 6-connected interior,
                             # which turned the whole phase into a no-op in all five arms
                             # of job 157457.  Set it >0 to require a strictly interior core.
    death_prob=1.0,          # MSD coin-flips this at 0.5; a generative model should not,
                             # so the default is 1.0 = always
    p_death=0.0,             # LEGACY, unused: the old per-voxel death lottery
    lambda_press=0.5,
    lambda_inv=0.3,
    c_inv=1.0,
    lambda_boundary=0.5,
    # lambda_attract DELETED (2026-10-08): the term was structurally zero (A was always
    # zeros) and MSD's plexus channel is synthesised from the vessel mask, not
    # annotated.  See the module docstring.  A caller still passing lambda_attract in
    # cfg is simply ignored -- nothing reads it any more.
    lambda_axis=0.08,        # MSD theta* soft_axis_bias
    lambda_tangent=0.18,     # MSD theta* lambda_tangent
    lambda_outward=0.22,     # MSD theta* lambda_outward
    # --- ANISOTROPIC NEIGHBOURHOOD ---------------------------------------
    # The 26 lattice offsets are NOT physically equivalent, and treating them as
    # equivalent is what makes the front a Euclidean ball.  With equal weights a
    # corner move crosses sqrt3 x as much tissue as a face move for the same
    # score, so the growth front is isotropic by construction.  ``lambda_step``
    # charges each move for the distance it actually crosses, in units of the
    # finest lattice step: face 1.0, edge sqrt2, corner sqrt3, and on an
    # anisotropic grid the coarse-axis moves cost proportionally more.  Set 0.0
    # to recover the old isotropic 26-neighbour behaviour.
    lambda_step=0.35,
    temp=1.0,
    # --- resistance gating: MATCH THE MSD PRODUCTION ARM -------------------
    # interaction.cu gates on a SINGLE ``r_growth_thresh``, and
    # run_interaction_v2.py:212 runs it at 1e9, i.e. OFF: resistance never
    # hard-gates a move, it only enters the softmax score as ``-r`` (coefficient
    # hard-coded -1 in the kernel).  The old 0.60/0.60 pair below made the port
    # STRICTER than the engine it ports -- a cell inside the capsule at R=0.55
    # could never mature, so the tumour could never break out (T3).  Reset to
    # the production value; a nonzero threshold is still available as an arm.
    r_growth_thresh=1e9,     # R1: a cell cannot MATURE inside tissue above this
    r_invade_thresh=1e9,     # R2: the invadable ceiling (MSD: SAME value as R1)
    # ``excluded`` bit 0x08 (air / bone / metal) is SOFT in MSD:
    # interaction.cu:157 blocks only ``& 0x03`` (duct 0x01 + vessel 0x02), and
    # air/bone are merely discouraged by their R=1.0.  pdac_anatomy.py:174 even
    # stamps 0x08 on ALL extrapancreatic voxels, so treating it as hard would
    # forbid every capsular breakthrough.  False = MSD semantics; True restores
    # the stricter generation-only behaviour.
    hard_block_0x08=False,
    noise=0.2,
    seed_radius_mm=3.0,
    seed_state=1,
)


def _gather(f, idx, off):
    """(X,Y,Z) tensor -> (N,26) neighbour values, zero outside the grid."""
    sp = F.pad(f.unsqueeze(0).unsqueeze(0).float(), (1, 1, 1, 1, 1, 1))
    x = idx[:, 0] + 1
    y = idx[:, 1] + 1
    z = idx[:, 2] + 1
    cols = []
    for d in range(off.shape[0]):
        cols.append(sp[0, 0, x + int(off[d, 0]), y + int(off[d, 1]), z + int(off[d, 2])])
    return torch.stack(cols, 1)


def _gather3(f, idx):
    """(3,X,Y,Z) tensor -> (N,26,3) neighbour values (one column per component)."""
    cols = [_gather(f[c], idx, OFF26) for c in range(f.shape[0])]   # each (N,26)
    return torch.stack(cols, 2)                                     # (N,26,3)


def sphere(shape, sp, centre_mm, r_mm):
    ii, jj, kk = np.indices(shape, dtype=np.float32)
    dx = (ii - centre_mm[0]) * sp[0]
    dy = (jj - centre_mm[1]) * sp[1]
    dz = (kk - centre_mm[2]) * sp[2]
    return (dx * dx + dy * dy + dz * dz) <= r_mm * r_mm


# --------------------------------------------------------------------------- the CA
class CAV3:
    """Voxel-parallel interaction-field CA (MSD rules) on a single cropped patch."""

    def __init__(self, fields, cfg=None, seed=0, device="cpu"):
        self.cfg = dict(DEFAULTS)
        if cfg:
            self.cfg.update(cfg)
        self.device = torch.device(device)
        self.shape = tuple(int(s) for s in fields["R"].shape)
        f = lambda a, dt: torch.as_tensor(np.ascontiguousarray(a), dtype=dt, device=self.device)
        self.R = f(fields["R"], torch.float32)
        self.exc = f(fields["excluded"], torch.uint8)
        self.Bf = f(fields["Bf"], torch.float32)
        self.normal = f(fields["normal"], torch.float32)
        self.sp = np.asarray(fields.get("sp", (1.0, 1.0, 1.0)), np.float64)
        self.vox_mm3 = float(np.prod(self.sp))
        ax = np.asarray(fields.get("axis", [0.0, 0.0, 1.0]), np.float64)
        n = np.linalg.norm(ax)
        self.axis = torch.as_tensor(ax / n if n > 0 else np.array([0.0, 0.0, 1.0]),
                                    dtype=torch.float32, device=self.device)
        self.state = torch.zeros(self.shape, dtype=torch.int16, device=self.device)
        # the mask the tumour was seeded from; ``necrotic_core`` erodes THIS, because
        # MSD seeds its necrotic phase from the initialising cluster, not from the
        # geometric centre (utils_visual.py:351-382 collects ``core_point`` while the
        # seed cells are placed).  None until a seeding call has happened.
        self.seed = None
        self.pressure = torch.zeros(*self.shape, OFF26.shape[0],
                                    dtype=torch.int16, device=self.device)
        self.gen = torch.Generator(device="cpu")
        self.gen.manual_seed(int(seed))
        self.tumour = torch.zeros(self.shape, dtype=torch.bool, device=self.device)
        self.occupied = torch.zeros(self.shape, dtype=torch.bool, device=self.device)
        self.history = []
        self.n_step = 0
        self.attempts = 0
        self.success = 0
        self.deaths = 0
        self.death_steps_used = 0     # passes the last ``necrotic_phase`` call actually ran

    # ------------------------------------------------------------------ seeding
    def seed_sphere(self, centre_mm, r_mm, sp):
        m = sphere(self.shape, sp, centre_mm, r_mm)
        t = torch.as_tensor(m, device=self.device)
        self.state[t] = int(self.cfg["seed_state"])
        self.seed = t.clone()
        self._refresh()

    def seed_from_mask(self, m):
        """Seed from a voxel mask (the observed lesion) and remember it as ``self.seed``.

        The callers used to poke ``ca.state[t] = seed_state`` by hand, which left
        ``self.seed`` unset and therefore made ``necrotic_phase`` a silent no-op.
        """
        t = torch.as_tensor(np.ascontiguousarray(np.asarray(m, bool)),
                            device=self.device)
        self.state[t] = int(self.cfg["seed_state"])
        self.seed = t.clone()
        self._refresh()
        return int(t.sum())

    def _refresh(self):
        # ``tumour`` = viable (state > 0); ``occupied`` = the LESION, which includes the
        # necrotic core (state == -1).  MSD's own export does the same: ``smooth_tumor_mask``
        # keeps ``state >= 5 | state < 0`` (run_interaction_v2.py:274).
        self.tumour = self.state > 0
        self.occupied = self.state != 0

    # --------------------------------------------------------------- necrosis
    # MSD's ``death_mode`` (cellular/csrc/interaction.cu:61-89) driven by its one-shot
    # caller (utils_visual.py:47-82).  Dead voxels infect mature neighbours one shell at
    # a time, so the necrotic set is CONNECTED BY CONSTRUCTION -- it cannot punch
    # isolated holes -- and its size is driven to ``death_core_frac`` rather than set by a
    # per-voxel probability.  There is no oxygen proxy in it (MSD has none either): the
    # core is simply the interior of the seeding cluster.  See DEFAULTS for the
    # calibration provenance (0-17%, mean ~8% at trigger).  The legacy per-step crowding
    # rule was deleted 2026-10-08.
    DEATH_TRIES = 3          # interaction.cu:75 -- up to 3 random directions per dead voxel

    def necrotic_core(self, rim=None):
        """The seed's interior: ``self.seed`` eroded by ``death_rim`` voxels.

        Returns None when the seed has no interior at all.  A thin sheet has no hypoxic
        core and therefore gets no necrosis -- that is the intended behaviour, not a
        failure; MSD gates the same way but on a step count (``steps > 30``).
        """
        if self.seed is None or not bool(self.seed.any()):
            return None
        rim = int(self.cfg.get("death_rim", 1)) if rim is None else int(rim)
        if rim <= 0:
            return self.seed.clone()
        from scipy import ndimage as ndi
        m = self.seed.detach().cpu().numpy()
        er = ndi.binary_erosion(m, ndi.generate_binary_structure(3, 1), iterations=rim)
        if not er.any():
            return None
        return torch.as_tensor(np.ascontiguousarray(er), device=self.device)

    def _death_pass(self, T):
        """One shell of the necrotic front.

        Only voxels that were ALREADY dead when the pass began may infect, so a pass
        adds exactly one layer.  (The CUDA kernel lets a thread see a neighbour a
        sibling thread killed in the same launch; that race is not worth reproducing --
        it only changes which voxels of the same shell die.)
        """
        dead = (self.state == -1).nonzero(as_tuple=False)
        if not dead.numel():
            return 0
        n = dead.shape[0]
        nb_state = _gather(self.state, dead, OFF26)          # (N,26) float, 0 outside
        live = nb_state == float(T)                          # mature neighbours only
        if not bool(live.any()):
            return 0
        # random priority + argmin over the mature columns == "try up to DEATH_TRIES
        # random directions, keep the first mature one" (interaction.cu:75-86)
        prio = torch.rand(n, OFF26.shape[0], generator=self.gen).to(self.device)
        prio = torch.where(live, prio, torch.full_like(prio, 2.0))
        best = prio.argmin(1)                                # (N,)
        ok = prio.gather(1, best.view(-1, 1)).view(-1) < 1.5
        if not bool(ok.any()):
            return 0
        off = OFF26_T.to(self.device)
        tgt = dead[ok] + off[best[ok]]
        self.state[tgt[:, 0], tgt[:, 1], tgt[:, 2]] = -1
        # a target chosen by two dead voxels is still just necrotic, so no CAS needed
        return int(torch.unique(tgt, dim=0).shape[0])

    def necrotic_phase(self, core=None, steps=None, prob=None):
        """One-shot post-growth necrosis -- CALL THIS WHEN GROWTH HAS FINISHED.

        Faithful to MSD ``death_mode`` + ``utils_visual.grow_tumor``: normalise the
        state, seed the core with ``-1``, then run infection passes.  Two ways to size
        the phase, chosen by ``death_steps``:

        * ``death_steps`` an integer -- exactly that many passes.  This is the
          MSD-faithful knob (``int(steps/7+1)``), kept so the two can be compared.
        * ``death_steps=None`` (the default) -- run until ``death_core_frac`` of the
          lesion is necrotic.  A fixed pass count is NOT portable: the front advances
          about one voxel per pass, so 8 passes is 62% necrosis on a 2.7 mL lesion,
          2.7% on an 84 mL synthetic one, and 57% on a real 24 mL PanTS one.  The
          target is what we actually want to control.

        Growth is not run inside this phase, so the geometry is frozen; the phase
        rewrites viability only, and because ``mask()`` is ``state != 0`` the necrotic
        core stays part of the lesion (PanTS labels include it too).

        Returns the cumulative ``self.deaths`` counter, not the delta.
        """
        c = self.cfg
        if not bool(c.get("necrosis", True)):
            return 0
        if steps is not None:
            fixed = int(steps)
        elif c.get("death_steps") is not None:
            fixed = int(c["death_steps"])          # explicit, MSD-faithful knob
        else:
            fixed = None                           # adaptive: drive to death_core_frac
        target = float(c.get("death_core_frac", 0.10))
        if core is None:
            gate = float(c.get("death_start_ml", 0.0))
            ml = float((self.state > 0).sum()) * self.vox_mm3 / 1000.0
            if gate > 0.0 and ml < gate:
                return 0
            core = self.necrotic_core()
        if core is None:
            return 0
        core_t = core if torch.is_tensor(core) else torch.as_tensor(
            np.ascontiguousarray(np.asarray(core, bool)), device=self.device)
        core_t = core_t.to(self.device).bool()
        if not bool(core_t.any()):
            return 0
        p = float(c.get("death_prob", 1.0)) if prob is None else float(prob)
        if p < 1.0 and torch.rand(1, generator=self.gen).item() >= p:
            return 0
        T = int(c["threshold"])
        # utils_visual.py:53-54 -- boundary markers cleared, and everything at or above
        # the maturation threshold collapses to exactly ``threshold``.
        self.state[self.state >= 160] = 0
        self.state[self.state >= T] = T
        # The core must not already exceed the target.  With the observed lesion as the
        # seed (``--seed-mode lesion``) a single erosion can cover a third of the final
        # mask -- the D0 arm of job 157457 measured 35% on PanTS_00000026 -- and no pass
        # count can undo that.  So in adaptive mode the core is eroded until it fits,
        # which is what "the hypoxic centre" means anyway.
        seeded = core_t & (self.state > 0)
        if fixed is None:
            from scipy import ndimage as ndi
            les_n = int((self.state > 0).sum())
            rim = 0
            while les_n > 0 and int(seeded.sum()) > target * les_n and rim < 64:
                rim += 1
                er = ndi.binary_erosion(core_t.detach().cpu().numpy(),
                                        ndi.generate_binary_structure(3, 1),
                                        iterations=rim)
                if not er.any():
                    break
                seeded = torch.as_tensor(np.ascontiguousarray(er),
                                         device=self.device) & (self.state > 0)
        # The geometric rule gives the RIGHT SCALING but undershoots the delivered
        # fraction, because only mature cells (state == threshold) can be infected and
        # the lesion is not a ball.  So it is used as the cap and the phase stops as soon
        # as the target fraction is reached -- exact on target, still one voxel per pass.
        cap = fixed if fixed is not None else max(4, 3 * self.death_steps_for())
        cap = max(0, int(cap))
        self.state[seeded] = -1
        self.deaths += int(seeded.sum())
        ran = 0
        while ran < cap:
            if fixed is None and self.necrotic_fraction() >= target:
                break
            self.deaths += self._death_pass(T)
            ran += 1
        self.death_steps_used = ran
        self._refresh()
        return int(self.deaths)

    def necrotic_fraction(self):
        """Necrotic voxels over lesion voxels -- the number MSD's chart quotes."""
        les = int((self.state != 0).sum())
        return 0.0 if les == 0 else float((self.state == -1).sum()) / les

    def death_steps_for(self, frac=None):
        """Geometric pass-count estimate, used as the CAP of the adaptive phase.

        The front advances ~1 voxel per pass, so an r/R radius ratio of ``frac**(1/3)``
        leaves ``R*(1 - frac**(1/3))`` shells to convert.  This is why the pass count
        cannot be a single constant: on a 2.7 mL lesion 8 passes is 62% necrosis, on an
        84 mL one it is 2.7%.  The estimate overshoots the delivered fraction (only
        mature cells can be infected, and the lesion is not a ball), which is why
        ``necrotic_phase`` uses it as an upper bound and stops on the target instead.
        """
        f = float(self.cfg.get("death_core_frac", 0.10)) if frac is None else float(frac)
        f = min(max(f, 1e-4), 0.95)
        n = int((self.state != 0).sum())
        if n <= 0:
            return 0
        r_vox = (3.0 * n / (4.0 * np.pi)) ** (1.0 / 3.0)
        return max(1, int(round(r_vox * (1.0 - f ** (1.0 / 3.0)))))

    # ------------------------------------------------------------------ one step
    def step(self):
        c = self.cfg
        T = int(c["threshold"])

        # --- R1 proliferation -------------------------------------------------
        grow = (self.state > 0) & (self.state < T) & (self.R <= float(c["r_growth_thresh"]))
        self.state[grow] += 1

        # --- R2 invasion ------------------------------------------------------
        src = (self.state == T).nonzero(as_tuple=False)
        if src.numel():
            n = src.shape[0]
            nb_state = _gather(self.state, src, OFF26)
            nb_R = _gather(self.R, src, OFF26)
            nb_exc = _gather(self.exc, src, OFF26).to(torch.int32)
            nb_Bf = _gather(self.Bf, src, OFF26)
            nb_n = _gather3(self.normal, src)                     # (N,26,3)
            # --- PHYSICAL FRAME ------------------------------------------------
            # The offsets are lattice indices.  Every direction term must be built
            # in millimetre space: the old code normalised with OFF26_N (index
            # space) and then dotted the PHYSICAL ``normal`` and ``axis`` against
            # index-space offsets -- mixed frames, and with anisotropic spacing a
            # 1-voxel step along a 5 mm axis scored the same as a 1-voxel step
            # along a 0.6 mm axis.
            sp_t = torch.as_tensor(self.sp, dtype=torch.float32,
                                   device=self.device).view(1, 1, 3)
            off = OFF26_T.to(self.device).float().unsqueeze(0) * sp_t   # (1,26,3) mm
            onorm = off.norm(dim=-1).clamp_min(1e-6)                    # (1,26) mm
            dirv = off / onorm.unsqueeze(-1)                            # unit, physical
            dn = (dirv * nb_n).sum(-1)                                  # cos(move, normal)
            nb_press = self.pressure[src[:, 0], src[:, 1], src[:, 2]].float()   # (N,26)
            outside = (nb_exc & 0x04) != 0
            nb_press = torch.where(outside, torch.zeros_like(nb_press), nb_press)
            axis_dot = (dirv * self.axis.view(1, 1, 3)).sum(-1).abs()   # |cos(move, axis)|
            # distance crossed by this move, in units of the finest lattice step
            step = (onorm / float(np.min(self.sp))).view(1, OFF26.shape[0])
            # NOTE (bugfix): this drew WITHOUT device=, so on CUDA the noise came back
            # on the CPU and `scores` mixed cuda:0 with cpu -> "Expected all tensors to
            # be on the same device".  It only ever blew up from step ~10 onward, i.e.
            # the first step where any voxel reached state == T and the R2 block ran at
            # all -- which is why a 1-step GPU smoke test looked fine.
            # Keep the generator on the CPU (torch.rand requires it) and move the draw.
            noise = (torch.rand(n, OFF26.shape[0], generator=self.gen,
                                device="cpu").to(self.device) - 0.5) * float(c["noise"])
            scores = (-nb_R
                      - float(c["lambda_boundary"]) * nb_Bf
                      + float(c["lambda_press"]) * nb_press
                      + float(c["lambda_axis"]) * axis_dot
                      + float(c["lambda_tangent"]) * (1.0 - dn.abs())
                      - float(c["lambda_outward"]) * dn.clamp(min=0.0)
                      - float(c.get("lambda_step", 0.35)) * (step - 1.0)
                      + noise)
            # in-bounds test
            shp = torch.tensor(self.shape, device=self.device).view(1, 3)
            tgt = src.unsqueeze(1) + OFF26_T.to(self.device).unsqueeze(0)        # (N,26,3)
            inb = ((tgt >= 0) & (tgt < shp)).all(-1)
            ok = (inb
                  & (nb_state < T)
                  & (nb_state >= 0)
                  & ((nb_exc & 0x03) == 0))     # 0x01 duct lumen, 0x02 vessel lumen
            if bool(c.get("hard_block_0x08", False)):
                ok = ok & ((nb_exc & 0x08) == 0)  # only if air/bone must be absolute
            if float(c["r_invade_thresh"]) < 1e8:
                ok = ok & (nb_R <= float(c["r_invade_thresh"]))
            scores = torch.where(ok, scores, torch.full_like(scores, -1e9))
            m = scores.max(1, keepdim=True).values
            probs = torch.exp((scores - m) / float(c["temp"]))
            probs = torch.where(ok, probs, torch.zeros_like(probs))
            tot = probs.sum(1, keepdim=True)
            live = (tot[:, 0] > 0)
            if bool(live.any()):
                p = torch.where(tot > 0, probs / tot.clamp_min(1e-30), torch.zeros_like(probs))
                # NOTE (bugfix): self.gen is a CPU generator by design (see __init__), and
                # torch 2.0.1 requires the generator device to MATCH the tensor device, so
                # `torch.multinomial(cuda_probs, generator=cpu_gen)` raises "Expected a
                # 'cuda' device type for generator but found 'cpu'".  Swapping in a cuda
                # generator does not work either -- the draws below at :291 and the noise
                # at :251 are deliberately CPU-side.  Sample on the CPU instead and move
                # the chosen indices back, which keeps one generator and one RNG stream
                # for both devices.
                from support_categorical_v1 import sample_supported
                chosen = sample_supported(p[live], self.gen, allowed=ok[live]).to(self.device)
                sl = src[live]
                a = torch.arange(sl.shape[0], device=self.device)
                cs = chosen
                selected_allowed = ok[live][a, cs]
                selected_target = sl + OFF26_T.to(self.device)[cs]
                if not bool(selected_allowed.all()):
                    raise RuntimeError("Selected CA target outside allowed support; no repair")
                if not bool(((selected_target >= 0) & (selected_target < shp)).all()):
                    raise RuntimeError("Selected CA target out of bounds; no repair")
                selected_exc = self.exc[selected_target[:, 0], selected_target[:, 1], selected_target[:, 2]].to(torch.int32)
                selected_hard = (selected_exc & 0x03) != 0
                if bool(c.get("hard_block_0x08", False)):
                    selected_hard = selected_hard | ((selected_exc & 0x08) != 0)
                if bool(selected_hard.any()):
                    raise RuntimeError("Selected CA target has current protected hard bit; no repair")
                sel_R = nb_R[live][a, cs]
                sel_p = nb_press[live][a, cs]
                sel_out = outside[live][a, cs]
                logit = (float(c["lambda_press"]) * sel_p
                         + float(c["lambda_inv"]) * float(c["c_inv"])
                         - sel_R)
                acc = torch.rand(sl.shape[0], generator=self.gen, device="cpu")
                acc = acc.to(self.device)
                good = acc < torch.sigmoid(logit)
                self.attempts += int(sl.shape[0])
                self.success += int(good.sum())
                # increments on the target voxel (clamped at T, dead/full excluded)
                if bool(good.any()):
                    ti = sl[good] + OFF26_T.to(self.device)[cs[good]]
                    lin = (ti[:, 0] * self.shape[1] + ti[:, 1]) * self.shape[2] + ti[:, 2]
                    flat = self.state.reshape(-1)
                    add = torch.zeros(flat.numel(), dtype=torch.int16, device=self.device)
                    add.index_add_(0, lin, torch.ones(lin.shape[0], dtype=torch.int16,
                                                      device=self.device))
                    flat += add
                    torch.clamp_(flat, max=T)
                    self.pressure[sl[good][:, 0], sl[good][:, 1], sl[good][:, 2],
                                  cs[good]] = 0
                bad = ~good & (~sel_out)
                if bool(bad.any()):
                    ii = sl[bad][:, 0]
                    jj = sl[bad][:, 1]
                    kk = sl[bad][:, 2]
                    cc = cs[bad]
                    self.pressure[ii, jj, kk, cc] = self.pressure[ii, jj, kk, cc] + 1

        # --- R3 necrosis is NOT here -----------------------------------------
        #   It is a ONE-SHOT post-growth phase: call ``necrotic_phase`` once the growth
        #   target is reached.  The legacy per-step crowding rule that used to live at
        #   this spot was deleted 2026-10-08 -- see DEFAULTS and the module docstring.

        self.n_step += 1
        self._refresh()
        return self

    # ------------------------------------------------------------------ running
    def run(self, n_steps, record_every=1, callback=None, every=0):
        for _ in range(int(n_steps)):
            self.step()
            if callback is not None and every and (self.n_step % int(every) == 0):
                callback(self)
            if record_every and (self.n_step % int(record_every) == 0):
                self.history.append(self.snapshot())
        return self

    def snapshot(self):
        t = self.occupied
        n = int(t.sum())
        return dict(step=self.n_step, n_vox=n, volume_ml=n * self.vox_mm3 / 1000.0,
                    n_viable=int((self.state > 0).sum()),
                    n_necrotic=int((self.state < 0).sum()),
                    n_full=int((self.state >= self.cfg["threshold"]).sum()),
                    n_attempts=int(self.attempts), n_success=int(self.success),
                    n_deaths=int(self.deaths),
                    bbox=_bbox(t.cpu().numpy()))

    def volume_ml(self, sp):
        return float(self.occupied.sum()) * float(np.prod(sp)) / 1000.0

    def mask(self):
        # the LESION mask (viable + necrotic core).  Derived from ``state`` on the fly:
        # the cached buffers are only refreshed inside ``step()``, so any external edit of
        # ``state`` (e.g. clearing the lumen a displaced vessel has just moved onto) would
        # otherwise be invisible to this call.
        return (self.state != 0).cpu().numpy()

    def viable(self):
        return (self.state > 0).cpu().numpy()

    # ------------------------------------------------------- vessel feedback hook
    def update_fields(self, R=None, exc=None, Bf=None, normal=None, where=None):
        """Replace (parts of) the static fields in place -- used by the vessel loop."""
        if R is not None:
            t = torch.as_tensor(np.ascontiguousarray(R), dtype=torch.float32, device=self.device)
            if where is None:
                self.R = t
            else:
                w = torch.as_tensor(np.ascontiguousarray(where), dtype=torch.bool,
                                    device=self.device)
                self.R = torch.where(w, t, self.R)
        if exc is not None:
            t = torch.as_tensor(np.ascontiguousarray(exc), dtype=torch.uint8, device=self.device)
            if where is None:
                self.exc = t
            else:
                w = torch.as_tensor(np.ascontiguousarray(where), dtype=torch.bool,
                                    device=self.device)
                self.exc = torch.where(w, t, self.exc)
        if Bf is not None:
            self.Bf = torch.as_tensor(np.ascontiguousarray(Bf), dtype=torch.float32,
                                      device=self.device)
        if normal is not None:
            self.normal = torch.as_tensor(np.ascontiguousarray(normal), dtype=torch.float32,
                                          device=self.device)


# ----------------------------------------------------------------- static fields
def build_fields(R, excluded, pan, axis=None, bf_mm=5.0, sp=(1.0, 1.0, 1.0)):
    """Boundary proximity + outward normal of the gland surface.

    ``Bf`` ramps from 0 at ``bf_mm`` inside the gland to 1 on the surface (and stays 1
    outside).  ``normal`` is the unit gradient of the signed distance ``d_out - d_in``,
    so it points outward on both sides of the surface.
    """
    from scipy import ndimage as ndi
    sp = np.asarray(sp, np.float64)
    pan = np.asarray(pan, bool)
    din = ndi.distance_transform_edt(pan, sampling=sp)
    dout = ndi.distance_transform_edt(~pan, sampling=sp)
    sdf = dout - din
    g = np.gradient(sdf, *sp)
    nrm = np.sqrt(g[0] ** 2 + g[1] ** 2 + g[2] ** 2)
    nrm[nrm < 1e-9] = 1.0
    normal = np.stack([g[i] / nrm for i in range(3)]).astype(np.float32)
    Bf = np.clip(1.0 - din / float(bf_mm), 0.0, 1.0).astype(np.float32)
    Bf[~pan] = 1.0
    ax = np.asarray(axis, np.float64) if axis is not None else _principal_axis(pan, sp)
    # ``sp`` MUST travel with the fields.  Without it CAV3 falls back to (1,1,1), so
    # ``vox_mm3`` reports volumes a factor of prod(sp) too small and the physical
    # ``lambda_step`` term silently changes meaning.  Callers used to patch this in by
    # hand (``fields["sp"] = sp``) and one of them forgot, which is exactly the kind of
    # silent failure this return value exists to prevent.
    return dict(R=np.asarray(R, np.float32), excluded=np.asarray(excluded, np.uint8),
                Bf=Bf, normal=normal, axis=ax, sp=np.asarray(sp, np.float64))


def _principal_axis(mask, sp):
    idx = np.argwhere(mask).astype(np.float64)
    if idx.shape[0] < 10:
        return np.array([0.0, 0.0, 1.0])
    x = (idx - idx.mean(0)) * np.asarray(sp, np.float64)
    c = np.cov(x.T)
    w, v = np.linalg.eigh(c)
    return v[:, int(np.argmax(w))]


# -------------------------------------------------------------------- shape metrics
def _bbox(m):
    if not m.any():
        return None
    idx = np.argwhere(m)
    return [list(map(int, idx.min(0))), list(map(int, idx.max(0)))]


def _components(m, full=True):
    from scipy import ndimage as ndi
    st = np.ones((3, 3, 3), bool) if full else None
    lab, n = ndi.label(m, structure=st)
    return int(n)


def _surface_area(mask, sp):
    """Marching-cubes surface area (mm^2); falls back to the voxel-face estimate."""
    try:
        from skimage import measure
        m = np.pad(np.asarray(mask, np.float32), 1)
        verts, faces, _n, _v = measure.marching_cubes(m, 0.5, spacing=sp)
        return float(measure.mesh_surface_area(verts, faces))
    except Exception:                                            # noqa: BLE001
        from scipy import ndimage as ndi
        er = ndi.binary_erosion(mask, np.ones((3, 3, 3), bool))
        return float(int((mask & ~er).sum()) * np.prod(np.sort(sp)[::-1][:2]))


def shape_metrics(mask, sp, fill=True):
    """volume / surface / sphericity / elongation / flatness / components.

    ``fill`` closes enclosed cavities before measuring.  A segmented PDAC is a *solid*
    label even when the lesion is necrotic, so any cavity belongs to the mass; the raw
    voxel count and the number of cavity voxels are still reported separately
    (``n_vox_raw`` / ``n_cavity_vox``).

    NOTE on an earlier mis-attribution here: this docstring used to blame R3 for taking
    a 12 mL mass from sphericity 0.760 to 0.442.  That number came from the *lottery*
    (``p_death=0.01``), which kills surface voxels.  No R3 variant can do that -- both
    only kill mature voxels that are fully surrounded, and ``state = -1`` voxels are
    still counted by ``mask()`` (``state != 0``) and then filled here, so they do not
    even register as cavities.  ``fill`` is kept because the delivery path measures
    masks that have been through morphological closing and largest-component selection,
    and because the metrics must stay comparable across every arm measured so far.
    """
    from scipy import ndimage as ndi
    sp = np.asarray(sp, np.float64)
    raw = np.asarray(mask, bool)
    n_raw = int(raw.sum())
    if fill and n_raw:
        m = ndi.binary_fill_holes(raw)
    else:
        m = raw
    n = int(m.sum())
    vox = float(np.prod(sp))
    out = dict(n_vox=n, n_vox_raw=n_raw, n_cavity_vox=n - n_raw,
               volume_ml=n * vox / 1000.0,
               volume_ml_raw=n_raw * vox / 1000.0,
               components=_components(raw, True), components6=_components(raw, False))
    if n == 0:
        return out
    area = _surface_area(m, sp)
    v = n * vox
    out["surf_area_mm2"] = round(area, 1)
    out["sphericity"] = float((36.0 * np.pi * v * v) ** (1.0 / 3.0) / max(area, 1e-9))
    idx = np.argwhere(m).astype(np.float64)
    x = (idx - idx.mean(0)) * sp
    w = np.linalg.eigvalsh(np.cov(x.T))
    w = np.sort(np.clip(w, 1e-9, None))[::-1]
    out["elongation"] = float(np.sqrt(w[0] / max(w[2], 1e-12)))
    out["flatness"] = float(np.sqrt(w[1] / max(w[2], 1e-12)))
    out["extent_mm"] = [round(float((idx[:, d].max() - idx[:, d].min() + 1) * sp[d]), 2)
                        for d in range(3)]
    return out


def steps_to_volume(history, target_ml):
    """First step at which the volume reaches ``target_ml`` (None if never)."""
    for h in history:
        if h["volume_ml"] >= target_ml:
            return h["step"]
    return None


def steps_curve(history):
    return np.asarray([[h["step"], h["n_vox"], h["volume_ml"]] for h in history], np.float64)
