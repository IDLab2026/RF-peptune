"""Out-of-loop Boltz-2 geometry with receptor-only alignment."""

import numpy as np


def geometry_metrics(receptor, peptide, ref_rec, ref_pep):
    if receptor.shape != ref_rec.shape or peptide.shape != ref_pep.shape:
        raise ValueError("Boltz geometry arrays do not match the parent")
    x, y = receptor - receptor.mean(0), ref_rec - ref_rec.mean(0)
    u, _, vt = np.linalg.svd(x.T @ y)
    rot = u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt
    trans = ref_rec.mean(0) - receptor.mean(0) @ rot
    aligned = peptide @ rot + trans

    def rmsd(first, second):
        return float(np.sqrt(np.mean(np.sum((first - second) ** 2, axis=1))))

    rotations = [rmsd(np.roll(aligned, -shift, axis=0), ref_pep) for shift in range(len(peptide))]
    shift = int(np.argmin(rotations))
    return {
        "boltz2_rmsd_A": rotations[shift], "boltz2_rot_shift": shift,
        "boltz2_registered_rmsd_A": rotations[0],
        "kabsch_target_residual_A": rmsd(receptor @ rot + trans, ref_rec),
    }
