# Source audit

The audit used the supplied final manuscript *Computational benchmark of structural gating and endpoint selection in macrocyclic peptides* and the archived per-parent candidate records for both the original 334-parent cohort and the 160-parent expansion cohort. The release leaves the campaign source tree and files intact.

| Item | Local implementation and replay |
|---|---|
| Feasibility | Raw no-harm floor −0.02. Both the maximum and sum of permeability and solubility deltas use Fₜ = 0.02 (GABARAP), 0.03 (MCL1), or 0.05 (MDM2). The normalized violation check accepts values ≤1×10⁻¹² for numerical tolerance. |
| Chebyshev | All scored depth ≥2 states are eligible. The order is minimum raw delta, mean raw delta, Δpermeability + Δsolubility, then lexicographically larger sequence. CPU candidate-level replay across all 494 parents (334 original + 160 expansion) reproduced all 1,965 delivered endpoints across the four Chebyshev arms with zero discrepancies across all 2,470 parent–arm summary rows. Exactly 58 of 491 W1-only selections were outside the feasible pool (26 with empty pools and 32 with non-empty pools). |
| Perm-directed | Depth ≥2 feasible states feed tier F before F′. The three auxiliary head cutoffs are 0 and −0.01, respectively. Maximum permeability delta and then lexicographically smallest entry ID are applied within a tier. CPU candidate-level replay across all 494 parents reproduced 436 selections from F, 21 from F′, and 37 no-output cases (457 delivered endpoints). W1-only and Perm-directed shared the identical 115,097 scored states across all 494 parents. |
| Abs-pair | The 28,968 singleton rescreens produced 17,715 relative-W1 actions and 19,740 absolute-W1 actions. The identical 311,710 relative-W1-induced pair records produced 230,396 Pair edges and 262,790 Abs-pair edges. Edges require observed dual-model passes and admitted singleton endpoints. |
| Search budget and seed | Checked all 494 SHA256 parent seeds against all 1,976 trace seeds and verified all 462,878 distinct non-parent evaluations across the four stored physical trajectories (original 334 + expansion 160). Every parent-arm trajectory was within its 256-state cap. Exact feasibility inequalities and the ≤1×10⁻¹² normalized-violation rule agreed for every scored state. Code maps the rare modulo-zero seed to 1. |
| Out-of-loop geometry | Checked the registered index-aligned Boltz-2 calculation against archived coordinates. The GABARAP example returned registered RMSD 0.7876 Å, terminal C–N 1.3161 Å and rotation shift 0. |
| Statistics | The local paired tables reproduce 298/494 to 395/494 pose retention, 291/494 to 356/494 joint success, 0.5472005 primary PoS, and Wald χ² = 4.1031 (P = 0.12854). The Abs-pair matched comparison in source-table order reproduces Holm-adjusted P = 0.04065 for pose retention and P = 0.0126 for mean RMSD. |

## Implementation details

- The position rule uses the peptide side-chain heavy atoms, or its Cα for a glycine backbone, against receptor heavy atoms. The 20 Å default applies when no distances can be computed. Site selection uses parent sequence identities to prioritize non-Gly and non-Pro positions and adds excluded positions only if needed.
- The paper presents exact inequalities and the SHA256 modulo formula. The numerical feasibility tolerance and modulo-zero handling above are explicit in the code. All 494 recorded seeds agree.
- The MCTS objective profile has a separate target-specific configuration field for minimum raw deltas. It does not replace the raw feasibility floors above. MCTS ranking uses empirical CDF transforms and commits raw-delta values for readout.
- The archived descriptor routine counts charge at pH 7.4 as K + R − D − E for canonical rings. It also records RDKit input formal charge as a separate field.
- The standalone AF wrapper stops on technical inference failures so they can be diagnosed. The archived batch scripts logged failed model predictions before campaign-level handling. The packaged Boltz coordinate evaluator reproduces the geometry formulas on prediction files. Full campaign QC also checked template provenance, sequence and stereochemistry.
- Core MCTS and scoring logic were taken from the frozen research source. The release adds path-independent entry points, small input schemas, and analysis and plotting adapters. The full model-based campaign, including new AF-Multimer and Boltz-2 inference, was outside the local release smoke test.

## Figure and text reconciliation

The local plotting source for all six main figures and Supplementary Figs. 1–7 predates the final manuscript layouts. Selected final numerical panels can be redrawn from the processed tables. Complete final production layouts, including Supplementary Fig. 9, could not be matched to local generation scripts.

The source analysis schema includes a legacy AF-Multimer joint flag for the instrument comparison. The main pose and joint-yield comparisons derive the outcomes anew from Boltz-2 geometry and the four-positive property rule.
