#!/usr/bin/env python3
"""Ray-trace the RF-PepTune structural panels and verify the exported PNGs."""

from itertools import combinations
from pathlib import Path
import argparse
import json
import os
import tempfile
import traceback

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

os.environ["PYOPENGL_PLATFORM"] = "osmesa"
import pymol
from pymol import cmd
from pymol.cgo import BEGIN, COLOR, END, NORMAL, TRIANGLE_STRIP, VERTEX

CORE_SIZE = (2200, 2000)
THUMB_SIZE = (1200, 1200)
DPI = 600

CASES = {
    "MCL1": {
        "figure": "fig1c",
        "parent": "LDPALGAALGVGP",
        "ungated": ("VDPAPGAALGVGP", (1, 5), 1.320),
        "w1_only": ("LDPALGASMGVGP", (8, 9), 1.337),
    },
    "GABARAP": {
        "figure": "fig6d",
        "parent": "VDECVAAGKPMCDLDT",
        "ungated": ("VPECVAAGKPGCDLKT", (2, 11, 15), 1.321),
        "perm_directed": ("VPECVAAGKPMCDIDP", (2, 14, 16), 1.316),
    },
    "MDM2": {
        "figure": "supp2a",
        "parent": "KYDPITDMLLSGVLGEPP",
        "ungated": ("KYQPITDMLLSGVAGEPP", (3, 14), 1.323),
        "w1_only": ("KYNPITDMLLSGCLGEPP", (3, 13), 1.345),
        "perm_directed": ("SYNPITDMLLSGCLGEPP", (1, 3, 13), 1.345),
    },
}
COLORS = {
    "rec_surf": (0.925, 0.933, 0.945),
    "v6_parent": (0.38, 0.44, 0.51),
    "v6_ungated": (0.714, 0.263, 0.259),
    "v6_w1_only": (0.059, 0.302, 0.573),
    "v6_perm_directed": (0.078, 0.490, 0.416),
    "v6_outline": tuple(v / 255 for v in (0x94, 0xA3, 0xB8)),
}
ARM_SUFFIX = {"ungated": "ungated", "w1_only": "w1", "perm_directed": "arm5"}
REC = "parent and chain A"
THUMBS = ("pymol_fig1a_thumb_backbone", "pymol_fig1a_thumb_boltz2")
CLIP_EXTENSION_A = 100.0
SURFACE_IGNORE_FLAG = 25


def setup():
    cmd.reinitialize()
    cmd.bg_color("white")
    for name, value in {
        "ray_opaque_background": 0,
        "orthoscopic": 1,
        "antialias": 2,
        "ray_trace_mode": 1,
        "ray_trace_gain": 0.04,
        "ambient": 0.45,
        "direct": 0.55,
        "spec_reflect": 0.08,
        "spec_power": 80,
        "ambient_occlusion_mode": 1,
        "ambient_occlusion_scale": 10,
        "ambient_occlusion_smooth": 12,
        "surface_quality": 2,
        "surface_carve_selection": "",
        "surface_carve_cutoff": 0,
        "surface_clear_selection": "",
        "surface_clear_cutoff": 0,
        "cartoon_smooth_loops": 1,
        "valence": 0,
        "ray_trace_fog": 0,
        "ray_shadows": 0,
        "two_sided_lighting": 1,
        "depth_cue": 0,
    }.items():
        cmd.set(name, value)
    for name, rgb in COLORS.items():
        cmd.set_color(name, rgb)
    cmd.set("ray_trace_color", "v6_outline")


def peptide(obj):
    return f"({obj} and chain B)"


def load_case(target, residue_data, archived):
    spec = CASES[target]
    parent_seq = spec["parent"]
    report = {}
    snapshots = {}
    for arm in ("parent", *residue_data):
        path = INPUT / target / f"{arm}.cif"
        cmd.load(str(path), arm, quiet=1)
        atoms = cmd.count_atoms(arm)
        if not cmd.count_atoms("all") or not atoms or not cmd.count_atoms(f"{arm} and chain A"):
            raise ValueError(f"Empty receptor or model in {path}")
        selection = peptide(arm)
        n_term = f"{selection} and resi 1 and name N"
        c_term = f"{selection} and resi {len(parent_seq)} and name C"
        if [cmd.count_atoms(s) for s in (n_term, c_term)] != [1, 1]:
            raise ValueError(f"Ambiguous peptide termini in {path}")
        sequence = "".join(cmd.get_fastastr(selection).splitlines()[1:])
        expected, mutants, expected_cn = residue_data.get(arm, (parent_seq, (), None))
        actual_mutants = tuple(i for i, (p, d) in enumerate(zip(parent_seq, sequence), 1) if p != d)
        length = cmd.get_distance(n_term, c_term)
        if sequence != expected or actual_mutants != mutants:
            raise ValueError(f"Unexpected Chain B sequence or mutations in {path}: {sequence}")
        if expected_cn and abs(length - expected_cn) > 0.00055:
            raise ValueError(f"Unexpected terminal C–N geometry in {path}: {length:.5f} Å")

        cmd.remove(f"{arm} and hydro")
        snapshots[arm] = cmd.get_coords(arm).copy()
        cmd.bond(n_term, c_term, order=1)
        model = cmd.get_model(selection)
        termini = {(1, "N"), (len(parent_seq), "C")}
        closure_present = any(
            {(int(model.atom[i].resi), model.atom[i].name) for i in bond.index} == termini
            for bond in model.bond
        )
        if not closure_present:
            raise ValueError(f"Missing terminal amide bond in {path}")
        cmd.disable(arm)
        report[arm] = {
            "cif": str(path.resolve()), "chain_B_sequence": sequence, "loaded_atoms": atoms,
            "mutation_positions": list(mutants), "terminal_C_N_A": round(length, 5),
            "terminal_bond_present": closure_present,
            "archived_registered_rmsd_A": archived.get(arm, {}).get("registered_rmsd_A"),
        }
    cmd.enable("parent")
    # Calculate a closed receptor surface from chain A alone. The peptide stays
    # visible and registered without contributing triangles to the receptor mesh.
    cmd.flag(SURFACE_IGNORE_FLAG, peptide("parent"), "set")
    return report, snapshots


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def prepare_camera(arms, size):
    """Set a pocket-facing rotation and give every chosen conformation one framing."""
    cmd.viewport(*size)
    receptor = cmd.get_coords(REC)
    parent = cmd.get_coords(peptide("parent"))
    design = [cmd.get_coords(peptide(arm)) for arm in arms]
    sets = [np.concatenate((receptor, parent, coords)) for coords in design]
    all_coords = np.concatenate((receptor, parent, *design))
    front = unit(parent.mean(axis=0) - receptor.mean(axis=0))
    axis = np.eye(3)[np.argmin(np.abs(front))]
    right = unit(np.cross(axis, front))
    up = np.cross(front, right)
    base = np.stack((right, up, front))
    projections = [coords @ base[:2].T for coords in sets]
    aspect = np.array((size[0] / size[1], 1.0))

    # Rotate within the image plane without altering which face points at the camera.
    # An efficient frame gives the most compact panel enough room in the shared crop.
    def frame_efficiency(angle):
        sin, cos = np.sin(angle), np.cos(angle)
        roll = np.array(((cos, -sin), (sin, cos)))
        boxes = [coords @ roll.T for coords in projections]
        union = np.concatenate(boxes)
        max_extent = max((np.ptp(union, axis=0) + 4.0) / aspect)
        efficiency = min(np.prod(np.ptp(box, axis=0) + 4.0) for box in boxes)
        return efficiency / max_extent**2, roll

    _, roll = max(
        (frame_efficiency(a) for a in np.linspace(-np.pi / 2, np.pi / 2, 181)),
        key=lambda item: item[0],
    )
    rotation = np.vstack((roll @ base[:2], front))
    view = list(cmd.get_view())
    view[:9] = rotation.ravel(order="F")
    cmd.set_view(view)

    # Center initially on the peptide union and the parent binding pocket.
    peptides = " or ".join(peptide(arm) for arm in ("parent", *arms))
    cmd.select("pocket_frame", f"({peptides}) or (({REC}) within 6 of ({peptides}))")
    cmd.zoom("pocket_frame", buffer=5.5, complete=1)
    view = list(cmd.get_view())
    # Include the full visible surface in the fit and keep ray clipping beyond all atoms.
    projected = all_coords @ rotation.T
    lower, upper = projected.min(axis=0), projected.max(axis=0)
    center = (upper + lower) / 2
    view[9:11] = (0.0, 0.0)
    view[12:15] = rotation.T @ center
    initial_extent = max((upper[:2] - lower[:2] + 4.0) / aspect) / 0.86
    view[11] = -initial_extent / (2 * np.tan(np.deg2rad(cmd.get_setting_float("field_of_view") / 2)))
    depth = (upper[2] - lower[2]) / 2 + 12
    view[15] = max(1.0, -view[11] - depth - CLIP_EXTENSION_A)
    view[16] = -view[11] + depth + CLIP_EXTENSION_A
    cmd.set_view(view)
    return cmd.get_view(), front.tolist()


def closure_tube(arm, color, radius, transparency):
    """Bridge PyMOL's two cartoon ends with a tangent-matched tube at the CA seam."""
    ca = cmd.get_model(f"{peptide(arm)} and name CA").atom
    xyz = np.array([a.coord for a in sorted(ca, key=lambda a: int(a.resi))])
    start, end = xyz[-1], xyz[0]
    start_tangent, end_tangent = (end - xyz[-2]) / 2, (xyz[1] - start) / 2
    cubic = 2 * (start - end) + start_tangent + end_tangent
    quadratic = 3 * (end - start) - 2 * start_tangent - end_tangent
    t = np.linspace(0, 1, 25)[:, None]
    centers = start + t * (start_tangent + t * (quadratic + t * cubic))
    tangents = unit(start_tangent + t * (2 * quadratic + 3 * t * cubic))
    angles = np.linspace(0, 2 * np.pi, 29)
    ref = np.eye(3)[np.argmin(np.max(np.abs(tangents), axis=0))]
    normal_a = unit(np.cross(tangents, ref))
    normal_b = np.cross(tangents, normal_a)
    normals = normal_a[:, None, :] * np.cos(angles)[None, :, None]
    normals += normal_b[:, None, :] * np.sin(angles)[None, :, None]
    vertices = centers[:, None, :] + radius * normals

    cgo = [COLOR, *COLORS[color]]
    for i in range(len(t) - 1):
        cgo.extend((BEGIN, TRIANGLE_STRIP))
        for j in range(len(angles)):
            for k in (i, i + 1):
                cgo.extend((NORMAL, *normals[k, j], VERTEX, *vertices[k, j]))
        cgo.append(END)
    seam = f"seam_{arm}"
    cmd.delete(seam)
    cmd.load_cgo(cgo, seam, zoom=0)
    cmd.color(color, seam)
    cmd.set("cgo_transparency", transparency, seam)


def show_tube(arm, color, radius, transparency):
    selection = peptide(arm)
    cmd.enable(arm)
    cmd.cartoon("tube", selection)
    cmd.set("cartoon_loop_radius", radius, arm)
    cmd.set("cartoon_tube_radius", radius, arm)
    cmd.set("cartoon_color", color, selection)
    cmd.set("cartoon_transparency", transparency, selection)
    cmd.show("cartoon", selection)
    closure_tube(arm, color, radius, transparency)


def show_scene(arms, variants, scene, view):
    cmd.delete("seam_*")
    cmd.hide("everything", "all")
    for arm in arms:
        cmd.disable(arm)
    cmd.enable("parent")
    cmd.show("surface", REC)
    cmd.set("surface_color", "rec_surf", REC)
    cmd.set("transparency", 0.0, REC)
    cmd.hide("cartoon", REC)
    cmd.hide("ribbon", REC)
    if scene == "thumb_backbone":
        cmd.set("surface_color", "v6_perm_directed", f"({REC}) within 4.5 of {peptide('parent')}")
        show_tube("parent", "v6_w1_only", 0.42, 0)
    elif scene == "thumb_boltz2":
        show_tube("ungated", "v6_ungated", 0.38, 0.25)
        show_tube("w1_only", "v6_w1_only", 0.42, 0)
    elif scene != "receptor":
        arm = scene
        show_tube("parent", "v6_parent", 0.34, 0.15)
        show_tube(arm, f"v6_{arm}", 0.22, 0)
        selection = peptide(arm)
        cmd.color(f"v6_{arm}", selection)
        for element, color in (("N", "marine"), ("O", "firebrick"), ("S", "tv_yellow")):
            cmd.color(color, f"{selection} and elem {element}")
        cmd.set("stick_radius", 0.15, arm)
        mutant_residues = "+".join(map(str, variants[arm][1]))
        cmd.set_bond("stick_radius", 0.21, f"{selection} and resi {mutant_residues}", selection)
        cmd.show("sticks", selection)
    cmd.set_view(view)


def png(path, size):
    cmd.png(str(path), width=size[0], height=size[1], dpi=DPI, ray=1, quiet=1)


def pixel_box(path):
    with Image.open(path) as im:
        box = im.getchannel("A").getbbox()
        if box is None:
            raise ValueError(f"No visible pixels in {path}")
        return box


def fit_visible_pixels(arms, variants, scenes, size, view, tmp, target_span=0.89):
    """Refine the shared view using alpha boundaries of every rendered panel."""
    small = tuple(n // 4 for n in size)
    cmd.viewport(*small)
    tmp_png = tmp / "framing.png"
    for _ in range(3):
        boxes = []
        for scene in scenes:
            show_scene(arms, variants, scene, view)
            png(tmp_png, small)
            boxes.append(pixel_box(tmp_png))
        width, height = small
        left = min(box[0] for box in boxes)
        top = min(box[1] for box in boxes)
        right = max(box[2] for box in boxes)
        bottom = max(box[3] for box in boxes)
        span = max((right - left) / width, (bottom - top) / height)
        dx = (left + right - width) / 2
        dy = (height - top - bottom) / 2
        if abs(span - target_span) < 0.004 and max(abs(dx), abs(dy)) <= 1.5:
            break
        view = list(view)
        old_distance = -view[11]
        distance = old_distance * span / target_span
        world_per_px = 2 * old_distance * np.tan(np.deg2rad(cmd.get_setting_float("field_of_view") / 2)) / height
        rotation = np.array(view[:9]).reshape(3, 3, order="F")
        view[12:15] = np.array(view[12:15]) + rotation.T @ ([dx * world_per_px, dy * world_per_px, 0])
        view[11] = -distance
        view[15] = max(1.0, view[15] + distance - old_distance)
        view[16] += distance - old_distance
    cmd.viewport(*size)
    cmd.set_view(view)
    return cmd.get_view()


def panel_qc(path, size, minimum_margin=0.03):
    with Image.open(path) as im:
        mode = im.mode
        width, height = im.size
        dpi = im.info.get("dpi", (0, 0))
        alpha = np.asarray(im.getchannel("A"))
        left, top, right, bottom = im.getchannel("A").getbbox()
        corners = alpha[np.ix_([0, height - 1], [0, width - 1])].ravel()
        margins = [left / width, top / height, (width - right) / width, (height - bottom) / height]
        bbox_coverage = (right - left) * (bottom - top) / (width * height)
        checks = {
            "dimensions": im.size == size,
            "600_dpi": all(abs(value - DPI) < 0.02 for value in dpi),
            "transparent_RGBA_corners": mode == "RGBA" and not corners.any(),
            "required_margin_each_side": min(margins) >= minimum_margin,
            "55_to_90_percent_alpha_bounding_box_area": 0.55 <= bbox_coverage <= 0.90,
        }
        return {
            "mode": mode, "size_px": [width, height], "dpi": list(dpi),
            "corner_alpha": corners.tolist(), "alpha_bbox_px": [left, top, right, bottom],
            "margins_left_top_right_bottom": margins, "minimum_required_margin": minimum_margin,
            "alpha_bbox_area_fraction": bbox_coverage,
            "nonzero_alpha_area_fraction": np.count_nonzero(alpha) / alpha.size,
            "checks": checks, "pass": all(checks.values()),
        }


def clipping_qc(view):
    """Measure the clearance between receptor atom centers and both clip planes."""
    rotation = np.array(view[:9]).reshape(3, 3, order="F")
    depths = -((cmd.get_coords(REC) - np.array(view[12:15])) @ rotation[2] + view[11])
    near_gap = float(depths.min() - view[15])
    far_gap = float(view[16] - depths.max())
    return {
        "planes_A": list(view[15:17]),
        "near_clearance_to_receptor_atom_centers_A": near_gap,
        "far_clearance_to_receptor_atom_centers_A": far_gap,
        "pass": min(near_gap, far_gap) >= 95.0,
    }


def surface_qc(reference):
    transparency = set()
    cmd.iterate(REC, "transparency.add(s.transparency)", space={"transparency": transparency})
    ribbons = cmd.count_atoms(f"({REC}) and (rep cartoon or rep ribbon)")
    ignored_receptor_atoms = cmd.count_atoms(f"({REC}) and flag {SURFACE_IGNORE_FLAG}")
    parent_peptide = peptide("parent")
    included_peptide_atoms = cmd.count_atoms(f"{parent_peptide} and not flag {SURFACE_IGNORE_FLAG}")
    carve = cmd.get("surface_carve_selection", "parent")
    clear = cmd.get("surface_clear_selection", "parent")
    with Image.open(reference) as im:
        rgba = np.array(im, dtype=np.int16)
        interior = im.getchannel("A").point(lambda value: 255 if value >= 128 else 0)
    ImageDraw.floodfill(interior, (0, 0), 128)
    red, green, blue, alpha = np.moveaxis(rgba, 2, 0)
    fringe = (alpha >= 128) & (
        (green - np.maximum(red, blue) > 12) | (np.minimum(red, blue) - green > 12)
    )
    fringe_pixels = int(np.count_nonzero(fringe))
    return {
        "receptor_cartoon_or_ribbon_atoms": ribbons,
        "receptor_transparency": sorted(transparency),
        "ignored_receptor_atoms": ignored_receptor_atoms,
        "peptide_atoms_contributing_to_receptor_surface": included_peptide_atoms,
        "carve_selection": carve,
        "clear_selection": clear,
        "green_or_magenta_fringe_pixels_in_receptor_only_render": fringe_pixels,
        "enclosed_subthreshold_alpha_pixels_in_receptor_projection": interior.histogram()[0],
        "pass": (
            ribbons == 0 and transparency == {0.0} and not carve and not clear
            and ignored_receptor_atoms == 0 and included_peptide_atoms == 0
            and fringe_pixels == 0
        ),
    }


def receptor_iou(reference, paths, peptide_paths):
    """Compare visible receptor grays, with an independent mask for peptide occlusion."""
    with Image.open(reference) as im:
        footprint = np.asarray(im.getchannel("A")) >= 128
    masks = []
    occlusions = []
    for path, peptide_path in zip(paths, peptide_paths):
        with Image.open(path) as im:
            rgba = np.array(im, dtype=np.int16)
        with Image.open(peptide_path) as im:
            occlusions.append(np.asarray(im.getchannel("A").filter(ImageFilter.MaxFilter(9))) > 0)
        colors = rgba[:, :, :3]
        chroma = colors.max(axis=2) - colors.min(axis=2)
        masks.append(footprint & (rgba[:, :, 3] >= 128) & (chroma <= 43))
    output = []
    for i, j in combinations(range(len(paths)), 2):
        intersection = masks[i] & masks[j]
        union = masks[i] | masks[j]
        shared_visible = ~(occlusions[i] | occlusions[j])
        score = np.count_nonzero(intersection & shared_visible) / np.count_nonzero(union & shared_visible)
        output.append({
            "panels": [paths[i].name, paths[j].name],
            "iou": score,
            "including_peptide_occlusion_iou": np.count_nonzero(intersection) / np.count_nonzero(union),
            "receptor_footprint_excluded_by_peptide_projection": (
                np.count_nonzero(footprint & ~shared_visible) / np.count_nonzero(footprint)
            ),
            "pass": score >= 0.95,
        })
    return output


def render_peptide_mask(path, size):
    cmd.hide("everything", REC)
    png(path, size)


def contact_sheet(rows, output, scale):
    cell_w, cell_h = (round(660 * scale), round(600 * scale))
    gap = max(1, round(24 * scale))
    sheet = Image.new("RGB", (3 * cell_w + 4 * gap, 3 * cell_h + 4 * gap), "white")
    for row, paths in enumerate(rows):
        core = [p for p in paths if p.stem not in THUMBS]
        thumbs = [p for p in paths if p.stem in THUMBS]
        panels = [(p, gap + col * (cell_w + gap), cell_w) for col, p in enumerate(core)]
        if thumbs:
            thumb_width = (cell_w - gap) // 2
            thumb_start = gap + len(core) * (cell_w + gap)
            panels.extend(
                (p, thumb_start + col * (thumb_width + gap), thumb_width)
                for col, p in enumerate(thumbs)
            )
        for path, left, width in panels:
            with Image.open(path) as im:
                im = im.convert("RGBA")
                im.thumbnail((width, cell_h), getattr(Image, "Resampling", Image).LANCZOS)
                pos = (left + (width - im.width) // 2,
                       gap + row * (cell_h + gap) + (cell_h - im.height) // 2)
                sheet.paste(im, pos, im)
    sheet.save(output / "QC_contact_sheet.png", dpi=(300, 300))


def run(out, draft, targets):
    out.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((INPUT / "triplet_metadata.json").read_text())
    archived = {
        item["target"]: {m["arm"]: m for m in item["models"]} for item in metadata["targets"]
    }
    report = {
        "pymol_version": cmd.get_version()[0],
        "source": str(INPUT.resolve()),
        "pixel_conventions": {
            "content_area": "Area of the bounding box of alpha > 0 divided by the full image area.",
            "gray_mask": (
                "Rendered panel pixels with alpha >= 128 and RGB max-minus-min <= 43 within the "
                "matched receptor-only alpha >= 128 footprint. For camera QA, pairwise IoU uses "
                "only pixels outside both peptide-only projections (alpha > 0, dilated by 4 px). "
                "The unadjusted IoU is also recorded."
            ),
            "views": (
                "Exact PyMOL get_view arrays are compared within each set of core panels and "
                "within the thumbnail pair. The square thumbnails use the same rotation as Fig. 1c."
            ),
        },
        "targets": {}, "panels": {},
    }
    core_size = tuple(n // 2 for n in CORE_SIZE) if draft else CORE_SIZE
    thumb_size = tuple(n // 2 for n in THUMB_SIZE) if draft else THUMB_SIZE
    all_paths = {}
    with tempfile.TemporaryDirectory(prefix="pymol_qc_", dir=out) as work:
        tmp = Path(work)
        for target in targets:
            spec = CASES[target]
            variants = {arm: value for arm, value in spec.items() if arm in ARM_SUFFIX}
            arms = tuple(variants)
            print(f"{target}: loading {len(arms) + 1} registered structures", flush=True)
            setup()
            inputs, snapshots = load_case(target, variants, archived[target])
            target_record = {"inputs": inputs, "core_views": {}}
            report["targets"][target] = target_record
            view, front = prepare_camera(arms, core_size)
            target_record["pocket_facing_camera_axis"] = front
            # Leave room for at least 4% on each side at full size.
            span = 0.913 if target == "MCL1" else 0.89
            view = fit_visible_pixels(arms, variants, arms, core_size, view, tmp, target_span=span)
            target_record["core_clipping"] = clipping_qc(view)
            paths = []
            peptide_paths = []
            for arm in arms:
                stem = f"pymol_{spec['figure']}_{target.lower()}_{ARM_SUFFIX[arm]}"
                path = out / f"{stem}.png"
                show_scene(arms, variants, arm, view)
                target_record["core_views"][stem] = cmd.get_view()
                png(path, core_size)
                if not draft:
                    cmd.save(str(path.with_suffix(".pse")), quiet=1)
                paths.append(path)
                report["panels"][path.name] = panel_qc(path, core_size, 0.04 if target == "MCL1" else 0.03)
                print(f"{path.name}: {report['panels'][path.name]['checks']}", flush=True)
                peptide_path = tmp / f"{stem}_peptides.png"
                render_peptide_mask(peptide_path, core_size)
                peptide_paths.append(peptide_path)
            all_paths[target] = paths

            reference = tmp / f"{target}_receptor.png"
            show_scene(arms, variants, "receptor", view)
            png(reference, core_size)
            target_record["receptor_surface"] = surface_qc(reference)
            target_record["receptor_gray_pixel_IoU"] = receptor_iou(reference, paths, peptide_paths)
            target_record["identical_core_view"] = all(v == view for v in target_record["core_views"].values())
            print(f"{target}: IoU {target_record['receptor_gray_pixel_IoU']}", flush=True)

            if target == "MCL1":
                thumb_scenes = ("thumb_backbone", "thumb_boltz2")
                # Start wider for the square aspect ratio to avoid clipping even in framing previews.
                thumb_initial = list(view)
                extra_distance = -view[11] * (core_size[0] / core_size[1] - 1)
                thumb_initial[11] -= extra_distance
                thumb_initial[15] += extra_distance
                thumb_initial[16] += extra_distance
                thumb_view = fit_visible_pixels(arms, variants, thumb_scenes, thumb_size, thumb_initial, tmp)
                target_record["thumbnail_views"] = {}
                target_record["thumbnail_clipping"] = clipping_qc(thumb_view)
                for scene, stem in zip(thumb_scenes, THUMBS):
                    path = out / f"{stem}.png"
                    show_scene(arms, variants, scene, thumb_view)
                    target_record["thumbnail_views"][stem] = cmd.get_view()
                    png(path, thumb_size)
                    if not draft:
                        cmd.save(str(path.with_suffix(".pse")), quiet=1)
                    report["panels"][path.name] = panel_qc(path, thumb_size)
                    print(f"{path.name}: {report['panels'][path.name]['checks']}", flush=True)
                target_record["identical_thumbnail_view"] = all(
                    v == thumb_view for v in target_record["thumbnail_views"].values()
                )
                target_record["matching_core_and_thumbnail_rotation"] = thumb_view[:9] == view[:9]
            target_record["unaltered_coordinates"] = all(
                np.array_equal(before, cmd.get_coords(arm)) for arm, before in snapshots.items()
            )
    if set(targets) == set(CASES):
        rows = [
            [*all_paths["MCL1"], *(out / f"{stem}.png" for stem in THUMBS)],
            all_paths["GABARAP"],
            all_paths["MDM2"],
        ]
        report["contact_sheet_rows"] = [[p.name for p in row] for row in rows]
        contact_sheet(rows, out, 0.7 if draft else 1)
    expected_count = sum(len(all_paths[target]) for target in targets) + (2 if "MCL1" in targets else 0)
    report["pass"] = (
        len(report["panels"]) == expected_count
        and all(p["pass"] for p in report["panels"].values())
        and all(
            item["identical_core_view"]
            and item["core_clipping"]["pass"]
            and item["receptor_surface"]["pass"]
            and item.get("identical_thumbnail_view", True)
            and item.get("matching_core_and_thumbnail_rotation", True)
            and item.get("thumbnail_clipping", {"pass": True})["pass"]
            and item["unaltered_coordinates"]
            and all(record["pass"] for record in item["receptor_gray_pixel_IoU"])
            for item in report["targets"].values()
        )
    )
    (out / "QC_report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report["pass"]


def main():
    global INPUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--draft", action="store_true", help="Render at half size without saving scenes")
    parser.add_argument("--target", choices=CASES, action="append")
    args = parser.parse_args()
    INPUT = args.input.resolve()
    pymol.pymol_argv = ["pymol", "-cq"]
    pymol.finish_launching()
    passed = False
    try:
        passed = run(args.output.resolve(), args.draft, args.target or list(CASES))
    except Exception:
        traceback.print_exc()
    finally:
        cmd.quit(code=int(not passed))


if __name__ == "__main__":
    main()
