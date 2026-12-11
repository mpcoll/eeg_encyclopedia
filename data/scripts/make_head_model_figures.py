"""Head-model and leadfield figures for the head-models and source-space pages (fsaverage).

Writes WebP images to public/images/source/:

  sphere_vs_bem.webp     The four-shell sphere that mne.make_sphere_model fits to the 30 ERP CORE electrodes,
                         next to the three-layer BEM: plot_alignment from the front, and one coronal MRI
                         slice through the sphere's centre with the BEM contours and the sphere's circles.
  fem_mesh.webp          An illustration of a finite element mesh: the volume inside fsaverage's three BEM
                         surfaces filled with tetrahedra by TetGen (constrained to the surfaces) and coloured
                         by compartment, cut open. MNE computes no FEM leadfields; this is the mesh type only.
  leadfield_columns.webp What a leadfield holds for one source: the scalp maps of the fixed (normal)
                         column and of the three free-orientation columns (x, y, z), for a source on a gyral
                         crown and one on a sulcal wall (ico4 source space, 64 electrodes, 3-layer BEM).
  orientations_3d.webp   Fixed, loose and free orientations drawn as arrows at the sources of a patch of
                         the white surface (pyvista).
  sensitivity_maps.webp  mne.sensitivity_map (EEG, fixed and free) on the left hemisphere.
  leadfield_rank.webp    Singular values (divided by the square root of the number of sources) of the
                         average-referenced, fixed-orientation leadfield: 64 electrodes with oct4, ico4,
                         oct6 and ico5, and oct6 with 19, 32 and 64 electrodes.

Run, from the repository root, under a virtual X server:

  QT_QPA_PLATFORM=xcb xvfb-run -a -s "-screen 0 1600x1200x24" python data/scripts/make_head_model_figures.py [names]

where [names] optionally picks some of: sphere fem lfcols orient sensmap rank.

Needs what make_source_3d_figures.py needs (MNE >= 1.13, pyvista, pyvistaqt, a Qt binding, vtk, nibabel,
matplotlib, Pillow) and, for the FEM illustration, the tetgen Python package (pip install tetgen).

Derived from fsaverage (FreeSurfer, Fischl et al., 1999): see public/data/LICENSE-FreeSurfer.txt.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mne  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_source_3d_figures import (BRAIN, COND3, SCALP, SIZE, SKULL, eeg_info, fsaverage,  # noqa: E402
                                    new_fig, pad_to, panels, recolor, save_webp, shot, trim)
from make_source_model_data import MONTAGES  # noqa: E402

mne.set_log_level("error")
CSF = "#7fb8e6"


def bem_surfaces(ico=4):
    """The three BEM surfaces (head, outer skull, inner skull) in MRI coordinates, metres."""
    _, sd = fsaverage()
    model = mne.make_bem_model("fsaverage", ico=ico, conductivity=COND3, subjects_dir=sd)
    ids = {mne.io.constants.FIFF.FIFFV_BEM_SURF_ID_HEAD: "head",
           mne.io.constants.FIFF.FIFFV_BEM_SURF_ID_SKULL: "outer_skull",
           mne.io.constants.FIFF.FIFFV_BEM_SURF_ID_BRAIN: "inner_skull"}
    return {ids[s["id"]]: (s["rr"], s["tris"]) for s in model}


# ---------------------------------------------------------------------------------------------
def part_sphere():
    import nibabel as nib
    from matplotlib.patches import Circle

    fs_dir, sd = fsaverage()
    info = eeg_info(MONTAGES["erpcore"])
    sph = mne.make_sphere_model("auto", "auto", info)
    trans = mne.read_trans(fs_dir / "bem" / "fsaverage-trans.fif")
    c_mri = mne.transforms.apply_trans(trans, sph["r0"])  # sphere centre, MRI coordinates (m)
    radii = [lay["rad"] for lay in sph["layers"]]
    print("sphere r0 (head, mm):", np.round(sph["r0"] * 1000, 1), "radii (mm):", np.round(np.array(radii) * 1000, 1),
          "sigma:", [lay["sigma"] for lay in sph["layers"]], flush=True)

    imgs = []
    fig = new_fig()
    mne.viz.plot_alignment(info, trans="fsaverage", subject="fsaverage", subjects_dir=sd,
                           surfaces=dict(head=0.2, outer_skull=0.3, inner_skull=0.75), eeg=dict(original=1.0),
                           coord_frame="mri", fig=fig, sensor_scales=dict(eeg=0.0065),
                           sensor_colors=dict(eeg="#2b4c9b"))
    recolor(fig, {0.2: SCALP, 0.3: SKULL, 0.75: BRAIN})
    imgs.append(trim(shot(fig, 90, 90, 0.62)))
    mne.viz.close_all_3d_figures()

    fig = new_fig()
    mne.viz.plot_alignment(info, trans="fsaverage", subject="fsaverage", subjects_dir=sd, bem=sph,
                           surfaces=dict(head=0.2, outer_skull=0.3, inner_skull=0.75), eeg=dict(original=1.0),
                           coord_frame="mri", fig=fig, sensor_scales=dict(eeg=0.0065),
                           sensor_colors=dict(eeg="#2b4c9b"))
    recolor(fig, {0.2: SCALP, 0.3: SKULL, 0.75: BRAIN})
    import pyvista as pv
    rr, tris = bem_surfaces(4)["head"]  # the real scalp, for comparison
    faces = np.hstack([np.full((len(tris), 1), 3), tris]).ravel()
    fig.plotter.add_mesh(pv.PolyData(rr, faces), color="#9a9a9a", opacity=0.12)
    imgs.append(trim(shot(fig, 90, 90, 0.62)))
    mne.viz.close_all_3d_figures()

    # coronal slice through the sphere's centre: BEM contours (solid) and sphere circles (dashed)
    t1 = nib.load(str(fs_dir / "mri" / "T1.mgz"))
    data = np.asarray(t1.dataobj, dtype=float)
    tkr = t1.header.get_vox2ras_tkr()
    vox = np.linalg.solve(tkr, np.r_[c_mri * 1000, 1.0])
    # a conformed volume: each voxel axis maps to one of x, y, z (with a sign)
    axis_of = {r: int(np.argmax(np.abs(tkr[r, :3]))) for r in range(3)}  # RAS row -> voxel axis
    ya, xa, za = axis_of[1], axis_of[0], axis_of[2]
    idx = int(round(vox[ya]))
    y0 = tkr[1, ya] * idx + tkr[1, 3]
    sl = np.moveaxis(np.take(data, idx, axis=ya), [sorted([xa, za]).index(za), sorted([xa, za]).index(xa)], [0, 1])
    xs = tkr[0, xa] * np.arange(data.shape[xa]) + tkr[0, 3]
    zs = tkr[2, za] * np.arange(data.shape[za]) + tkr[2, 3]
    if xs[0] > xs[-1]:
        sl, xs = sl[:, ::-1], xs[::-1]
    if zs[0] > zs[-1]:
        sl, zs = sl[::-1, :], zs[::-1]
    f, ax = plt.subplots(figsize=(5.2, 5.2), dpi=150)
    ax.imshow(sl, cmap="gray", origin="lower", extent=[xs[0], xs[-1], zs[0], zs[-1]], aspect="equal")
    surfs = bem_surfaces(5)
    for name, col in [("head", SCALP), ("outer_skull", SKULL), ("inner_skull", BRAIN)]:
        rr, tris = surfs[name]
        ax.tricontour(rr[:, 0] * 1000, rr[:, 2] * 1000, tris, rr[:, 1] * 1000, levels=[y0], colors=[col],
                      linewidths=1.6, linestyles="solid")
    for rad, col in zip(radii, [BRAIN, CSF, SKULL, SCALP]):
        ax.add_patch(Circle((c_mri[0] * 1000, c_mri[2] * 1000), rad * 1000, fill=False, ls=(0, (4, 2.5)),
                            lw=1.6, ec=col))
    ax.set_xlim(-108, 108)  # the participant's left on the left (seen from behind)
    ax.set_ylim(c_mri[2] * 1000 - 125, c_mri[2] * 1000 + 105)
    ax.text(-104, c_mri[2] * 1000 + 98, "L", color="white", fontsize=11, va="top")
    ax.text(104, c_mri[2] * 1000 + 98, "R", color="white", fontsize=11, va="top", ha="right")
    ax.axis("off")
    print("coronal slice y =", round(y0, 1), "mm (MRI); sphere centre", np.round(c_mri * 1000, 1), flush=True)
    import io
    b = io.BytesIO()
    f.savefig(b, format="png", dpi=150, bbox_inches="tight", pad_inches=0, facecolor="black")
    plt.close(f)
    imgs.append(Image.open(b).convert("RGB"))
    fig = panels(imgs, ["Three-layer BEM", "Four-shell sphere", "Coronal slice: BEM (solid), sphere (dashed)"],
                 3, 14, title_size=12)
    save_webp(fig, "sphere_vs_bem.webp", width=1500)
    plt.close(fig)


def part_fem():
    import pyvista as pv
    import tetgen

    surfs = bem_surfaces(3)  # 1,280 triangles per surface, so the tetrahedra stay visible
    rr_all, tris_all, off = [], [], 0
    for name in ("head", "outer_skull", "inner_skull"):
        rr, tris = surfs[name]
        rr_all.append(rr * 1000)
        tris_all.append(tris + off)
        off += len(rr)
    v = np.vstack(rr_all)
    f = np.vstack(tris_all)
    tg = tetgen.TetGen(v, f)
    # p: piecewise linear complex (the three surfaces are kept as internal boundaries), q: quality,
    # a: maximum volume (mm^3)
    nodes, elems = tg.tetrahedralize(switches="pq1.4a400")[:2]
    grid = tg.grid
    print("tetrahedra:", grid.n_cells, "nodes:", grid.n_points, flush=True)
    # label each tetrahedron by the compartment that contains its centroid
    cent = pv.PolyData(grid.cell_centers().points)
    def inside(name):
        rr, tris = surfs[name]
        faces = np.hstack([np.full((len(tris), 1), 3), tris]).ravel()
        surf = pv.PolyData(rr * 1000, faces)
        sel = cent.select_enclosed_points(surf, check_surface=False, tolerance=1e-6)
        return sel["SelectedPoints"].astype(bool)
    in_brain, in_skull = inside("inner_skull"), inside("outer_skull")
    label = np.where(in_brain, 0, np.where(in_skull, 1, 2))
    grid.cell_data["tissue"] = label
    print("per compartment:", np.bincount(label), flush=True)
    # cut away the front-left-upper quadrant, keeping whole tetrahedra (crinkle)
    c = grid.cell_centers().points
    keep = ~((c[:, 1] > 15) & (c[:, 0] < 0) & (c[:, 2] > 0))
    shown = grid.extract_cells(np.nonzero(keep)[0])
    pl = pv.Plotter(off_screen=True, window_size=(1100, 1000))
    pl.set_background("white")
    cols = [BRAIN, SKULL, SCALP]
    for t in (0, 1, 2):
        part = shown.extract_cells(np.nonzero(shown.cell_data["tissue"] == t)[0])
        if part.n_cells:
            pl.add_mesh(part, color=cols[t], show_edges=True, edge_color="#333333", line_width=0.5)
    pl.camera_position = [(-330, 330, 200), (0, -10, 10), (0, 0, 1)]
    pl.camera.zoom(1.25)
    img = trim(Image.fromarray(pl.screenshot()))
    pl.close()
    counts = np.bincount(label)
    f2, ax = plt.subplots(figsize=(7, 6.6), dpi=150)
    ax.imshow(np.asarray(img))
    ax.axis("off")
    from matplotlib.patches import Patch
    names = ["brain", "skull", "scalp"]
    ax.legend(handles=[Patch(fc=cols[i], ec="#333", label=f"{names[i]}: {counts[i]:,} tetrahedra") for i in range(3)],
              loc="lower right", fontsize=10, frameon=False)
    save_webp(f2, "fem_mesh.webp", width=1000)
    plt.close(f2)


def forward_ico4():
    """Free-orientation EEG forward model: fsaverage ico4, 64 EEGBCI electrodes, 3-layer BEM."""
    fs_dir, sd = fsaverage()
    bem = fs_dir / "bem" / "fsaverage-5120-5120-5120-bem-sol.fif"
    info = eeg_info(MONTAGES["64"])
    src = mne.setup_source_space("fsaverage", "ico4", subjects_dir=sd, add_dist=False)
    fwd = mne.make_forward_solution(info, trans="fsaverage", src=src, bem=bem, eeg=True, meg=False, mindist=0.0)
    return info, fwd


def pick_sources(fwd, info):
    """A gyral-crown source (normal within 25 degrees of radial) and a sulcal-wall source (within 10 degrees
    of tangential) at the same distance from the nearest electrode, in the left central region."""
    s = fwd["src"][0]
    rr, nn = s["rr"][s["vertno"]], s["nn"][s["vertno"]]
    centre = np.array([0.0, -0.01, 0.0])  # roughly the centre of the brain, MRI coordinates (m)
    radial = rr - centre
    radial /= np.linalg.norm(radial, axis=1, keepdims=True)
    cos = np.abs(np.sum(nn * radial, axis=1))
    trans = mne.read_trans(fsaverage()[0] / "bem" / "fsaverage-trans.fif")
    elec = mne.transforms.apply_trans(trans, np.array([ch["loc"][:3] for ch in info["chs"]]))
    d_el = np.min(np.linalg.norm(rr[:, None] - elec[None], axis=2), axis=1)
    target = np.array([-0.04, -0.015, 0.065])  # left central region, under C3
    near = np.linalg.norm(rr - target, axis=1) < 0.025
    crowns = np.flatnonzero(near & (cos > np.cos(np.deg2rad(25))))
    i_crown = crowns[np.argmin(d_el[crowns])]
    walls = np.flatnonzero(near & (cos < np.sin(np.deg2rad(10))))
    i_wall = walls[np.argmin(np.abs(d_el[walls] - d_el[i_crown]) + 0.2 * np.linalg.norm(rr[walls] - rr[i_crown], axis=1))]
    for nm, i in (("crown", i_crown), ("wall", i_wall)):
        print(nm, "vertex", s["vertno"][i], "pos (mm)", np.round(rr[i] * 1000, 1), "angle to radial",
              round(float(np.degrees(np.arccos(cos[i]))), 1), "nearest electrode (mm)", round(d_el[i] * 1000, 1),
              flush=True)
    return [i_crown, i_wall], rr, nn


def part_lfcols():
    import pyvista as pv

    info, fwd = forward_ico4()
    picks, rr, nn = pick_sources(fwd, info)
    G = fwd["sol"]["data"] * 1e-3  # µV per nA·m, free orientation: columns x, y, z per source (head frame)
    G = G - G.mean(axis=0)  # average reference
    trans = mne.read_trans(fsaverage()[0] / "bem" / "fsaverage-trans.fif")
    head_to_mri = trans["trans"][:3, :3]
    _, sd = fsaverage()
    # location insets: left white surface with the source and its normal
    white = mne.read_surface(Path(sd) / "fsaverage" / "surf" / "lh.white")
    faces = np.hstack([np.full((len(white[1]), 1), 3), white[1]]).ravel()
    cortex = pv.PolyData(white[0], faces)
    insets = []
    offsets = [(-160, -30, 70), (-130, -60, 110)]  # camera position relative to the source (mm)
    for i, off in zip(picks, offsets):
        pl = pv.Plotter(off_screen=True, window_size=(700, 600))
        pl.set_background("white")
        pl.add_mesh(cortex, color="#b5b5b5", smooth_shading=True)
        p = rr[i] * 1000
        pl.add_mesh(pv.Sphere(radius=3.0, center=p), color="#e3007d")
        pl.add_mesh(pv.Arrow(start=p, direction=nn[i], scale=22, tip_length=0.3, shaft_radius=0.05, tip_radius=0.12),
                    color="#111111")
        pl.camera_position = [tuple(p + np.array(off)), tuple(p), (0, 0, 1)]
        pl.camera.zoom(1.6)
        insets.append(trim(Image.fromarray(pl.screenshot())))
        pl.close()
    import matplotlib.gridspec as gridspec
    f = plt.figure(figsize=(13, 5.6), dpi=150)
    gs = gridspec.GridSpec(2, 6, figure=f, width_ratios=[1.35, 1, 0.12, 1, 1, 1], wspace=0.08, hspace=0.25)
    rows = ["Gyral crown", "Sulcal wall"]
    for r, i in enumerate(picks):
        cols = G[:, 3 * i:3 * i + 3]  # x, y, z in head coordinates
        n_head = head_to_mri.T @ nn[i]  # the normal (MRI frame) in head coordinates
        g_fixed = cols @ n_head
        maps = [g_fixed, cols[:, 0], cols[:, 1], cols[:, 2]]
        vmax = np.max(np.abs(np.concatenate(maps)))
        ax = f.add_subplot(gs[r, 0])
        ax.imshow(np.asarray(insets[r]))
        ax.axis("off")
        ax.set_title(rows[r], fontsize=12)
        titles = ["Fixed: normal", "Free: x (left–right)", "Free: y (back–front)", "Free: z (down–up)"]
        for c, (m, t) in enumerate(zip(maps, titles)):
            ax = f.add_subplot(gs[r, [1, 3, 4, 5][c]])
            im, _ = mne.viz.plot_topomap(m, info, axes=ax, show=False, cmap="RdBu_r", vlim=(-vmax, vmax),
                                         contours=0, sensors=True, extrapolate="head")
            ax.set_title(f"{t}\npeak {np.max(np.abs(m)):.2f}", fontsize=10.5)
        cax = f.add_axes([0.915, 0.56 - r * 0.46, 0.008, 0.3])
        cb = f.colorbar(im, cax=cax)
        cb.set_label("µV per nA·m", fontsize=9)
        cb.ax.tick_params(labelsize=8)
    f.subplots_adjust(left=0.01, right=0.9, top=0.9, bottom=0.03)
    save_webp(f, "leadfield_columns.webp", width=1500)
    plt.close(f)


def part_orient():
    import pyvista as pv

    fs_dir, sd = fsaverage()
    src = mne.setup_source_space("fsaverage", "ico4", subjects_dir=sd, add_dist=False)
    s = src[0]
    rr_all = s["rr"] * 1000
    centre = np.array([-38.0, -18.0, 62.0])  # left central region (MRI coordinates, mm)
    # the white surface within 22 mm of the centre
    keep_v = np.linalg.norm(rr_all - centre, axis=1) < 22
    tris = s["tris"][keep_v[s["tris"]].all(axis=1)]
    faces = np.hstack([np.full((len(tris), 1), 3), tris]).ravel()
    patch = pv.PolyData(rr_all, faces).clean()
    used = s["vertno"][np.linalg.norm(rr_all[s["vertno"]] - centre, axis=1) < 18]
    pos, nrm = rr_all[used], s["nn"][used]
    # two tangential unit vectors per source
    ref = np.where(np.abs(nrm[:, [2]]) < 0.9, np.array([[0, 0, 1.0]]), np.array([[1.0, 0, 0]]))
    t1 = np.cross(nrm, ref)
    t1 /= np.linalg.norm(t1, axis=1, keepdims=True)
    t2 = np.cross(nrm, t1)
    L = 5.0  # arrow length for a component of unit standard deviation (mm)
    print("orientation patch:", len(used), "sources", flush=True)

    def arrows(pl, starts, dirs, length, color):
        cloud = pv.PolyData(starts)
        cloud["v"] = dirs * length
        pl.add_mesh(cloud.glyph(orient="v", scale="v", factor=1.0,
                                geom=pv.Arrow(tip_length=0.35, tip_radius=0.14, shaft_radius=0.05)), color=color)

    imgs = []
    loose_len = np.sqrt(0.2)  # loose=0.2 is a variance ratio: tangential SD = sqrt(0.2) of the normal SD
    for mode in ("fixed", "loose", "free"):
        pl = pv.Plotter(off_screen=True, window_size=(900, 800))
        pl.set_background("white")
        pl.add_mesh(patch, color="#c4c4c4", smooth_shading=True)
        pl.add_points(pos, color="#e3007d", point_size=9, render_points_as_spheres=True)
        if mode in ("fixed", "loose"):
            arrows(pl, pos, nrm, L, "#111111")
        if mode == "loose":
            arrows(pl, pos, t1, L * loose_len, "#e07b00")
            arrows(pl, pos, t2, L * loose_len, "#e07b00")
        if mode == "free":
            for k, col in enumerate(["#d62728", "#2ca02c", "#1f77b4"]):
                d = np.zeros_like(pos)
                d[:, k] = 1.0
                arrows(pl, pos, d, L, col)
        pl.camera_position = [tuple(centre + np.array([-110.0, -45.0, 85.0])), tuple(centre), (0, 0, 1)]
        pl.camera.zoom(1.5)
        imgs.append(trim(Image.fromarray(pl.screenshot())))
        pl.close()
    titles = ["Fixed: 1 column per source", "Loose (loose=0.2): 3 columns, tangential prior SD 0.45",
              "Free: 3 columns (x, y, z), equal"]
    fig = panels(imgs, titles, 3, 14, title_size=11.5)
    save_webp(fig, "orientations_3d.webp", width=1500)
    plt.close(fig)


def part_sensmap():
    _, sd = fsaverage()
    info, fwd = forward_ico4()
    fwd = mne.convert_forward_solution(fwd, surf_ori=True)
    imgs, titles = [], []
    maps = {mode: mne.sensitivity_map(fwd, ch_type="eeg", mode=mode) for mode in ("fixed", "free")}
    for mode in maps:
        print(mode, "sensitivity: 5th/50th/95th percentiles", np.round(np.percentile(maps[mode].data, [5, 50, 95]), 2),
              flush=True)
    for view in ("lateral", "medial"):
        for mode, title in (("fixed", "Fixed orientation (normal to the cortex)"),
                            ("free", "Free orientation (all three directions)")):
            brain = maps[mode].plot(subject="fsaverage", subjects_dir=sd, hemi="lh", views=view,
                                    size=(1000, 760), background="white", time_viewer=False, show_traces=False,
                                    colorbar=False, clim=dict(kind="value", lims=[0.0, 0.5, 1.0]),
                                    colormap="magma", smoothing_steps=10, cortex="low_contrast")
            imgs.append(trim(Image.fromarray(brain.screenshot())))
            brain.close()
            titles.append(f"{title}, {view}" if view == "lateral" else f"{view}")
    fig = panels(imgs, titles, 2, 14, title_size=12)
    cax = fig.add_axes([0.35, 0.07, 0.3, 0.022])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0, 1), cmap="magma"), cax=cax,
                      orientation="horizontal")
    cb.set_label("sensitivity relative to the most sensitive source", fontsize=10)
    fig.subplots_adjust(bottom=0.13)
    save_webp(fig, "sensitivity_maps.webp", width=1500)
    plt.close(fig)


def part_rank():
    """Singular values of the average-referenced, fixed-orientation leadfield (µV per nA·m)."""
    fs_dir, sd = fsaverage()
    bem = fs_dir / "bem" / "fsaverage-5120-5120-5120-bem-sol.fif"

    def spectrum(chans, spacing):
        info = eeg_info(chans)
        src = mne.setup_source_space("fsaverage", spacing, subjects_dir=sd, add_dist=False)
        fwd = mne.make_forward_solution(info, trans="fsaverage", src=src, bem=bem, eeg=True, meg=False,
                                        mindist=0.0)
        fwd = mne.convert_forward_solution(fwd, surf_ori=True, force_fixed=True)
        G = fwd["sol"]["data"] * 1e-3
        G = G - G.mean(axis=0)
        sv = np.linalg.svd(G, compute_uv=False)
        energy = np.cumsum(sv ** 2) / np.sum(sv ** 2)
        out = dict(n_src=G.shape[1], sv=sv / np.sqrt(G.shape[1]), rank=int(np.linalg.matrix_rank(G)),
                   d99=int(np.searchsorted(energy, 0.99) + 1), d999=int(np.searchsorted(energy, 0.999) + 1))
        print(len(chans), spacing, "N", out["n_src"], "rank", out["rank"], "99%", out["d99"], "99.9%", out["d999"],
              "last/first", f"{sv[-1] / sv[0]:.1e}", flush=True)
        return out

    spacings = [("oct4", "#9ecae1"), ("ico4", "#4292c6"), ("oct6", "#08519c"), ("ico5", "#e3007d")]
    by_spacing = {sp: spectrum(MONTAGES["64"], sp) for sp, _ in spacings}
    by_chans = {m: spectrum(MONTAGES[m], "oct6") for m in ("19", "32", "64")}

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    f, axes = plt.subplots(1, 2, figsize=(12, 4.4), dpi=150, gridspec_kw=dict(width_ratios=[1.25, 1]))
    ax = axes[0]
    for sp, col in spacings:
        d = by_spacing[sp]
        k = np.arange(1, len(d["sv"]) + 1)
        ax.semilogy(k, d["sv"], marker="o", ms=3, lw=1.3 if sp != "ico5" else 1.0, color=col,
                    label=f"{sp}: N = {d['n_src']:,}, rank {d['rank']}", zorder=3 if sp == "ico5" else 2,
                    ls="-" if sp != "ico5" else "--")
    ref = by_spacing["oct6"]
    for key, lab in (("d99", "99%"), ("d999", "99.9%")):
        ax.axvline(ref[key], color="#777", lw=0.9, ls=":")
        ax.text(ref[key] + 0.6, ref["sv"][0] * 0.8, f"{lab} of the energy\nin {ref[key]} dimensions",
                fontsize=8.5, color="#444", va="top")
    ax.annotate("64th value: numerical zero\n(average reference: rank 63)",
                xy=(64, ref["sv"][63]), xytext=(45.5, ref["sv"][63] * 30), fontsize=8.5, color="#444",
                arrowprops=dict(arrowstyle="->", color="#777", lw=0.8))
    ax.set_xlabel("Singular value number")
    ax.set_ylabel("Singular value / √N  (µV per nA·m)")
    ax.set_title("64 electrodes, four source spacings", fontsize=11)
    ax.set_xlim(0, 66)
    ax.legend(fontsize=8.5, frameon=False, loc="lower left")
    ax = axes[1]
    for (m, col) in zip(("19", "32", "64"), ("#fd8d3c", "#d94801", "#08519c")):
        d = by_chans[m]
        k = np.arange(1, len(d["sv"]) + 1)
        ax.semilogy(k, d["sv"], "o-", ms=3, lw=1.3, color=col, label=f"{m} electrodes: rank {d['rank']}")
    ax.set_xlabel("Singular value number")
    ax.set_title("oct6 (N = 8,196), three montages", fontsize=11)
    ax.set_xlim(0, 66)
    ax.set_ylim(axes[0].get_ylim())
    ax.legend(fontsize=8.5, frameon=False, loc="lower left")
    f.tight_layout()
    save_webp(f, "leadfield_rank.webp", width=1500)
    plt.close(f)


if __name__ == "__main__":
    mne.viz.set_3d_backend("pyvistaqt")
    names = sys.argv[1:] or ["sphere", "fem", "lfcols", "orient", "sensmap", "rank"]
    for n in names:
        globals()[f"part_{n}"]()
