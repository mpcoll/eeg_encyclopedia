"""3D renders of the fsaverage head model, source spaces and coregistration, for the source pages.

Writes WebP images to public/images/source/:

  align_head_model.webp   mne.viz.plot_alignment: scalp, outer skull, inner skull, the 30 ERP CORE
                          electrodes at template 10-05 positions (colin27_1005) and the fiducials (left, front, top).
  align_source_space.webp plot_alignment: inner skull with an oct6 surface source space on the white
                          surface, and with a 10-mm volume source space.
  src_spacing_3d.webp     The left hemisphere's white surface with the sources of oct4, oct5, ico4,
                          oct6 and ico5, and the 10-mm and 5-mm volume grids inside the inner skull.
  bem_slices_3views.webp  mne.viz.plot_bem: one coronal, one axial and one sagittal slice.
  bem_mesh_3d.webp        The three BEM surfaces from mne.make_bem_model at ico=3, 4 and 5, with one
                          quadrant cut away and the mesh edges drawn (pyvista).
  coreg_check.webp        plot_alignment of the 64 EEGBCI electrodes on fsaverage with trans='fsaverage'
                          and with that transform moved 15 mm back and rotated 8 degrees.

Run, from the repository root, under a virtual X server (the 3D backend needs one even off screen):

  QT_QPA_PLATFORM=xcb xvfb-run -a -s "-screen 0 1600x1200x24" python data/scripts/make_source_3d_figures.py [names]

where [names] optionally picks some of: head src spacing slices bemmesh coreg.

Needs MNE >= 1.13, pyvista, pyvistaqt, a Qt binding (PySide6 or PyQt5), vtk, nibabel, matplotlib and
Pillow (with WebP); on a bare Linux machine Qt also needs libEGL, libGL and the xcb libraries
(apt: libegl1 libgl1 libxkbcommon-x11-0 libxcb-cursor0 ...) and xvfb.

Derived from fsaverage (FreeSurfer, Fischl et al., 1999): see public/data/LICENSE-FreeSurfer.txt.
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mne  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_source_model_data import MONTAGES  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
IMG = ROOT / "public" / "images" / "source"
COND3 = (0.3, 0.006, 0.3)
SIZE = (900, 900)
DEBUG = False
mne.set_log_level("error")


def fsaverage():
    fs_dir = Path(mne.datasets.fetch_fsaverage(verbose=False))
    return fs_dir, fs_dir.parent


def eeg_info(chans):
    info = mne.create_info(chans, 1000.0, "eeg")
    info.set_montage(mne.channels.make_standard_montage("colin27_1005"))  # "standard_1005" before MNE 1.13
    return info


SCALP, SKULL, BRAIN = "#f0b98d", "#e8d44d", "#d9534f"  # plot_bem's light orange, yellow and red


def recolor(fig, by_opacity):
    """Give the surfaces that plot_alignment drew with these opacities other colours."""
    for actor in fig.plotter.actors.values():
        if DEBUG: print(type(actor).__name__, getattr(getattr(actor, "prop", None), "opacity", None), getattr(getattr(actor, "mapper", None), "dataset", None).n_points if getattr(getattr(actor, "mapper", None), "dataset", None) is not None else None)
        prop = getattr(actor, "prop", None)
        if prop is None:
            continue
        for op, col in by_opacity.items():
            if abs(prop.opacity - op) < 1e-3:
                prop.color = col


def new_fig(size=SIZE):
    return mne.viz.create_3d_figure(size=size, bgcolor="white", show=False)


def shot(fig, azimuth, elevation, distance, focalpoint=(0.0, 0.0, 0.0), roll=None, parallel=False, camera=None):
    """Set the camera, render and return the pixels as a PIL image."""
    mne.viz.set_3d_view(fig, azimuth=azimuth, elevation=elevation, distance=distance,
                        focalpoint=focalpoint, roll=roll)
    if camera is not None:  # explicit (eye, focal point, view-up), in metres
        fig.plotter.camera_position = camera
    if parallel:
        fig.plotter.enable_parallel_projection()
        fig.plotter.camera.parallel_scale = distance * 0.27
    fig.plotter.render()
    if hasattr(fig, "_process_events"):
        fig._process_events()
    return Image.fromarray(fig.plotter.screenshot())


def trim(img, pad=12, thresh=250):
    """Crop the white margin of a render."""
    a = np.asarray(img.convert("RGB"))
    mask = (a < thresh).any(axis=2)
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return img
    x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad, a.shape[1])
    y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad, a.shape[0])
    return img.crop((x0, y0, x1, y1))


def save_webp(img, name, width=None, quality=85):
    if not isinstance(img, Image.Image):
        b = io.BytesIO()
        img.savefig(b, format="png", facecolor="white", dpi=img.dpi, bbox_inches="tight", pad_inches=0.06)
        img = Image.open(io.BytesIO(b.getvalue()))
    img = img.convert("RGB")
    if width and img.width > width:
        img = img.resize((width, round(img.height * width / img.width)), Image.LANCZOS)
    IMG.mkdir(parents=True, exist_ok=True)
    img.save(IMG / name, "WEBP", quality=quality, method=6)
    print(name, img.size, (IMG / name).stat().st_size, "bytes", flush=True)


def pad_to(img, ratio):
    """Pad an image with white, centred, to the height/width ratio given (so titles line up)."""
    w, h = img.size
    W, H = (w, round(w * ratio)) if h / w < ratio else (round(h / ratio), h)
    out = Image.new("RGB", (W, H), "white")
    out.paste(img.convert("RGB"), ((W - w) // 2, (H - h) // 2))
    return out


def panels(images, titles, ncols, width_in, title_size=13, sub=None, height_ratio=None):
    """Lay out PIL images in a grid with a title (and optional subtitle) above each."""
    nrows = int(np.ceil(len(images) / ncols))
    ratios = [im.height / im.width for im in images]
    r = height_ratio or max(ratios)
    images = [pad_to(im, r) for im in images]
    fig, axes = plt.subplots(nrows, ncols, figsize=(width_in, width_in / ncols * r * nrows * 1.12 + 0.1),
                             dpi=150, squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for i, (im, t) in enumerate(zip(images, titles)):
        ax = axes.ravel()[i]
        ax.imshow(np.asarray(im))
        label = t if sub is None else f"{t}\n{sub[i]}"
        ax.set_title(label, fontsize=title_size, color="#222", linespacing=1.3)
    fig.subplots_adjust(left=0.005, right=0.995, top=0.9 if nrows == 1 else 0.94, bottom=0.01,
                        wspace=0.03, hspace=0.12)
    return fig


def mean_edge_mm(src):
    edges = []
    for s in src:
        tris = s["use_tris"]
        e = np.unique(np.sort(np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [0, 2]]]), axis=1), axis=0)
        edges.append(np.linalg.norm(s["rr"][e[:, 0]] - s["rr"][e[:, 1]], axis=1))
    return float(np.concatenate(edges).mean() * 1000)


# ---------------------------------------------------------------------------------------------
def part_head():
    _, sd = fsaverage()
    info = eeg_info(MONTAGES["erpcore"])
    views = [("Left", 180, 90), ("Front", 90, 90), ("Top", 90, 0)]
    imgs = []
    for _, az, el in views:
        fig = new_fig()
        mne.viz.plot_alignment(info, trans="fsaverage", subject="fsaverage", subjects_dir=sd,
                               surfaces=dict(head=0.2, outer_skull=0.3, inner_skull=0.75),
                               eeg=dict(original=1.0), dig="fiducials", mri_fiducials=True,
                               coord_frame="mri", fig=fig, sensor_scales=dict(eeg=0.0065),
                               sensor_colors=dict(eeg="#2b4c9b"))
        recolor(fig, {0.2: SCALP, 0.3: SKULL, 0.75: BRAIN})
        imgs.append(trim(shot(fig, az, el, 0.62)))
        mne.viz.close_all_3d_figures()
    fig = panels(imgs, [v[0] for v in views], 3, 12)
    save_webp(fig, "align_head_model.webp", width=1500)
    plt.close(fig)


PT = "#e3007d"  # source points


def add_points(fig, rr, size=5.0, color=PT, opacity=1.0):
    """Draw source positions (metres, MRI coordinates) as screen-sized dots on a plot_alignment figure.

    plot_alignment(src=...) draws the same positions as small fixed-size spheres; dots of a fixed pixel
    size keep the densities comparable from panel to panel.
    """
    fig.plotter.add_points(np.asarray(rr), color=color, point_size=size, render_points_as_spheres=True,
                           opacity=opacity)


def vol_layer(vol, z=0.03):
    """The used points of a volume source space in the horizontal grid layer nearest to height z."""
    rr = vol[0]["rr"][vol[0]["vertno"]]
    zs = np.unique(np.round(rr[:, 2], 5))
    z0 = zs[np.argmin(np.abs(zs - z))]
    return rr[np.abs(rr[:, 2] - z0) < 1e-4], z0


def part_src():
    fs_dir, sd = fsaverage()
    bem = fs_dir / "bem" / "fsaverage-5120-5120-5120-bem-sol.fif"
    surf = mne.setup_source_space("fsaverage", "oct6", subjects_dir=sd, add_dist=False)
    vol = mne.setup_volume_source_space("fsaverage", pos=10.0, bem=bem, subjects_dir=sd)
    imgs = []
    # left: inner skull and both white surfaces with the oct6 sources
    fig = new_fig()
    mne.viz.plot_alignment(subject="fsaverage", subjects_dir=sd, surfaces=dict(inner_skull=0.2, white=1.0),
                           coord_frame="mri", fig=fig)
    recolor(fig, {0.2: BRAIN})
    add_points(fig, np.vstack([s["rr"][s["vertno"]] for s in surf]), size=5.0)
    imgs.append(trim(shot(fig, 150, 70, 0.42)))
    mne.viz.close_all_3d_figures()
    # right: inner skull with every point of the 10-mm grid
    fig = new_fig()
    mne.viz.plot_alignment(subject="fsaverage", subjects_dir=sd, surfaces=dict(inner_skull=0.2),
                           coord_frame="mri", fig=fig)
    recolor(fig, {0.2: BRAIN})
    rr = vol[0]["rr"][vol[0]["vertno"]]
    left = rr[:, 0] <= 0.0005  # the left half, so the cut face shows the grid
    add_points(fig, rr[left], size=5.5)
    imgs.append(trim(shot(fig, 0, 90, 0.42, camera=[(0.30, 0.22, 0.20), (0.0, -0.018, 0.015), (0, 0, 1)])))
    mne.viz.close_all_3d_figures()
    n_surf = sum(int(s["nuse"]) for s in surf)
    titles = [f"Surface, oct6: {n_surf:,} sources on the white surface",
              f"Volume, 10 mm: {int(vol[0]['nuse']):,} points (left half shown)"]
    fig = panels(imgs, titles, 2, 11, title_size=12)
    save_webp(fig, "align_source_space.webp", width=1400)
    plt.close(fig)


def part_spacing():
    fs_dir, sd = fsaverage()
    bem = fs_dir / "bem" / "fsaverage-5120-5120-5120-bem-sol.fif"
    imgs, titles, subs = [], [], []
    for sp in ["oct4", "ico3", "oct5", "ico4", "oct6", "ico5"]:
        src = mne.setup_source_space("fsaverage", sp, subjects_dir=sd, add_dist=False)
        fig = new_fig()
        mne.viz.plot_alignment(subject="fsaverage", subjects_dir=sd, surfaces=dict(white=1.0),
                               coord_frame="mri", fig=fig)
        add_points(fig, src[0]["rr"][src[0]["vertno"]], size=8.0)
        imgs.append(trim(shot(fig, 180, 90, 0.36, focalpoint=(-0.03, -0.018, 0.015))))
        mne.viz.close_all_3d_figures()
        titles.append(sp + (" (MNE default)" if sp == "oct6" else ""))
        subs.append(f"{int(src[0]['nuse']):,} per hemisphere, {mean_edge_mm(src):.1f} mm")
    for pos in (10.0, 5.0):
        vol = mne.setup_volume_source_space("fsaverage", pos=pos, bem=bem, subjects_dir=sd)
        layer, z0 = vol_layer(vol)
        fig = new_fig()
        mne.viz.plot_alignment(subject="fsaverage", subjects_dir=sd, surfaces=dict(inner_skull=0.25),
                               coord_frame="mri", fig=fig)
        recolor(fig, {0.25: BRAIN})
        add_points(fig, layer, size=8.0)
        imgs.append(trim(shot(fig, 180, 40, 0.42, focalpoint=(0.0, -0.018, 0.012))))
        mne.viz.close_all_3d_figures()
        titles.append(f"volume, {int(pos)} mm")
        subs.append(f"{int(vol[0]['nuse']):,} in all; one layer (z = {z0 * 1000:.0f} mm) shown")
        print(f"vol{int(pos)} layer z={z0:.4f}, {len(layer)} points", flush=True)
    fig = panels(imgs, titles, 4, 14, title_size=12, sub=subs)
    save_webp(fig, "src_spacing_3d.webp", width=1600, quality=78)
    plt.close(fig)


def part_slices():
    _, sd = fsaverage()
    imgs = []
    for ori, sl in [("coronal", [128]), ("axial", [140]), ("sagittal", [100])]:
        fig = mne.viz.plot_bem("fsaverage", subjects_dir=sd, orientation=ori, slices=sl,
                               brain_surfaces="white", show=False, show_indices=False)
        fig.set_size_inches(5, 5)
        fig.set_dpi(110)
        b = io.BytesIO()
        fig.savefig(b, format="png", facecolor=fig.get_facecolor(), dpi=110)
        plt.close(fig)
        imgs.append(Image.open(io.BytesIO(b.getvalue())).convert("RGB"))
    w = sum(im.width for im in imgs)
    h = max(im.height for im in imgs)
    out = Image.new("RGB", (w, h), "black")
    x = 0
    for im in imgs:
        out.paste(im, (x, (h - im.height) // 2))
        x += im.width
    save_webp(out, "bem_slices_3views.webp", width=1400)


def part_bemmesh():
    import pyvista as pv

    _, sd = fsaverage()
    colors = {"head": "#e8c9a8", "outer_skull": "#f2f0e6", "inner_skull": "#d65c5c"}
    imgs, titles = [], []
    for ico in (3, 4, 5):
        model = mne.make_bem_model("fsaverage", ico=ico, conductivity=COND3, subjects_dir=sd)
        pl = pv.Plotter(off_screen=True, window_size=SIZE)
        pl.set_background("white")
        ntri = None
        for s in model:
            name = {mne.io.constants.FIFF.FIFFV_BEM_SURF_ID_HEAD: "head",
                    mne.io.constants.FIFF.FIFFV_BEM_SURF_ID_SKULL: "outer_skull",
                    mne.io.constants.FIFF.FIFFV_BEM_SURF_ID_BRAIN: "inner_skull"}[s["id"]]
            faces = np.hstack([np.full((len(s["tris"]), 1), 3), s["tris"]]).ravel()
            mesh = pv.PolyData(s["rr"] * 1000, faces)
            # cut away the front-left-upper quadrant so the nested surfaces show
            cut = mesh.clip_box((-200, 0, 0, 200, 15, 200), invert=True)
            pl.add_mesh(cut, color=colors[name], show_edges=True, edge_color="#333333",
                        line_width=0.6 if ico < 5 else 0.3, smooth_shading=False)
            ntri = len(s["tris"])
        pl.camera_position = [(-330, 330, 200), (0, -10, 10), (0, 0, 1)]
        pl.camera.zoom(1.25)
        imgs.append(trim(Image.fromarray(pl.screenshot())))
        pl.close()
        titles.append(f"ico={ico}: {ntri:,} triangles per surface" + (" (default)" if ico == 4 else ""))
    fig = panels(imgs, titles, 3, 13, title_size=12)
    save_webp(fig, "bem_mesh_3d.webp", width=1500, quality=78)
    plt.close(fig)


def part_coreg():
    _, sd = fsaverage()
    info = eeg_info(MONTAGES["64"])
    good = mne.read_trans(Path(sd) / "fsaverage" / "bem" / "fsaverage-trans.fif")
    rot = mne.transforms.rotation(x=np.deg2rad(8))  # 8 degrees about the left-right axis, nose up
    shift = mne.transforms.translation(y=-0.015)  # 15 mm backward
    bad = mne.transforms.Transform("head", "mri", good["trans"] @ shift @ rot)
    imgs = []
    for tr in (good, bad):
        fig = new_fig()
        mne.viz.plot_alignment(info, trans=tr, subject="fsaverage", subjects_dir=sd,
                               surfaces=dict(head=0.9), eeg=dict(original=1.0), dig="fiducials",
                               mri_fiducials=True, coord_frame="mri", fig=fig, sensor_scales=dict(eeg=0.006),
                               sensor_colors=dict(eeg="#2b4c9b"))
        imgs.append(trim(shot(fig, 180, 90, 0.66, focalpoint=(0.0, -0.01, 0.0))))
        mne.viz.close_all_3d_figures()
    fig = panels(imgs, ["trans='fsaverage'", "Shifted 15 mm back, rotated 8°"], 2, 10)
    save_webp(fig, "coreg_check.webp", width=1300)
    plt.close(fig)


if __name__ == "__main__":
    mne.viz.set_3d_backend("pyvistaqt")
    names = sys.argv[1:] or ["head", "src", "spacing", "slices", "bemmesh", "coreg"]
    for n in names:
        globals()[f"part_{n}"]()
