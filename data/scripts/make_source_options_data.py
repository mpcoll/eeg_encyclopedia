"""Source-space and BEM options on fsaverage, for the source-space and head-models pages.

Parts (run all, or name some):  python data/scripts/make_source_options_data.py [spacing] [bemres] [figures] [table]

  spacing  public/data/src_spacing.{json,bin}
           Left-hemisphere ico-5 white and inflated surfaces (10242 vertices, 20480 triangles) for
           display, and the source points that setup_source_space picks for oct4, ico3, oct5,
           ico4, oct6 and ico5 (white and inflated positions). Int16, 0.1 mm units.
  bemres   public/data/src_bem_res.json
           EEG leadfields (64 EEGBCI electrodes, average reference, 1284 ico-3 sources, fixed
           orientation) from 3-layer BEMs meshed at ico-3 (1280 triangles per surface) and ico-4
           (5120, the mesh MNE ships): per source the relative difference measure (RDM), the
           magnitude ratio and the distance to the inner skull. Also records the error MNE raises
           when an EEG forward model is asked of a single-layer BEM.
  figures  public/images/source/bem_slices.webp, bem_src_spacing.webp, bem_mesh_res.webp
           mne.viz.plot_bem on the fsaverage T1 (BEM contours, white surface, source points), and
           the three BEM surfaces cut by one coronal plane at ico-3, ico-4 and ico-5.
  table    prints the spacing table of the source-space page (counts, spacing, area per source,
           leadfield size, timings); ico5 and the 5-mm volume take a few minutes.

Derived from fsaverage (FreeSurfer, Fischl et al., 1999): see public/data/LICENSE-FreeSurfer.txt.
Needs MNE >= 1.13, nibabel, matplotlib and Pillow (with WebP).
"""
from __future__ import annotations

import io
import json
import sys
import time
from pathlib import Path

import mne
import numpy as np

from make_source_model_data import MONTAGES, UNIT

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "public" / "data"
IMG = ROOT / "public" / "images" / "source"
SPACINGS = ["oct4", "ico3", "oct5", "ico4", "oct6", "ico5"]
COND3 = (0.3, 0.006, 0.3)
Q = 1e4  # metres -> 0.1 mm


def fsaverage():
    fs_dir = Path(mne.datasets.fetch_fsaverage(verbose=False))
    return fs_dir, fs_dir.parent


def eeg_info():
    chans = MONTAGES["64"]
    info = mne.create_info(chans, 1000.0, "eeg")
    info.set_montage(mne.channels.make_standard_montage("colin27_1005"))
    return info


def tri_area(rr, tris):
    a = rr[tris[:, 1]] - rr[tris[:, 0]]
    b = rr[tris[:, 2]] - rr[tris[:, 0]]
    return 0.5 * np.linalg.norm(np.cross(a, b), axis=1).sum()


# ---------------------------------------------------------------------------------------------
def part_spacing():
    fs_dir, subjects_dir = fsaverage()
    infl = mne.read_surface(fs_dir / "surf" / "lh.inflated")[0] / 1000.0
    sulc = mne.surface.read_curvature(fs_dir / "surf" / "lh.sulc", binary=False)
    src5 = mne.setup_source_space("fsaverage", spacing="ico5", subjects_dir=subjects_dir,
                                  add_dist=False, verbose=False)[0]
    vno = src5["vertno"]
    remap = -np.ones(src5["np"], int)
    remap[vno] = np.arange(len(vno))
    tris = remap[src5["use_tris"]]
    assert (tris >= 0).all() and len(vno) < 65536
    centre = src5["rr"][vno].mean(0)
    icentre = infl[vno].mean(0)
    blocks = []  # (name, array)
    blocks.append(("white", np.round((src5["rr"][vno] - centre) * Q).astype("<i2")))
    blocks.append(("inflated", np.round((infl[vno] - icentre) * Q).astype("<i2")))
    blocks.append(("tris", tris.astype("<u2")))
    spac = []
    for sp in SPACINGS:
        s = mne.setup_source_space("fsaverage", spacing=sp, subjects_dir=subjects_dir,
                                   add_dist=False, verbose=False)[0]
        v = s["vertno"]
        blocks.append((f"{sp}_white", np.round((s["rr"][v] - centre) * Q).astype("<i2")))
        blocks.append((f"{sp}_inflated", np.round((infl[v] - icentre) * Q).astype("<i2")))
        spac.append({"name": sp, "n": int(len(v))})
    blocks.append(("sulc", np.clip(np.round(sulc[vno] * 10), -127, 127).astype("i1")))
    meta = {"source": "fsaverage (FreeSurfer, Fischl et al., 1999), left hemisphere; see LICENSE-FreeSurfer.txt",
            "units": "int16 positions in 0.1 mm, relative to centre (m); sulc int8 in 0.1 mm",
            "white_centre_m": centre.round(6).tolist(), "inflated_centre_m": icentre.round(6).tolist(),
            "nVertices": int(len(vno)), "nTris": int(len(tris)), "spacings": spac, "blocks": []}
    buf = io.BytesIO()
    for name, arr in blocks:
        while buf.tell() % 4:
            buf.write(b"\0")
        meta["blocks"].append({"name": name, "dtype": str(arr.dtype).lstrip("<|"), "offset": buf.tell(),
                               "length": int(arr.size)})
        buf.write(arr.tobytes())
    (OUT / "src_spacing.bin").write_bytes(buf.getvalue())
    (OUT / "src_spacing.json").write_text(json.dumps(meta, indent=1))
    print("src_spacing.bin", buf.tell(), "bytes;", spac)


# ---------------------------------------------------------------------------------------------
def fixed_avg_gain(fwd):
    f = mne.convert_forward_solution(fwd, surf_ori=True, force_fixed=True, use_cps=True, verbose=False)
    G = f["sol"]["data"] * UNIT
    return G - G.mean(0, keepdims=True)


def part_bemres():
    mne.set_log_level("WARNING")
    fs_dir, subjects_dir = fsaverage()
    info = eeg_info()
    src = mne.setup_source_space("fsaverage", spacing="ico3", subjects_dir=subjects_dir, add_dist=False)
    out = {"electrodes": "64 EEGBCI (colin27_1005 positions), average reference",
           "sources": "1284 ico-3 sources, orientation normal to the white surface",
           "conductivity": list(COND3)}
    gains, timing = {}, {}
    for ico in (3, 4):
        t0 = time.time()
        if ico == 4:
            sol = mne.read_bem_solution(fs_dir / "bem" / "fsaverage-5120-5120-5120-bem-sol.fif")
        else:
            model = mne.make_bem_model("fsaverage", ico=ico, conductivity=COND3, subjects_dir=subjects_dir)
            sol = mne.make_bem_solution(model)
        t1 = time.time()
        fwd = mne.make_forward_solution(info, trans="fsaverage", src=src, bem=sol, eeg=True, meg=False,
                                        mindist=0.0)
        assert fwd["nsource"] == 1284
        gains[ico] = fixed_avg_gain(fwd)
        timing[f"ico{ico}"] = {"solution_s": round(t1 - t0, 2), "forward_s": round(time.time() - t1, 2),
                               "n_tris": [int(s["ntri"]) for s in sol["surfs"]],
                               "matrix": list(sol["solution"].shape)}
        print("ico", ico, timing[f"ico{ico}"])
    a, b = gains[3], gains[4]
    na, nb = np.linalg.norm(a, axis=0), np.linalg.norm(b, axis=0)
    rdm = np.linalg.norm(a / na - b / nb, axis=0)
    mag = na / nb
    inner = mne.read_surface(fs_dir / "bem" / "inner_skull.surf")[0] / 1000.0
    rr = np.concatenate([s["rr"][s["vertno"]] for s in src])
    from scipy.spatial import cKDTree
    dist = cKDTree(inner).query(rr)[0]
    out.update({"timing": timing,
                "rdm": np.round(rdm, 4).tolist(), "mag": np.round(mag, 4).tolist(),
                "dist_mm": np.round(dist * 1000, 1).tolist(),
                "summary": {"rdm_median": float(np.median(rdm)), "rdm_p95": float(np.percentile(rdm, 95)),
                            "rdm_max": float(rdm.max()), "mag_median": float(np.median(mag)),
                            "mag_p5": float(np.percentile(mag, 5)), "mag_p95": float(np.percentile(mag, 95)),
                            "corr_rdm_dist": float(np.corrcoef(rdm, dist)[0, 1])}})
    # A single-layer BEM cannot be used for EEG: record MNE's message.
    sol1 = mne.make_bem_solution(mne.read_bem_surfaces(fs_dir / "bem" / "fsaverage-inner_skull-bem.fif"))
    try:
        mne.make_forward_solution(info, trans="fsaverage", src=src, bem=sol1, eeg=True, meg=False)
        out["one_layer_eeg_error"] = None
    except Exception as e:  # noqa: BLE001
        out["one_layer_eeg_error"] = f"{type(e).__name__}: {e}"
    print(json.dumps(out["summary"]), "\n1-layer:", out["one_layer_eeg_error"])
    (OUT / "src_bem_res.json").write_text(json.dumps(out, separators=(",", ":")))


# ---------------------------------------------------------------------------------------------
def save_webp(fig_or_img, name, width=None, quality=82):
    from PIL import Image
    if isinstance(fig_or_img, Image.Image):
        img = fig_or_img
    else:
        b = io.BytesIO()
        fig_or_img.savefig(b, format="png", facecolor=fig_or_img.get_facecolor(), dpi=fig_or_img.dpi)
        img = Image.open(io.BytesIO(b.getvalue())).convert("RGB")
    if width and img.width > width:
        img = img.resize((width, round(img.height * width / img.width)), Image.LANCZOS)
    IMG.mkdir(parents=True, exist_ok=True)
    img.save(IMG / name, "WEBP", quality=quality, method=6)
    print(name, img.size, (IMG / name).stat().st_size, "bytes")


def crop_axes(fig, ax, pad=0):
    """Render fig and return the pixels of one axes as a PIL image."""
    from PIL import Image
    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    img = Image.frombuffer("RGBA", (w, h), fig.canvas.buffer_rgba()).convert("RGB")
    bb = ax.get_window_extent()
    return img.crop((int(bb.x0) - pad, int(h - bb.y1) - pad, int(bb.x1) + pad, int(h - bb.y0) + pad))


def part_figures():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection, PathCollection
    from PIL import Image, ImageDraw, ImageFont
    import nibabel as nib

    fs_dir, subjects_dir = fsaverage()
    font = ImageFont.load_default(size=22)

    # (a) BEM contours on four coronal slices, white surface in addition.
    fig = mne.viz.plot_bem("fsaverage", subjects_dir=subjects_dir, orientation="coronal",
                           slices=[90, 115, 140, 165], brain_surfaces="white", show=False)
    fig.set_size_inches(12, 3.4)
    fig.set_dpi(110)
    save_webp(fig, "bem_slices.webp", width=1400)
    plt.close(fig)

    # (b) Source points of six source spaces in a 4-mm coronal slab (plot_bem shows, in each panel,
    # the sources nearer to that slice than to its neighbours: slices k-4, k, k+4 -> slab k +- 2).
    k = 118
    bem = fs_dir / "bem" / "fsaverage-5120-5120-5120-bem-sol.fif"
    panels = []
    for sp in ["oct4", "ico4", "oct6", "ico5", "vol10", "vol5"]:
        if sp.startswith("vol"):
            s = mne.setup_volume_source_space("fsaverage", pos=float(sp[3:]), bem=bem,
                                              subjects_dir=subjects_dir, verbose=False)
            label = f"volume {sp[3:]} mm  ({s[0]['nuse']:,} sources)"
        else:
            s = mne.setup_source_space("fsaverage", spacing=sp, subjects_dir=subjects_dir,
                                       add_dist=False, verbose=False)
            label = f"{sp}  ({sum(x['nuse'] for x in s):,} sources)"
        f = mne.viz.plot_bem("fsaverage", subjects_dir=subjects_dir, orientation="coronal",
                             slices=[k - 4, k, k + 4], brain_surfaces="white", src=s, show=False,
                             show_indices=False, show_orientation=False)
        f.set_size_inches(13, 4.6)
        f.set_dpi(100)
        ax = f.axes[1]
        for c in ax.collections:
            if isinstance(c, PathCollection):
                c.set_sizes([16])
        ax.set_xlim(28, 228)
        ax.set_ylim(70, 240)
        img = crop_axes(f, ax)
        plt.close(f)
        d = ImageDraw.Draw(img)
        d.text((10, 8), label, fill=(255, 255, 255), font=font, stroke_width=3, stroke_fill=(0, 0, 0))
        panels.append(img)
    w = max(p.width for p in panels)
    h = max(p.height for p in panels)
    grid = Image.new("RGB", (3 * w + 8, 2 * h + 4), (0, 0, 0))
    for i, p in enumerate(panels):
        grid.paste(p, ((i % 3) * (w + 4), (i // 3) * (h + 4)))
    save_webp(grid, "bem_src_spacing.webp", width=1400)

    # (c) The three BEM surfaces cut by one coronal plane, meshed at ico-3, ico-4 and ico-5.
    t1 = nib.load(fs_dir / "mri" / "T1.mgz")
    data = np.asarray(t1.dataobj)
    tkr = t1.header.get_vox2ras_tkr()
    y0 = -10.0
    kk = int(round(np.linalg.solve(tkr, [0, y0, 0, 1])[2]))
    # voxel (i, j, kk) -> tkr (x, y, z); rebuild the slice on a (x, z) grid
    xs = np.arange(-128, 128)
    zs = np.arange(-128, 128)
    X, Z = np.meshgrid(xs, zs)
    vox = np.linalg.solve(tkr, np.stack([X.ravel(), np.full(X.size, y0), Z.ravel(), np.ones(X.size)]))
    ii = np.clip(np.round(vox[0]).astype(int), 0, 255)
    jj = np.clip(np.round(vox[1]).astype(int), 0, 255)
    img = data[ii, jj, kk].reshape(X.shape)
    model5 = {n: mne.read_surface(fs_dir / "bem" / f"{n}.surf") for n in ("inner_skull", "outer_skull", "outer_skin")}
    models = {}
    for ico in (3, 4):
        m = mne.make_bem_model("fsaverage", ico=ico, conductivity=COND3, subjects_dir=subjects_dir, verbose=False)
        models[ico] = {n: (s["rr"] * 1000, s["tris"]) for n, s in zip(("outer_skin", "outer_skull", "inner_skull"), m)}
    models[5] = model5
    colours = {"inner_skull": "#ffcc33", "outer_skull": "#ff6655", "outer_skin": "#66ccee"}

    def cut(rr, tris, y):
        d = rr[:, 1] - y
        segs = []
        for t in tris:
            s = d[t]
            if (s > 0).all() or (s < 0).all():
                continue
            pts = []
            for a, b in ((0, 1), (1, 2), (2, 0)):
                if (s[a] > 0) != (s[b] > 0):
                    u = s[a] / (s[a] - s[b])
                    p = rr[t[a]] + u * (rr[t[b]] - rr[t[a]])
                    pts.append((p[0], p[2]))
            if len(pts) == 2:
                segs.append(pts)
        return segs

    fig, axs = plt.subplots(1, 3, figsize=(12, 4.3), dpi=110, facecolor="k")
    for ax, ico in zip(axs, (3, 4, 5)):
        ax.imshow(img, cmap="gray", origin="lower", extent=[-128.5, 127.5, -128.5, 127.5])
        for n, (rr, tris) in models[ico].items():
            ax.add_collection(LineCollection(cut(rr, tris, y0), colors=colours[n], linewidths=2.2))
        ax.set_xlim(-96, -36)
        ax.set_ylim(28, 88)
        ax.set_aspect("equal")
        ax.axis("off")
        ntri = len(models[ico]["inner_skull"][1])
        ax.set_title(f"ico{ico}: {ntri:,} triangles per surface", color="w", fontsize=13)
    fig.tight_layout()
    save_webp(fig, "bem_mesh_res.webp", width=1400)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------
def part_table():
    mne.set_log_level("error")
    fs_dir, subjects_dir = fsaverage()
    bem = fs_dir / "bem" / "fsaverage-5120-5120-5120-bem-sol.fif"
    info = eeg_info()
    rows, total_area = [], None
    for sp in SPACINGS + ["all"]:
        t0 = time.time()
        src = mne.setup_source_space("fsaverage", spacing=sp, subjects_dir=subjects_dir, add_dist=False)
        t_src = time.time() - t0
        n = [int(s["nuse"]) for s in src]
        if total_area is None:
            total_area = sum(tri_area(s["rr"], s["tris"]) for s in src)
        edges = []
        for s in src:
            tris = s["tris"] if sp == "all" else s["use_tris"]
            e = np.unique(np.sort(np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [0, 2]]]), axis=1), axis=0)
            edges.append(np.linalg.norm(s["rr"][e[:, 0]] - s["rr"][e[:, 1]], axis=1))
        ntot = sum(n)
        row = dict(spacing=sp, per_hemi=n, total=ntot, edge_mm=float(np.concatenate(edges).mean() * 1000),
                   area_mm2=float(total_area / ntot * 1e6), lf_free_mb=64 * ntot * 3 * 8 / 1e6, t_src=t_src)
        if sp != "all":
            t0 = time.time()
            fwd = mne.make_forward_solution(info, trans="fsaverage", src=src, bem=bem, eeg=True, meg=False, mindist=0.0)
            row["t_fwd"] = time.time() - t0
            row["fwd_shape"] = list(fwd["sol"]["data"].shape)
        rows.append(row)
        print(json.dumps(row, default=int), flush=True)
    for pos in (10.0, 7.0, 5.0):
        vol = mne.setup_volume_source_space("fsaverage", pos=pos, bem=bem, subjects_dir=subjects_dir)
        print(json.dumps(dict(spacing=f"vol{int(pos)}", total=int(vol[0]["nuse"]))), flush=True)
    print("total white-surface area (cm2):", total_area * 1e4)


if __name__ == "__main__":
    parts = sys.argv[1:] or ["spacing", "bemres", "figures", "table"]
    for p in parts:
        globals()[f"part_{p}"]()
