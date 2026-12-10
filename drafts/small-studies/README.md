# Frontal alpha asymmetry (draft material, unpublished)

The frontal alpha asymmetry page was taken off the site because the measure's psychological and
clinical claims have not held up well. Its material is kept here for a future Statistics page,
"Small studies and inflated effects" (`statistics/small-studies`, listed as planned in
`src/data/structure.ts`), where asymmetry can serve as a case study.

- `asymmetry.mdx`: the former page (it was at `src/content/topics/analysis/asymmetry.mdx`).
- `refs.ts`: the 16 references used only by that page, verified against Crossref. Move them back
  into `src/data/references.ts` when they are cited again.
- The demos still live in `src/components/demos/spectral/` so that they keep compiling:
  `ASClassicGroups.tsx` (simulated small studies: significance filter and effect inflation, the
  part most relevant to the future page), `ASRealData.tsx` (real-data asymmetry scores and their
  reliability), `ASReferenceDemo.tsx` (how the reference changes the score; could also serve the
  planned Re-referencing page) and their code generator `code/asymmetry.ts`.

The page's COBIDAS MEEG and band-edge updates (December 2026) are already applied in the draft.
