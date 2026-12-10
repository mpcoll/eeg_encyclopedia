# Contributing

## Running the site locally

Requires Node.js 22+.

```bash
npm install
npm run dev      # http://localhost:4321/eeg_encyclopedia/
npm run build    # static site in dist/
```

Pushing to `main` builds and deploys to GitHub Pages (`.github/workflows/deploy.yml`).
Pull requests are built but not deployed.

## Where things live

| Path | What |
|---|---|
| `src/data/structure.ts` | Sections, groups and topics: the single source of truth for navigation and URLs |
| `src/content/topics/<section>/<slug>.mdx` | Written pages. A topic without a file shows a "planned" placeholder |
| `src/components/blocks/` | Page-template blocks (`<TLDR>`, `<ClassicResult>`, `<Choosing>`, `<Decisions>`, `<Pitfalls>`, `<Reporting>`, `<TheMath>`, `<Term>`, `<Demo>`, `<Cite>`, `<References>`), available in every MDX page without importing |
| `src/components/demos/` | Interactive demos (React). Shared sliders and plots in `ui.tsx` |
| `src/data/glossary.ts` | Glossary terms used by `<Term id="…">` |
| `src/data/references.ts` | Bibliography used by `<Cite id="…">` and `<References ids={[…]}>`; DOIs checked with `data/scripts/verify_references.py` |
| `src/lib/dsp/` | Browser signal processing, unit-tested against MNE-Python (`npm test`) |
| `src/data/paths.ts` | Learning paths |
| `notebooks/` | Companion MNE-Python notebooks |
| `data/scripts/` | Python/MNE scripts that generate demo data into `public/data/` |

## Writing a page

1. Make sure the topic exists in `src/data/structure.ts`.
2. Create `src/content/topics/<section>/<slug>.mdx` with frontmatter:

   ```yaml
   ---
   description: One sentence for search engines and link previews.
   status: draft        # draft | review; remove the line once the page has been reviewed
   notebook: notebooks/<section>/<slug>.ipynb   # optional
   ---
   ```

3. Follow the page template; the live reference is the
   [Page template](https://mpcoll.github.io/eeg_encyclopedia/about/page-template/) page
   (source: `src/content/topics/about/page-template.mdx`).
4. Standards: when a page states a convention or what to report (band edges, reference, baseline
   length, decomposition parameters, figures, resting-state details), use the COBIDAS MEEG report
   as the primary source: cite the published recommendations, `pernet2020` (Box 2 for bands and
   "oscillation", Tables 1–2 for what to report), and the full report, `pernet2018`, only for
   details the published paper leaves out.
   Canonical frequency bands follow COBIDAS: delta 0.1 to <4 Hz, theta 4 to <8 Hz, alpha 8 to
   <13 Hz, beta 13 to 30 Hz, gamma >30 to 80 Hz. In code, a band includes its lower edge and
   excludes its upper edge (beta includes 30 Hz).
5. Demos: write a React component in `src/components/demos/`, import it in the MDX file and
   use it with `client:visible` inside a `<Demo>` frame.

## References

Add new references to `src/data/references.ts`, then check them against Crossref (needs internet
access):

```bash
python data/scripts/verify_references.py
```

The same check runs on GitHub whenever `src/data/references.ts` changes.
