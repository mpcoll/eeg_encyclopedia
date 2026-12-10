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

### Site search

Search uses [Pagefind](https://pagefind.app/). `npm run build` runs `astro build` and then
`pagefind --site dist`, which writes a static index to `dist/pagefind/` (CI uses the same script).
The index does not exist under `npm run dev`, so the search dialog only shows a notice there; to try
search locally, run `npm run build && npm run preview`.

What gets indexed:

- Only content inside `data-pagefind-body`, which `DocLayout` puts on the article of written topic
  pages, the glossary and learning paths. Planned placeholders and section lists pass
  `searchable={false}`; the home page and 404 are not indexed.
- Elements marked `data-pagefind-ignore` are skipped: demo controls (`Demo`), code panels
  (`CodeToggle`), reference lists (`References`), breadcrumbs, badges and prev/next links.
  Add `data-pagefind-ignore="all"` to any new component whose text would only add noise.
- The page's `<h1>` becomes the result title; `h2`/`h3` headings with ids become sub-results.

## Where things live

| Path | What |
|---|---|
| `src/data/structure.ts` | Sections, groups and topics: the single source of truth for navigation and URLs |
| `src/content/topics/<section>/<slug>.mdx` | Written pages. A topic without a file shows a "planned" placeholder |
| `src/components/blocks/` | Page-template blocks (`<TLDR>`, `<ClassicResult>`, `<Choosing>`, `<Decisions>`, `<Pitfalls>`, `<Reporting>`, `<TheMath>`, `<Term>`, `<Demo>`, `<Figure>`, `<Cite>`, `<References>`), available in every MDX page without importing |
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
   length, decomposition parameters, figures, resting-state details), use the published COBIDAS
   MEEG recommendations as the primary source: cite `pernet2020` (Box 2 for bands and
   "oscillation", Tables 1–2 for what to report).
   Canonical frequency bands follow COBIDAS: delta 0.1 to <4 Hz, theta 4 to <8 Hz, alpha 8 to
   <13 Hz, beta 13 to 30 Hz, gamma >30 to 80 Hz. In code, a band includes its lower edge and
   excludes its upper edge (beta includes 30 Hz).
5. Figures: static illustrations go in `<Figure>` (no import needed). Draw SVGs as Astro components in
   `src/components/figures/<section>/` with the `--fig-*` colour tokens (they switch with dark mode), a
   `viewBox`, `role="img"` and an `aria-label`. Images from elsewhere go in `public/images/` with a
   `credit` line (author, source, licence); use only public-domain or openly licensed images.
6. Demos: write a React component in `src/components/demos/`, import it in the MDX file and
   use it with `client:visible` inside a `<Demo>` frame.

## References

Add new references to `src/data/references.ts`, then check them against Crossref (needs internet
access):

```bash
python data/scripts/verify_references.py
```

The same check runs on GitHub whenever `src/data/references.ts` changes.
