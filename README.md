# EEG Encyclopedia

An interactive website explaining every step of an EEG study, from signal origins
to reporting, with a focus on analysis and on the choices and trade-offs between
methods. Aimed at graduate students and researchers who use EEG; code examples use
MNE-Python.

**Site:** https://mpcoll.github.io/eeg_encyclopedia/

**Status:** skeleton online, content in progress. See [PLAN.md](PLAN.md) for the full structure and roadmap, and [CONTRIBUTING.md](CONTRIBUTING.md) to run the site locally or write a page.

## Disclaimer

The EEG Encyclopedia is an educational resource, not an authoritative source. Always check its
suggestions against the scientific literature and your toolbox's documentation before relying on them.
Code examples were written and checked with MNE-Python 1.13 (see `src/data/versions.ts`); functions
and defaults change between versions, so check that they have not changed in yours before using them.

## License

- Code: [MIT](LICENSE)
- Written content: [CC BY 4.0](LICENSE-CONTENT)
- Demo data in `public/data/` keep the licence of their source datasets:
  - `eegbci_*`: derived from the PhysioNet EEG Motor Movement/Imagery dataset (Open Data Commons Attribution License v1.0).
  - `erpcore_*`: derived from ERP CORE by Emily S. Kappenman and Steven J. Luck (doi:10.18115/D5JW4R), licensed under CC BY-SA 4.0.
  - `src_*`: derived from FreeSurfer's fsaverage template brain (Fischl et al., 1999), as distributed with MNE-Python, under the FreeSurfer Software License; these are modified versions (resampled surfaces and labels, leadfields computed on them). See `public/data/LICENSE-FreeSurfer.txt`.
- Images in `public/images/source/` are renderings of the same fsaverage template (MRI slices, BEM surfaces and source spaces drawn with MNE-Python) and are covered by the same FreeSurfer Software License notice; each figure on the site carries a credit line.
