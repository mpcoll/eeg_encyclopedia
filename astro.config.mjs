// @ts-check
import { defineConfig } from 'astro/config';
import mdx from '@astrojs/mdx';
import react from '@astrojs/react';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';

// Deployed to GitHub Pages as a project site: https://mpcoll.github.io/eeg_encyclopedia/
export default defineConfig({
  site: 'https://mpcoll.github.io',
  base: '/eeg_encyclopedia',
  trailingSlash: 'always',
  integrations: [mdx(), react()],
  // Pages that moved; static redirect pages keep old links working.
  redirects: {
    '/analysis/asymmetry/': '/eeg_encyclopedia/statistics/small-studies/',
  },
  markdown: {
    remarkPlugins: [remarkMath],
    rehypePlugins: [rehypeKatex],
    shikiConfig: {
      themes: { light: 'github-light-default', dark: 'github-dark-default' }, // the -default themes meet WCAG AA contrast
    },
  },
});
