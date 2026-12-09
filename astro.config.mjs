// @ts-check
import { defineConfig } from 'astro/config';
import sitemap from '@astrojs/sitemap';
import { unified } from '@astrojs/markdown-remark';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';

export default defineConfig({
  // 仓库名就是 <username>.github.io，所以不需要设置 base。
  site: 'https://michaelsou1.github.io',
  integrations: [sitemap()],
  markdown: {
    // Astro 7 默认的 Sätteri 处理器没有公式支持，这里改用 unified（remark/rehype）。
    processor: unified({
      remarkPlugins: [remarkMath],
      rehypePlugins: [rehypeKatex],
    }),
    shikiConfig: { theme: 'github-light' },
  },
});
