# AGENTS.md

本仓库是 Ruihan Su（苏瑞涵）的个人主页和博客，线上地址是 <https://michaelsou1.github.io/>。本文说明网站的组成、构建和发布流程，以及修改时要遵守的约定。

## 整体结构

网站由两部分组成，都由 [Astro](https://astro.build) 7 构建：

| 部分 | 网址 | 源文件 | 生成方式 |
|---|---|---|---|
| 个人主页 | `/` | `public/index.html` | 手写的单文件 HTML，Astro 不处理，原样复制到产物 |
| 博客 | `/blog/`、`/blog/<slug>/` | `src/` 下的 Astro 页面和 Markdown | Astro 编译生成 |

主页保持手写 HTML，CSS 和 JS 都内联在文件里。要改主页就直接编辑 `public/index.html`，不要把它迁移成 `.astro` 组件，除非用户明确要求。

## 目录

```
public/                      原样发布的静态文件
  index.html                 个人主页（中英双语）
  images/, avatar.png        主页与博客用到的图片
assets/
  fonts/                     博客图表绘图专用本地字体（IBM Plex Sans / Mono，不随 public/ 发布）
src/
  content.config.ts          博客文章集合 blog 的定义和 frontmatter schema
  content/blog/*.md          博客文章，文件名就是网址中的 slug
  layouts/Base.astro         博客页面的公共外壳：页头、语言切换、页脚、字体、KaTeX 样式
  pages/blog/index.astro     文章列表，按年份分组、按日期倒序
  pages/blog/[...slug].astro 文章详情页，含目录（宽屏左侧粘性栏，窄屏可折叠块）
  pages/blog/rss.xml.ts      RSS 输出到 /blog/rss.xml
  styles/blog.css            博客样式，设计 token 与主页一致
  utils.ts                   日期格式化
scripts/new-post.mjs         新建文章草稿的脚本
astro.config.mjs             站点配置：site、sitemap、Markdown 处理器
.github/workflows/deploy.yml 自动部署工作流
content-draft.md             主页文案草稿，已被 .gitignore 忽略，不会发布
```

## 常用命令

```bash
npm install          # 安装依赖（这台机器访问 npm 较慢，可能要十几分钟，建议放后台）
npm run dev          # 开发服务器，http://localhost:4321，会显示草稿
npm run build        # 构建到 dist/，不包含草稿
npm run new -- <slug> "标题"   # 在 src/content/blog/ 新建草稿
```

`.claude/launch.json` 里有两个预览配置：`astro` 运行开发服务器，`homepage` 用 Python 静态服务 `dist/` 目录，适合检查最终产物。使用 `homepage` 前要先跑一次 `npm run build`。

## 写博客

1. 运行 `npm run new -- my-slug "标题"`，或者手动在 `src/content/blog/` 下新建 `my-slug.md`。slug 只用小写字母、数字和连字符。
2. 填写 frontmatter，字段由 `src/content.config.ts` 校验：

   | 字段 | 类型 | 必填 | 说明 |
   |---|---|---|---|
   | `title` | string | 是 | 标题 |
   | `description` | string | 否 | 显示在列表页，也用于 meta description 和 RSS |
   | `date` | 日期 | 是 | 发布日期，格式为 `2026-12-09` |
   | `updated` | 日期 | 否 | 更新日期，会显示在文章头部 |
   | `tags` | string[] | 否 | 标签，默认为空 |
   | `lang` | `zh` 或 `en` | 否 | 文章语言，默认 `zh`；决定 `<html lang>` 和少量界面文字 |
   | `draft` | boolean | 否 | 为 `true` 时只在 `npm run dev` 中显示，不会构建发布 |

3. 正文是标准 Markdown，另外支持：
   - 公式：行内用 `$...$`，独立公式用 `$$...$$`，由 remark-math 和 rehype-katex 渲染。
   - 代码高亮：Shiki，主题为 `github-light`。
   - 图片：放到 `public/images/blog/` 下，用绝对路径 `/images/blog/xxx.png` 引用。
4. 写完后删掉 `draft: true`，再提交并 push。

文章里的 `##` 和 `###` 标题会自动生成目录，至少有 3 个时才显示。屏幕宽度 ≥1100px 时目录是左侧的粘性栏，滚动时高亮当前章节，此时版心加宽到 72rem（`Base.astro` 的 `wide` 属性）；更窄时目录变成文章头下方的折叠块。正文行宽仍限制在 `--measure`（40rem），这是为了每行字数适合阅读，不要随意放宽。

`src/content/blog/hello-world.md` 是一篇示例文章，演示了上面各种格式。

## 主页 Research 栏目与发布课题

主页（`public/index.html`）的 `#research` 栏目目前包含两个研究方向，每个方向对应一个 `.row` 块：

| 方向 ID | 英文标题 | 中文标题 |
|---|---|---|
| `#mpr` | Multimodal Perception & Reasoning | 多模态感知与推理 |
| `#agentic` | Agentic Post-Training & Systems | 智能体后训练与系统 |

每个已发布的课题用 `<article class="paper" id="<slug>">` 呈现，采用左右两栏卡片布局（窄屏自动上下堆叠）：

- **左半栏（`.paper-media`）**：放对应博客文章标题下方的概念图（`3:2` 比例，存放于 `public/images/blog/<slug>/`），点击图片直接跳转 `/blog/<slug>/`。
- **右半栏（`.paper-body`）**：上方是标题 `<h4>` 和简短的中英双语 TL;DR（`<p class="tldr" lang="en/zh">`）；下方是 `.paper-actions` 里的 `.blog-cta` 按钮，指向 `/blog/<slug>/`。

写好新博客准备发布到主页时，把下面的模板粘到对应方向的 `.row > div` 中并替换字段即可：

```html
<article class="paper" id="<slug>">
  <a class="paper-media" href="/blog/<slug>/">
    <img src="/images/blog/<slug>/<hero-image>.png" width="1536" height="1024" loading="lazy" alt="概念图说明">
  </a>
  <div class="paper-body">
    <div>
      <h4>课题标题</h4>
      <p class="tldr" lang="en">英文 TL;DR（2–3 句，关键数字可用 <b> 加粗）。</p>
      <p class="tldr" lang="zh">中文 TL;DR（与英文版对应）。</p>
    </div>
    <div class="paper-actions">
      <a class="blog-cta" href="/blog/<slug>/">
        <span lang="en">Read the blog post</span><span lang="zh">阅读博客全文</span>
        <span class="arrow" aria-hidden="true">→</span>
      </a>
    </div>
  </div>
</article>
```

## 中英双语机制

- 主页每段内容都有两份，分别用 `lang="en"` 和 `lang="zh"` 标注，再由 `<html data-lang>` 配合 CSS 隐藏其中一份。
- 博客只给界面文字（导航、标题、按钮）做双语，用 `class="ui"` 加 `lang` 标注，见 `blog.css` 顶部的规则。文章正文只有一种语言，不随切换按钮变化。
- 两边都把语言偏好存在 `localStorage('lang')`，并在 `<head>` 的内联脚本里于首帧前设置好 `data-lang`，避免页面闪烁。改动语言逻辑时，`public/index.html` 和 `src/layouts/Base.astro` 要同步修改。
- 主页文案以英文版为主，中文版同步。按照用户的要求，不要在网站上公开复旦直博录取信息。

## 视觉风格

博客沿用主页的设计 token，定义在 `public/index.html` 和 `src/styles/blog.css` 的 `:root` 中，两处需要保持一致：

- 颜色：`--paper` #EEF0EA（背景）、`--ink` #1A2238（正文）、`--graphite` #545B6B（次要文字）、`--tile` #2340A0（链接和强调色）、`--willow` #B9C27A（选区和引用线）、`--rule` #CDD1C6（分隔线）。
- 网页字体：标题和界面文字用 Schibsted Grotesk，正文用 Literata，两者都从 Google Fonts 加载；中文回退到苹方或思源字体。
- 博客图表字体规范（数据图、方法图、机制示意图等静态图片）：
  - **主字体**：**IBM Plex Sans**（Regular / Medium / SemiBold / Bold / Italic），用于全部数据图与概念图的标题、坐标轴、图例与标注；
  - **等宽辅字体**：**IBM Plex Mono**（Regular / Medium），用于图表中的公式、代码片段、token 标记与指标对齐数值；
  - **字体文件位置**：已保存在本仓库 `assets/fonts/`（共 7 个 `.ttf` 文件，不在 `public/` 下，不会打包到线上站点，仅供本地 matplotlib / Chromium 绘图加载）；
  - **排版约束**：禁止退回 matplotlib 默认的 `DejaVu Sans`；图表标题统一左对齐、句首大写（Sentence case）、SemiBold，图例无边框，配色克制低饱和（出版级印刷色盘），避免 AI 默认脚本图的生硬观感。

## 部署

- 推送到 `main` 后，`.github/workflows/deploy.yml` 会自动运行：先用 `withastro/action@v6` 构建，再用 `actions/deploy-pages@v5` 发布。也可以在 Actions 页面手动触发。
- 仓库的 Pages 来源必须设置为 GitHub Actions（API 中对应 `build_type: workflow`）。如果被改回「从分支发布」，GitHub 会直接发布仓库根目录，而根目录没有 `index.html`，网站会变成 404。
- 仓库名是 `<username>.github.io`，所以 `astro.config.mjs` 里只设置了 `site`，没有设置 `base`。如果以后绑定自定义域名，需要新建 `public/CNAME`，并把 `site` 改成新域名。
- 部署后可以用 `gh run list --workflow=deploy.yml` 查看运行状态。

## 注意事项

- **Markdown 处理器**：Astro 7 默认的 Markdown 处理器是 Sätteri，它不支持 remark/rehype 插件，也没有公式支持。本项目在 `astro.config.mjs` 中通过 `@astrojs/markdown-remark` 的 `unified()` 改用 remark/rehype。新增 remark/rehype 插件时，要加在 `unified({...})` 里面，而不是 `markdown` 下的旧字段 `remarkPlugins`/`rehypePlugins`，否则构建会报错。
- **`public/` 不经过构建**：里面的文件按原样发布，所以主页里的路径（如 `images/avatar-casual.webp`）都是相对站点根目录的。
- **不要提交构建产物**：`dist/`、`.astro/`、`node_modules/` 都已加入 `.gitignore`。
- **push 前的检查**：先在本地运行 `npm run build`，确认没有 schema 报错；涉及页面外观的改动，用 `homepage` 预览检查 `dist/` 的实际效果。
- **版本较新**：Astro 7 的 API 可能和训练数据里的旧版本不同，改配置前先查阅 <https://docs.astro.build/>。
