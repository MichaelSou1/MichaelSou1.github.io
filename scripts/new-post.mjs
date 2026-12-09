#!/usr/bin/env node
// 用法：npm run new -- my-post-slug "文章标题"
import { existsSync, writeFileSync } from 'node:fs';

const [slug, title = slug] = process.argv.slice(2);
if (!slug || !/^[a-z0-9-]+$/.test(slug)) {
  console.error('用法：npm run new -- <slug> "标题"（slug 只能包含小写字母、数字和连字符）');
  process.exit(1);
}
const file = `src/content/blog/${slug}.md`;
if (existsSync(file)) {
  console.error(`${file} 已存在`);
  process.exit(1);
}
const today = new Date().toISOString().slice(0, 10);
writeFileSync(file, `---
title: ${JSON.stringify(title)}
description: ""
date: ${today}
tags: []
lang: zh
draft: true
---

`);
console.log(`已创建 ${file}（draft: true，写完后删掉这一行再发布）`);
