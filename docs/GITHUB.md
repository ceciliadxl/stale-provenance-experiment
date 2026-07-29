# 把本项目放到 GitHub

本地已有 git 仓库（至少 2 个 commit）。下面任选一种方式。

---

## 方式 A：网页创建 + 终端推送（不装 gh 也行）

1. 浏览器打开 [https://github.com/new](https://github.com/new)  
2. Repository name 例如：`stale-provenance-experiment`  
3. **不要**勾选 “Add a README”（本地已有）  
4. 创建后，GitHub 会显示推送命令；在本机终端执行（把 `YOUR_USER` 换成你的用户名）：

```bash
cd ~/stale_provenance_experiment

# 若尚未提交最新文档，先提交（见下方「提交建议」）
git remote add origin git@github.com:YOUR_USER/stale-provenance-experiment.git
# 没有 SSH 密钥时用 HTTPS：
# git remote add origin https://github.com/YOUR_USER/stale-provenance-experiment.git

git branch -M main
git push -u origin main
```

首次 HTTPS 推送会要求 GitHub 登录或 Personal Access Token。

---

## 方式 B：Homebrew 安装 GitHub CLI

```bash
brew install gh
gh auth login
cd ~/stale_provenance_experiment
gh repo create stale-provenance-experiment --private --source=. --remote=origin --push
```

`--public` 可改为公开仓库；导师仅查看时可先用 `--private` 再添加 collaborator。

---

## 提交建议（推之前）

```bash
cd ~/stale_provenance_experiment
git add docs/ tools/ .gitignore README.md
git add results/*.csv results/*.md results/query_coverage.png   # 实验结果便于导师直接看
# 可选：图谱较大，可只推 CSV+报告，或一并推 results/graphs/
git status
git commit -m "Add implementation docs for advisor and graph viewing tool"
git push -u origin main
```

`.venv/` 已在 `.gitignore`，不会上传。

---

## 给导师的链接写法

README 首行可加：

> Code: `https://github.com/YOUR_USER/stale-provenance-experiment`  
> Implementation notes (中文): [docs/IMPLEMENTATION_CN.md](docs/IMPLEMENTATION_CN.md)

---

## 常见问题

| 问题 | 处理 |
| --- | --- |
| `git push` 要密码 | GitHub 已不支持账号密码推送；用 SSH key 或 PAT |
| 仓库太大 | 不要提交 `.venv/`、`results/graphs/` 可 gitignore 若需精简 |
| 想忽略 DS_Store | 已在 `.gitignore` 增加 `.DS_Store` |
