# Remote Idea Inbox（远程 Agent 找 Idea 登记与回传收件箱）

本目录专门承接远程 Agent 按 [REMOTE_IDEA_HUNTER_PROMPT.md](../../prompts/REMOTE_IDEA_HUNTER_PROMPT.md) 搜寻并经 GitHub 登记提交的候选 Idea，供本地拉取审阅、筛选立项，全程**零冲突、不污染主干大台账**。

## 目录文件
- `REGISTRY.md`：所有远程提交批次的登记总表（含日期、分支/文件、方向、推荐 Idea、本地消费状态 `NEW / REVIEWED / ADOPTED / DROPPED`）。
- `_TEMPLATE.md`：远程 Agent 提交单批次候选 Idea 的标准 Markdown 模板。
- `YYYYMMDD_HHMM_<short_slug>.md`：各批次独立候选 Idea 报告（每批次 1 文件，互不覆盖）。

## 本地一键拉取与查看命令

1. **查看远程新提交的 `remote-ideas/*` 分支或 PR**：
   ```powershell
   Set-Location c:\Users\33539\Desktop\auto\auto-research
   git fetch origin --prune
   git branch -r --list "origin/remote-ideas/*"
   gh pr list --search "[Remote Ideas]"
   ```
2. **直接拉取某个远程 Idea 分支的文件到本地（不切主分支、不影响脏工作区）**：
   ```powershell
   git checkout origin/remote-ideas/<分支名> -- docs/ideas/remote_inbox/
   ```
3. **若已在 GitHub 网页合并对应 PR 至 `main`，本地单独同步收件箱目录**：
   ```powershell
   git fetch origin main
   git checkout origin/main -- docs/ideas/remote_inbox/
   ```
