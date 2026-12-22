/* ==========================================================================
   好论文调研 · ICLR 2027 高分中稿论文（均分 >= 3.0）交互前端模块
   ========================================================================== */
(() => {
  "use strict";

  const STAR_KEY = "ar_good_papers_stars_v1";
  const NOTE_KEY = "ar_good_papers_notes_v1";

  const gpState = {
    stats: null,
    scope: "all", // all | curated | embodied | non_embodied | starred
    area: "",
    subDomain: "",
    minScore: "3.25",
    sort: "curated_score",
    localSearch: "",
    globalSearch: "",
    page: 1,
    pageSize: 20,
    listData: null,
    loading: false,
    reader: null, // { key, hash, title, url }
    lastDeleted: null, // { id, title }
    mountedArea: null,
    searchTimer: null,
  };

  function esc(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function loadJsonStore(key, fallback) {
    try {
      const raw = localStorage.getItem(key);
      if (!raw) return fallback;
      return JSON.parse(raw);
    } catch {
      return fallback;
    }
  }

  function saveJsonStore(key, val) {
    try {
      localStorage.setItem(key, JSON.stringify(val));
    } catch {}
  }

  function getStars() {
    const arr = loadJsonStore(STAR_KEY, []);
    return new Set(Array.isArray(arr) ? arr : []);
  }

  function toggleStar(id) {
    const set = getStars();
    if (set.has(id)) set.delete(id);
    else set.add(id);
    saveJsonStore(STAR_KEY, Array.from(set));
    return set.has(id);
  }

  function getNotes() {
    const obj = loadJsonStore(NOTE_KEY, {});
    return obj && typeof obj === "object" ? obj : {};
  }

  function setNote(id, text) {
    const obj = getNotes();
    if (text && text.trim()) obj[id] = text.trim();
    else delete obj[id];
    saveJsonStore(NOTE_KEY, obj);
  }

  function toast(msg) {
    const el = document.getElementById("toast");
    if (!el) return;
    el.textContent = msg;
    el.classList.remove("hidden");
    clearTimeout(el._timer);
    el._timer = setTimeout(() => el.classList.add("hidden"), 2500);
  }

  function effectiveQuery() {
    return (gpState.localSearch || gpState.globalSearch || "").trim();
  }

  async function fetchStats() {
    const resp = await fetch("/api/good-papers/stats", { cache: "no-store" });
    const data = await resp.json();
    if (data && data.ok) {
      gpState.stats = data;
      const badge = document.getElementById("badgeGoodPapers");
      if (badge) badge.textContent = data.counts?.total ?? 0;
    }
    return gpState.stats;
  }

  async function fetchList() {
    gpState.loading = true;
    const params = new URLSearchParams();
    if (gpState.scope === "starred") {
      const stars = Array.from(getStars());
      params.set("scope", "all");
      params.set("ids", stars.length ? stars.join(",") : "__NONE__");
    } else {
      params.set("scope", gpState.scope);
    }
    if (gpState.area) params.set("area", gpState.area);
    if (gpState.subDomain) params.set("sub_domain", gpState.subDomain);
    params.set("min_score", gpState.minScore);
    params.set("sort", gpState.sort);
    const q = effectiveQuery();
    if (q) params.set("q", q);
    params.set("page", String(gpState.page));
    params.set("page_size", String(gpState.pageSize));

    try {
      const resp = await fetch("/api/good-papers/list?" + params.toString(), { cache: "no-store" });
      gpState.listData = await resp.json();
    } catch (e) {
      gpState.listData = { ok: false, error: e.message, items: [], total: 0, page: 1, total_pages: 1 };
    } finally {
      gpState.loading = false;
    }
  }

  function openReader(url, title) {
    gpState.reader = { url, title };
    renderGoodPapers();
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  function closeReader() {
    gpState.reader = null;
    renderGoodPapers();
  }

  async function deletePaperById(paperId, titleHint = "", closeDrawerAfter = false) {
    try {
      const resp = await fetch("/api/good-papers/delete", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ id: paperId }),
      });
      const data = await resp.json();
      if (!data.ok) throw new Error(data.error || "删除失败");
      gpState.lastDeleted = { id: paperId, title: titleHint || paperId };
      if (closeDrawerAfter) {
        document.getElementById("detailDrawer")?.classList.add("hidden");
        document.getElementById("drawerBackdrop")?.classList.add("hidden");
      }
      await Promise.all([fetchStats(), fetchList()]);
      renderGoodPapers();
      toast("已永久移出列表（可在上方「撤销删除」或「已删」回收站恢复）");
    } catch (e) {
      toast("删除失败：" + e.message);
    }
  }

  async function restorePaperById(paperId = null, restoreAll = false) {
    try {
      const resp = await fetch("/api/good-papers/restore", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(restoreAll ? { all: true } : { id: paperId }),
      });
      const data = await resp.json();
      if (!data.ok) throw new Error(data.error || "恢复失败");
      if (restoreAll || (gpState.lastDeleted && gpState.lastDeleted.id === paperId)) {
        gpState.lastDeleted = null;
      }
      await Promise.all([fetchStats(), fetchList()]);
      renderGoodPapers();
      toast(restoreAll ? "已恢复全部被删论文" : "已恢复该论文");
    } catch (e) {
      toast("恢复失败：" + e.message);
    }
  }

  async function openPaperDetailDrawer(paperId) {
    const drawer = document.getElementById("detailDrawer");
    const backdrop = document.getElementById("drawerBackdrop");
    const head = document.getElementById("drawerHeadInfo");
    const body = document.getElementById("drawerBody");
    if (!drawer || !body || !head) return;

    head.innerHTML = `<div class="mono small">ICLR 2027 · ${esc(paperId)}</div><h3>正在加载 AC 终审与审稿详情...</h3>`;
    body.innerHTML = `<div class="loading-state">正在读取完整摘要、Area Chair Meta-Review 与审稿人弱点...</div>`;
    drawer.classList.remove("hidden");
    backdrop?.classList.remove("hidden");
    drawer.setAttribute("aria-hidden", "false");

    try {
      const resp = await fetch("/api/good-papers/detail?id=" + encodeURIComponent(paperId), { cache: "no-store" });
      const data = await resp.json();
      if (!data.ok || !data.paper) throw new Error(data.error || "未找到论文详情");
      const p = data.paper;
      const stars = getStars();
      const notes = getNotes();
      const isStar = stars.has(p.id);
      const myNote = notes[p.id] || "";
      const scoreStr = Number(p.rating_avg || 0).toFixed(2);

      head.innerHTML = `
        <div class="gp-badges" style="margin-bottom:6px;">
          <span class="gp-badge score ${p.rating_avg >= 3.999 ? "perfect" : ""}">均分 ${scoreStr}</span>
          <span class="gp-badge ${p.is_embodied ? "emb" : "nonemb"}">${p.is_embodied ? "🤖 具身智能" : "🧠 非具身"}</span>
          <span class="gp-badge area">${esc(p.area_zh)}</span>
          <span class="gp-badge sub">${esc(p.sub_domain)}</span>
          <span class="gp-ratings-raw">评分 [${(p.ratings || []).join(", ")}] · 严谨度 ${p.soundness_avg ?? "-"}</span>
        </div>
        <h3 style="margin:0;font-size:17px;line-height:1.38;">${esc(p.title_zh || p.title)}</h3>
        ${p.title_zh ? `<div style="font-size:12.5px;color:#545f58;margin-top:3px;">${esc(p.title)}</div>` : ""}
      `;

      const revHtml = (p.reviews || [])
        .map(
          (r, i) => `
        <div class="gp-rev-box">
          <div style="display:flex;justify-content:space-between;flex-wrap:wrap;gap:6px;">
            <strong>审稿人 #${i + 1} · 评分 ${r.rating}/4</strong>
            <span class="gp-ratings-raw">Soundness ${r.soundness ?? "-"} · Confidence ${r.confidence ?? "-"}</span>
          </div>
          ${r.strengths ? `<div style="margin-top:6px;"><b>认可亮点：</b>${esc(r.strengths)}</div>` : ""}
          ${r.weaknesses ? `<div class="wk"><b>指出局限与未解决：</b>\n${esc(r.weaknesses)}</div>` : ""}
        </div>`
        )
        .join("");

      body.innerHTML = `
        <div class="gp-drawer-sec">
          <div style="display:flex;flex-wrap:wrap;gap:8px;margin-bottom:10px;">
            <button type="button" class="gp-star-btn ${isStar ? "starred" : ""}" id="gpDrawerStar" data-id="${esc(p.id)}">
              ${isStar ? "★ 已加入灵感收藏" : "☆ 加入灵感收藏"}
            </button>
            <a class="ir-btn primary" href="${esc(p.openreview_url || p.forum_url)}" target="_blank" rel="noopener">OpenReview 讨论页 ↗</a>
            <a class="ir-btn ghost" href="${esc(p.pdf_url)}" target="_blank" rel="noopener">查看 PDF 原文 ↗</a>
            <button type="button" class="gp-del-btn" id="gpDrawerDelete" data-id="${esc(p.id)}" data-title="${esc(p.title_zh || p.title)}">🗑 删除这篇</button>
          </div>
          <div class="gp-idea-callout"><b>核心 Idea：</b>${esc(p.core_idea)}</div>
        </div>

        <div class="gp-drawer-sec">
          <div class="gp-grid-4">
            <div class="gp-cell"><h5>🎯 解决了什么问题</h5>${esc(p.problem)}</div>
            <div class="gp-cell"><h5>⚙️ 使用了什么核心方法</h5>${esc(p.method)}</div>
            <div class="gp-cell is-limit"><h5>⚠️ 局限与未解决（锚定审稿）</h5>${esc(p.limitations)}</div>
            <div class="gp-cell is-transfer"><h5>🚀 跨方向迁移 & 新论文切口</h5>${esc(p.transfer_ideas)}</div>
          </div>
        </div>

        <div class="gp-drawer-sec">
          <h4>📝 我的迁移灵感 / 选题笔记（本地自动保存）</h4>
          <textarea class="gp-note-area" id="gpDrawerNote" placeholder="记录：这个方法能搬到我的哪个课题？或者这个局限怎么补洞发一篇新文？">${esc(myNote)}</textarea>
          <div style="margin-top:7px;display:flex;gap:8px;align-items:center;">
            <button type="button" class="ir-btn primary" id="gpSaveNoteBtn" data-id="${esc(p.id)}">保存灵感笔记</button>
            <span style="font-size:12px;color:#5c6861;">保存后会自动收藏该论文，可在顶部一键导出 Markdown</span>
          </div>
        </div>

        <div class="gp-drawer-sec">
          <h4>🏛️ Area Chair 官方终审（Meta-Review · ${esc(p.decision)}）</h4>
          <div style="white-space:pre-wrap;font-size:13px;background:#faf8f2;padding:11px 13px;border-radius:7px;border:1px solid #e1dcd0;">${esc(p.metareview || "无")}</div>
        </div>

        <div class="gp-drawer-sec">
          <h4>🔍 官方审稿人打分与优缺点原文（${(p.reviews || []).length} 位审稿人）</h4>
          ${revHtml || "暂无审稿原文"}
        </div>

        <div class="gp-drawer-sec" style="border-bottom:0;">
          <h4>📄 论文完整英文摘要（Abstract）</h4>
          <div style="font-size:13px;color:#394640;line-height:1.68;">${esc(p.abstract || "无")}</div>
        </div>
      `;

      body.querySelector("#gpDrawerStar")?.addEventListener("click", (ev) => {
        const nowOn = toggleStar(p.id);
        ev.currentTarget.classList.toggle("starred", nowOn);
        ev.currentTarget.textContent = nowOn ? "★ 已加入灵感收藏" : "☆ 加入灵感收藏";
        toast(nowOn ? "已加入灵感收藏夹" : "已取消灵感收藏");
        renderGoodPapers();
      });

      body.querySelector("#gpDrawerDelete")?.addEventListener("click", (ev) => {
        deletePaperById(ev.currentTarget.dataset.id, ev.currentTarget.dataset.title, true);
      });

      body.querySelector("#gpSaveNoteBtn")?.addEventListener("click", () => {
        const txt = body.querySelector("#gpDrawerNote")?.value || "";
        setNote(p.id, txt);
        if (txt.trim() && !getStars().has(p.id)) toggleStar(p.id);
        toast("灵感笔记已保存到本地浏览器");
        renderGoodPapers();
      });
    } catch (e) {
      body.innerHTML = `<div class="section-card">加载失败：${esc(e.message)}</div>`;
    }
  }

  async function exportStarredMarkdown() {
    const stars = Array.from(getStars());
    const notes = getNotes();
    if (!stars.length) {
      toast("你还没有收藏任何论文，点击卡片上的 ☆ 收藏灵感即可导出");
      return;
    }
    const resp = await fetch("/api/good-papers/list?ids=" + encodeURIComponent(stars.join(",")) + "&page_size=100");
    const data = await resp.json();
    const items = data.items || [];
    const lines = [
      `# ICLR 2027 好论文调研 · 我的迁移灵感收藏（${items.length} 篇）`,
      "",
    ];
    for (const p of items) {
      lines.push(`## [${Number(p.rating_avg).toFixed(2)}] ${p.title_zh ? p.title_zh + " — " : ""}${p.title}`);
      lines.push(`- **分类**：${p.is_embodied ? "具身智能" : "非具身"} · ${p.area_zh} · ${p.sub_domain}`);
      lines.push(`- **核心 Idea**：${p.core_idea}`);
      lines.push(`- **解决的问题**：${p.problem}`);
      lines.push(`- **核心方法**：${p.method}`);
      lines.push(`- **局限与未解决**：${p.limitations}`);
      lines.push(`- **迁移与新文切口**：${p.transfer_ideas}`);
      if (notes[p.id]) lines.push(`- **我的笔记**：${notes[p.id]}`);
      lines.push(`- **链接**：${p.forum_url}`);
      lines.push("");
    }
    const md = lines.join("\n");
    try {
      await navigator.clipboard.writeText(md);
      toast(`已复制 ${items.length} 篇收藏论文的迁移灵感 Markdown 到剪贴板`);
    } catch {
      const blob = new Blob([md], { type: "text/markdown;charset=utf-8" });
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = "iclr2027_good_papers_inspiration.md";
      a.click();
      toast(`已下载 ${items.length} 篇灵感笔记 Markdown`);
    }
  }

  function renderPaperCard(p, stars, notes) {
    const scoreStr = Number(p.rating_avg || 0).toFixed(2);
    const isPerfect = Number(p.rating_avg || 0) >= 3.999;
    const isStar = stars.has(p.id);
    const hasNote = Boolean(notes[p.id]);
    const cls = ["gp-card", p.curated ? "is-curated" : "", isPerfect ? "is-perfect" : ""].filter(Boolean).join(" ");

    return `
      <article class="${cls}" data-gp-id="${esc(p.id)}">
        <div class="gp-card-head">
          <div class="gp-badges">
            <span class="gp-badge score ${isPerfect ? "perfect" : ""}">${isPerfect ? "🏆 满贯 4.00" : "均分 " + scoreStr}</span>
            <span class="gp-badge ${p.is_embodied ? "emb" : "nonemb"}">${p.is_embodied ? "🤖 具身" : "🧠 非具身"}</span>
            <span class="gp-badge area">${esc(p.area_zh)}</span>
            <span class="gp-badge sub">${esc(p.sub_domain)}</span>
            ${p.curated ? `<span class="gp-badge curated">★ 深度中文精读</span>` : ""}
            ${p.difficulty_tag ? `<span class="gp-badge diff">${esc(p.difficulty_tag)}</span>` : ""}
          </div>
          <span class="gp-ratings-raw">评分 [${(p.ratings || []).join(", ")}] · 严谨度 ${p.soundness_avg ?? "-"} · ${esc(p.decision)}</span>
        </div>

        <div>
          ${
            p.title_zh
              ? `<h4 class="gp-title-zh">${esc(p.title_zh)}</h4><div class="gp-title-en">${esc(p.title)}</div>`
              : `<h4 class="gp-title-zh">${esc(p.title)}</h4>`
          }
        </div>

        <div class="gp-idea-callout">
          <b>💡 核心 Idea：</b>${esc(p.core_idea)}
        </div>

        <div class="gp-grid-4">
          <div class="gp-cell">
            <h5>🎯 解决了什么问题</h5>
            <div>${esc(p.problem)}</div>
          </div>
          <div class="gp-cell">
            <h5>⚙️ 核心方法概括</h5>
            <div>${esc(p.method)}</div>
          </div>
          <div class="gp-cell is-limit">
            <h5>⚠️ 局限与未解决（审稿人/AC 视角）</h5>
            <div>${esc(p.limitations)}</div>
          </div>
          <div class="gp-cell is-transfer">
            <h5>🚀 迁移到别的方向 & 局限出新文</h5>
            <div>${esc(p.transfer_ideas)}</div>
          </div>
        </div>

        <div class="gp-card-foot">
          <div class="gp-card-actions">
            <button type="button" class="ir-btn primary" data-gp-detail="${esc(p.id)}">查看 AC 终审与完整审稿</button>
            <button type="button" class="gp-star-btn ${isStar ? "starred" : ""}" data-gp-star="${esc(p.id)}">
              ${isStar ? "★ 已收藏" : "☆ 收藏灵感"}${hasNote ? " (有笔记)" : ""}
            </button>
            <a class="ir-btn ghost" href="${esc(p.forum_url)}" target="_blank" rel="noopener">OpenReview ↗</a>
            <a class="ir-btn ghost" href="${esc(p.pdf_url)}" target="_blank" rel="noopener">PDF ↗</a>
            ${
              gpState.scope === "deleted"
                ? `<button type="button" class="gp-restore-btn" data-gp-restore="${esc(p.id)}">↩ 恢复这篇</button>`
                : `<button type="button" class="gp-del-btn" data-gp-delete="${esc(p.id)}" data-gp-title="${esc(p.title_zh || p.title)}" title="觉得不行？一键移出列表（可在已删回收站恢复）">🗑 删除</button>`
            }
          </div>
          <span class="gp-ratings-raw">#${p.rank} · ${esc(p.id)}</span>
        </div>
      </article>
    `;
  }

  function renderGoodPapers() {
    const area = gpState.mountedArea;
    if (!area || !area.isConnected) return;

    if (gpState.reader) {
      area.innerHTML = `
        <section class="gp-reader">
          <div class="gp-reader-bar">
            <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;">
              <button type="button" class="ir-btn primary" id="gpCloseReader">← 返回好论文调研主页</button>
              <strong style="font-size:15px;">${esc(gpState.reader.title)}</strong>
            </div>
            <a class="ir-btn ghost" href="${esc(gpState.reader.url)}" target="_blank" rel="noopener">新标签页独立打开 ↗</a>
          </div>
          <iframe class="gp-reader-frame" src="${esc(gpState.reader.url)}" title="${esc(gpState.reader.title)}"></iframe>
        </section>
      `;
      area.querySelector("#gpCloseReader")?.addEventListener("click", closeReader);
      return;
    }

    const st = gpState.stats;
    if (!st) {
      area.innerHTML = `<div class="loading-state">正在加载 ICLR 2027 全量高分中稿论文库...</div>`;
      return;
    }
    const c = st.counts || {};
    const ld = gpState.listData || { items: [], total: 0, page: 1, total_pages: 1 };
    const stars = getStars();
    const notes = getNotes();

    const bookletsHtml = (st.booklets || [])
      .map((b) => {
        const isNonEmb = b.key.includes("nonemb");
        const pills = (b.topics || [])
          .map(
            ([code, shortName]) =>
              `<button type="button" class="gp-mini-pill" data-gp-book-url="${esc(b.url + "#" + code)}" data-gp-book-title="${esc(b.title + " · " + shortName)}">${esc(code)} ${esc(shortName)}</button>`
          )
          .join("");
        return `
          <article class="gp-booklet-card ${isNonEmb ? "is-nonemb" : ""}">
            <span class="gp-booklet-tag">${isNonEmb ? "🧠 非具身单卡硬核 · 跨方向迁移精读" : "🤖 具身单卡硬核 · 零大算力 WAM / 零 VLA"}</span>
            <h4>${esc(b.title)}</h4>
            <p>${esc(b.headline)}</p>
            <div class="gp-booklet-pills">${pills}</div>
            <div class="gp-booklet-actions">
              <button type="button" class="ir-btn primary" data-gp-book-url="${esc(b.url)}" data-gp-book-title="${esc(b.title)}">页内交互阅读图解</button>
              <a class="ir-btn ghost" href="${esc(b.url)}" target="_blank" rel="noopener">独立页 ↗</a>
            </div>
          </article>
        `;
      })
      .join("");

    const areaOptions = (st.areas || [])
      .map(
        (a) =>
          `<option value="${esc(a.area_zh)}" ${gpState.area === a.area_zh ? "selected" : ""}>${esc(a.area_zh)} (${a.total})</option>`
      )
      .join("");

    const subOptions = (st.sub_domains || [])
      .map(
        (s) =>
          `<option value="${esc(s.name)}" ${gpState.subDomain === s.name ? "selected" : ""}>${esc(s.name)} (${s.total})</option>`
      )
      .join("");

    const areaChips = (st.areas || [])
      .map(
        (a) =>
          `<button type="button" class="gp-area-chip ${gpState.area === a.area_zh ? "active" : ""}" data-gp-area="${esc(a.area_zh)}">${esc(a.area_zh)} · ${a.total}${a.embodied ? ` (具身${a.embodied})` : ""}</button>`
      )
      .join("");

    const cardsHtml = gpState.loading
      ? `<div class="loading-state">正在筛选论文...</div>`
      : ld.items && ld.items.length
      ? ld.items.map((p) => renderPaperCard(p, stars, notes)).join("")
      : `<div class="gp-card" style="text-align:center;color:#5b6861;padding:30px;">当前筛选条件下暂无匹配论文，试试放宽均分门槛或清空领域过滤。</div>`;

    const fs = st.filter_summary;
    const filterBanner = fs
      ? `<div style="font-size:12.5px;color:#4f5d56;background:#f5f2e9;border:1px solid #e1dcd0;border-radius:7px;padding:8px 12px;line-height:1.6;">
           <strong>🧹 单卡算力与方向硬筛已生效：</strong>从 ICLR 2027 原始 ${fs.original_total} 篇中稿 ≥3.0 论文中自动剔除 <strong>${fs.dropped_total}</strong> 篇（${Object.entries(fs.drop_reasons || {}).map(([k, v]) => `${esc(k)} -${v}`).join(" · ")}），仅保留 <strong>${fs.kept_total}</strong> 篇单卡 24G–48G 可复现/可迁移的核心深度学习与具身论文；下方默认直接聚焦 <strong>≥3.25 高分精华（${c.ge_325} 篇）</strong>。
         </div>`
      : "";

    area.innerHTML = `
      <div class="gp-shell">
        <section class="gp-hero">
          <div class="gp-hero-top">
            <div>
              <h2>ICLR 2027 单卡可复现好论文调研（零纯 VLA / 零大算力 WAM &amp; LLM / 零特殊硬件）</h2>
              <p class="gp-hero-sub">
                严格对齐本实验室单卡算力上限（24G–48G / ≤48 GPUh）与纯仿真/标准设备条件：剔除纯 VLA、大算力 WAM/LLM、无关垂直领域及触觉/红外/穿戴等现实特殊硬件依赖；100% 挂载 Area Chair 终审意见与审稿人真实 Weaknesses。
              </p>
            </div>
            <div style="display:flex;gap:8px;flex-wrap:wrap;">
              <button type="button" class="ir-btn" id="gpExportStars">导出灵感收藏 Markdown (${stars.size})</button>
            </div>
          </div>
          ${filterBanner}

          <div class="gp-kpi-strip">
            <button type="button" class="gp-kpi" data-gp-quick="all:3.25">
              <b>${c.ge_325 ?? 0}</b>
              <span>🔥 高分精华 ≥ 3.25</span>
            </button>
            <button type="button" class="gp-kpi" data-gp-quick="embodied:3.0">
              <b>${c.embodied ?? 0}</b>
              <span>🤖 具身单卡池 (≥3.0)</span>
            </button>
            <button type="button" class="gp-kpi" data-gp-quick="non_embodied:3.25">
              <b>${c.non_embodied ?? 0}</b>
              <span>🧠 非具身核心 DL</span>
            </button>
            <button type="button" class="gp-kpi accent" data-gp-quick="all:4.0">
              <b>${c.eq_400 ?? 0}</b>
              <span>🏆 单卡满贯 4.00</span>
            </button>
            <button type="button" class="gp-kpi accent" data-gp-quick="all:3.5">
              <b>${c.ge_350 ?? 0}</b>
              <span>✨ 超高分 ≥ 3.50</span>
            </button>
            <button type="button" class="gp-kpi" data-gp-quick="curated:3.0">
              <b>${c.curated ?? 0}</b>
              <span>★ 深度中文精读</span>
            </button>
          </div>
        </section>

        ${
          st.booklets && st.booklets.length
            ? `
        <section class="gp-booklets-sec">
          <div class="gp-sec-title">
            <h3>📖 Idea 概览深度精读画册（含可切换 SVG 原理图 · 局限反例 · 跨领域迁移思路）</h3>
            <small>按 idea-overview 规范构建 · 点击任意画册或单篇分题芯片即可页内沉浸阅读</small>
          </div>
          <div class="gp-booklet-grid">${bookletsHtml}</div>
        </section>`
            : ""
        }

        <section class="gp-controls">
          <div class="gp-row">
            <div class="gp-seg" role="group" aria-label="方向切换">
              <button type="button" class="gp-tab ${gpState.scope === "all" ? "active" : ""}" data-gp-scope="all">全部 (${c.total})</button>
              <button type="button" class="gp-tab ${gpState.scope === "curated" ? "active rust" : ""}" data-gp-scope="curated">★ 深度中文精读 (${c.curated})</button>
              <button type="button" class="gp-tab ${gpState.scope === "embodied" ? "active" : ""}" data-gp-scope="embodied">🤖 具身方向 (${c.embodied})</button>
              <button type="button" class="gp-tab ${gpState.scope === "non_embodied" ? "active" : ""}" data-gp-scope="non_embodied">🧠 非具身 (${c.non_embodied})</button>
              <button type="button" class="gp-tab ${gpState.scope === "starred" ? "active rust" : ""}" data-gp-scope="starred">⭐ 灵感收藏 (${stars.size})</button>
              <button type="button" class="gp-tab ${gpState.scope === "deleted" ? "active rust" : ""}" data-gp-scope="deleted">🗑 已删 (${c.deleted ?? 0})</button>
            </div>

            <div class="gp-seg" role="group" aria-label="均分阶梯" style="margin-left:auto;">
              <button type="button" class="gp-tab ${gpState.minScore === "3.25" ? "active" : ""}" data-gp-score="3.25">≥ 3.25 精华</button>
              <button type="button" class="gp-tab ${gpState.minScore === "3.5" ? "active rust" : ""}" data-gp-score="3.5">≥ 3.50</button>
              <button type="button" class="gp-tab ${gpState.minScore === "4.0" ? "active rust" : ""}" data-gp-score="4.0">= 4.00</button>
              <button type="button" class="gp-tab ${gpState.minScore === "3.0" ? "active" : ""}" data-gp-score="3.0">全池 ≥ 3.0</button>
            </div>
          </div>

          <div class="gp-row">
            <input type="search" class="gp-input" id="gpLocalSearch" value="${esc(gpState.localSearch)}" placeholder="搜论文标题、核心方法、痛点、审稿局限、迁移思路（如：world model / flow / 灵巧手 / 仿真 / RL / 缓存）..." />
            <select class="gp-select" id="gpAreaSelect" aria-label="按学科领域筛选">
              <option value="">全部 21 个学科领域</option>
              ${areaOptions}
            </select>
            <select class="gp-select" id="gpSubSelect" aria-label="按细分方向筛选">
              <option value="">全部细分方向</option>
              ${subOptions}
            </select>
            <select class="gp-select" id="gpSortSelect" aria-label="排序方式">
              <option value="curated_score" ${gpState.sort === "curated_score" ? "selected" : ""}>排序：精读置顶 + 均分</option>
              <option value="score" ${gpState.sort === "score" ? "selected" : ""}>排序：纯按均分降序</option>
              <option value="soundness" ${gpState.sort === "soundness" ? "selected" : ""}>排序：严谨度 Soundness</option>
              <option value="reviews" ${gpState.sort === "reviews" ? "selected" : ""}>排序：审稿人数最多</option>
            </select>
            ${
              gpState.area || gpState.subDomain || gpState.localSearch || gpState.minScore !== "3.25" || gpState.scope !== "all"
                ? `<button type="button" class="ir-btn ghost" id="gpResetFilters">重置筛选</button>`
                : ""
            }
          </div>

          <details class="gp-area-dist" ${gpState.area ? "open" : ""}>
            <summary>按 ICLR 21 大领域快速点选（点击展开全部分布）</summary>
            <div class="gp-area-chips">
              <button type="button" class="gp-area-chip ${!gpState.area ? "active" : ""}" data-gp-area="">全部领域</button>
              ${areaChips}
            </div>
          </details>
        </section>

        ${
          gpState.lastDeleted
            ? `<div class="gp-undo-bar">
                 <span>已删除：<strong>${esc(gpState.lastDeleted.title)}</strong>（已保存到本地，刷新不恢复）</span>
                 <div style="display:flex;gap:8px;">
                   <button type="button" class="gp-restore-btn" id="gpUndoDelete" data-id="${esc(gpState.lastDeleted.id)}">↩ 撤销删除</button>
                   <button type="button" class="ir-btn ghost" id="gpDismissUndo">关闭提示</button>
                 </div>
               </div>`
            : ""
        }

        ${
          gpState.scope === "deleted" && (c.deleted ?? 0) > 0
            ? `<div class="gp-undo-bar">
                 <span>当前正在查看「已删除回收站」（共 <strong>${c.deleted}</strong> 篇），可逐篇恢复或一键全部恢复。</span>
                 <button type="button" class="gp-restore-btn" id="gpRestoreAll">↩ 全部恢复</button>
               </div>`
            : ""
        }

        <div class="gp-list-meta">
          <span>当前命中 <strong>${ld.total ?? 0}</strong> 篇论文 · 第 <strong>${ld.page ?? 1} / ${ld.total_pages ?? 1}</strong> 页（每页 ${gpState.pageSize} 篇）</span>
          <span>提示：带 <strong style="color:#8c5209;">★ 深度中文精读</strong> 为逐篇通俗中文深拆，其余论文同样挂载 AC 终审 + 审稿局限原文，可点卡片查看全文</span>
        </div>

        <section class="gp-cards">${cardsHtml}</section>

        ${
          (ld.total_pages || 1) > 1
            ? `
        <div class="gp-pager">
          <button type="button" class="ir-btn ghost" id="gpPrevPage" ${ld.page <= 1 ? "disabled" : ""}>← 上一页</button>
          <span class="gp-ratings-raw">第 ${ld.page} / ${ld.total_pages} 页</span>
          <button type="button" class="ir-btn ghost" id="gpNextPage" ${ld.page >= ld.total_pages ? "disabled" : ""}>下一页 →</button>
        </div>`
            : ""
        }
      </div>
    `;

    bindEvents(area);
  }

  function bindEvents(area) {
    area.querySelector("#gpExportStars")?.addEventListener("click", exportStarredMarkdown);

    area.querySelectorAll("[data-gp-quick]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const [sc, ms] = btn.dataset.gpQuick.split(":");
        gpState.scope = sc;
        gpState.minScore = ms;
        gpState.area = "";
        gpState.subDomain = "";
        gpState.page = 1;
        await fetchList();
        renderGoodPapers();
      });
    });

    area.querySelectorAll("[data-gp-book-url]").forEach((btn) => {
      btn.addEventListener("click", () => {
        openReader(btn.dataset.gpBookUrl, btn.dataset.gpBookTitle || "Idea 概览精读");
      });
    });

    area.querySelectorAll("[data-gp-scope]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        gpState.scope = btn.dataset.gpScope;
        gpState.page = 1;
        await fetchList();
        renderGoodPapers();
      });
    });

    area.querySelectorAll("[data-gp-score]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        gpState.minScore = btn.dataset.gpScore;
        gpState.page = 1;
        await fetchList();
        renderGoodPapers();
      });
    });

    area.querySelectorAll("[data-gp-area]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        gpState.area = btn.dataset.gpArea;
        gpState.page = 1;
        await fetchList();
        renderGoodPapers();
      });
    });

    area.querySelector("#gpAreaSelect")?.addEventListener("change", async (e) => {
      gpState.area = e.target.value;
      gpState.page = 1;
      await fetchList();
      renderGoodPapers();
    });

    area.querySelector("#gpSubSelect")?.addEventListener("change", async (e) => {
      gpState.subDomain = e.target.value;
      gpState.page = 1;
      await fetchList();
      renderGoodPapers();
    });

    area.querySelector("#gpSortSelect")?.addEventListener("change", async (e) => {
      gpState.sort = e.target.value;
      gpState.page = 1;
      await fetchList();
      renderGoodPapers();
    });

    area.querySelector("#gpResetFilters")?.addEventListener("click", async () => {
      gpState.scope = "all";
      gpState.area = "";
      gpState.subDomain = "";
      gpState.minScore = "3.25";
      gpState.localSearch = "";
      gpState.page = 1;
      await fetchList();
      renderGoodPapers();
    });

    const searchInput = area.querySelector("#gpLocalSearch");
    if (searchInput) {
      searchInput.addEventListener("input", (e) => {
        gpState.localSearch = e.target.value;
        gpState.page = 1;
        clearTimeout(gpState.searchTimer);
        gpState.searchTimer = setTimeout(async () => {
          await fetchList();
          renderGoodPapers();
          const inp = gpState.mountedArea?.querySelector("#gpLocalSearch");
          if (inp) {
            inp.focus();
            inp.setSelectionRange(inp.value.length, inp.value.length);
          }
        }, 260);
      });
    }

    area.querySelectorAll("[data-gp-detail]").forEach((btn) => {
      btn.addEventListener("click", () => openPaperDetailDrawer(btn.dataset.gpDetail));
    });

    area.querySelectorAll("[data-gp-star]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const on = toggleStar(btn.dataset.gpStar);
        toast(on ? "已加入灵感收藏夹" : "已取消灵感收藏");
        renderGoodPapers();
      });
    });

    area.querySelectorAll("[data-gp-delete]").forEach((btn) => {
      btn.addEventListener("click", () => {
        deletePaperById(btn.dataset.gpDelete, btn.dataset.gpTitle || "", false);
      });
    });

    area.querySelectorAll("[data-gp-restore]").forEach((btn) => {
      btn.addEventListener("click", () => {
        restorePaperById(btn.dataset.gpRestore, false);
      });
    });

    area.querySelector("#gpUndoDelete")?.addEventListener("click", (ev) => {
      restorePaperById(ev.currentTarget.dataset.id, false);
    });

    area.querySelector("#gpDismissUndo")?.addEventListener("click", () => {
      gpState.lastDeleted = null;
      renderGoodPapers();
    });

    area.querySelector("#gpRestoreAll")?.addEventListener("click", () => {
      restorePaperById(null, true);
    });

    area.querySelector("#gpPrevPage")?.addEventListener("click", async () => {
      if (gpState.page > 1) {
        gpState.page -= 1;
        await fetchList();
        renderGoodPapers();
        window.scrollTo({ top: 240, behavior: "smooth" });
      }
    });

    area.querySelector("#gpNextPage")?.addEventListener("click", async () => {
      const tp = gpState.listData?.total_pages || 1;
      if (gpState.page < tp) {
        gpState.page += 1;
        await fetchList();
        renderGoodPapers();
        window.scrollTo({ top: 240, behavior: "smooth" });
      }
    });
  }

  async function mountGoodPapers(area, globalSearch = "") {
    gpState.mountedArea = area;
    const gq = (globalSearch || "").trim();
    const globalChanged = gq !== gpState.globalSearch;
    gpState.globalSearch = gq;
    if (globalChanged) gpState.page = 1;

    if (!gpState.stats) {
      area.innerHTML = `<div class="loading-state">正在加载 ICLR 2027 全量高分中稿论文库...</div>`;
      await fetchStats();
    }
    if (!gpState.listData || globalChanged) {
      await fetchList();
    }
    renderGoodPapers();
  }

  // Prefetch badge count on page boot
  fetchStats().catch(() => {});

  window.mountGoodPapers = mountGoodPapers;
})();
