/*
 * Google Colab 页面 DOM / Shadow DOM 状态探测与安全交互辅助脚本。
 * 注入到 window.__COLAB_GRABBER__，供本地 Python CDP 守护程序按需调用。
 *
 * 安全原则：
 * 1. 遇到登录页或任何 reCAPTCHA / 人机验证，立即返回对应状态并暂停，绝不尝试点击或绕过。
 * 2. 遇到“无法连接到 GPU 后端”等弹窗时，绝不点击“不使用 GPU 连接 / Connect without GPU”或付费/升级按钮。
 */
(() => {
  if (window.__COLAB_GRABBER__ && window.__COLAB_GRABBER__.version === "1.0.0") {
    return { ok: true, version: "1.0.0", reused: true };
  }

  function norm(text) {
    return String(text || "").replace(/\s+/g, " ").trim();
  }

  function isVisible(el) {
    if (!el || el.nodeType !== 1) return false;
    try {
      const style = window.getComputedStyle(el);
      if (!style) return false;
      if (style.display === "none" || style.visibility === "hidden" || parseFloat(style.opacity || "1") === 0) {
        return false;
      }
      const rect = el.getBoundingClientRect();
      return rect.width > 0 && rect.height > 0;
    } catch (_) {
      return false;
    }
  }

  function walkElements(root, out = [], depth = 0) {
    if (!root || depth > 14) return out;
    if (root.shadowRoot) {
      walkElements(root.shadowRoot, out, depth + 1);
    }
    const nodes = root.querySelectorAll ? root.querySelectorAll("*") : [];
    for (const el of nodes) {
      out.push(el);
      if (el.shadowRoot) {
        walkElements(el.shadowRoot, out, depth + 1);
      }
    }
    return out;
  }

  function deepText(el, depth = 0) {
    if (!el || depth > 10) return "";
    let parts = [];
    if (el.nodeType === 3) {
      const t = norm(el.textContent);
      if (t) parts.push(t);
      return parts.join(" ");
    }
    if (el.nodeType !== 1) return "";
    try {
      const style = window.getComputedStyle(el);
      if (style && (style.display === "none" || style.visibility === "hidden")) {
        return "";
      }
    } catch (_) {}
    if (el.shadowRoot) {
      for (const ch of el.shadowRoot.childNodes) {
        const s = deepText(ch, depth + 1);
        if (s) parts.push(s);
      }
    }
    for (const ch of el.childNodes) {
      const s = deepText(ch, depth + 1);
      if (s) parts.push(s);
    }
    return norm(parts.join(" "));
  }

  function findVisibleDialogs(allEls) {
    const dialogs = [];
    const seen = new Set();
    for (const el of allEls) {
      const tag = (el.tagName || "").toLowerCase();
      const role = (el.getAttribute && el.getAttribute("role")) || "";
      const isDialogTag =
        tag === "mwc-dialog" ||
        tag === "md-dialog" ||
        tag === "paper-dialog" ||
        tag === "colab-dialog" ||
        tag === "dialog" ||
        role === "dialog" ||
        role === "alertdialog";
      if (!isDialogTag) continue;
      if ((tag === "mwc-dialog" || tag === "md-dialog" || tag === "dialog") && !el.hasAttribute("open")) {
        continue;
      }
      if (!isVisible(el)) continue;
      const text = deepText(el);
      if (!text || seen.has(text)) continue;
      seen.add(text);
      dialogs.push({ el, tag, text });
    }
    return dialogs;
  }

  function findClickableButtons(rootEl) {
    const inside = walkElements(rootEl, [rootEl]);
    const btns = [];
    for (const el of inside) {
      const tag = (el.tagName || "").toLowerCase();
      const role = (el.getAttribute && el.getAttribute("role")) || "";
      const isBtn =
        tag === "button" ||
        tag === "md-text-button" ||
        tag === "md-filled-button" ||
        tag === "md-outlined-button" ||
        tag === "mwc-button" ||
        tag === "paper-button" ||
        role === "button";
      if (!isBtn || !isVisible(el)) continue;
      const label = norm(
        deepText(el) ||
          (el.getAttribute && (el.getAttribute("aria-label") || el.getAttribute("title"))) ||
          ""
      );
      if (label) {
        btns.push({ el, label });
      }
    }
    return btns;
  }

  function hasCaptcha(allEls, dialogs) {
    for (const el of allEls) {
      const tag = (el.tagName || "").toLowerCase();
      if (tag === "iframe" && isVisible(el)) {
        const src = (el.getAttribute("src") || "").toLowerCase();
        const title = (el.getAttribute("title") || "").toLowerCase();
        if (
          src.includes("recaptcha") ||
          src.includes("google.com/recaptcha") ||
          title.includes("recaptcha") ||
          title.includes("captcha")
        ) {
          return "检测到可见的 reCAPTCHA 验证框";
        }
      }
    }
    for (const d of dialogs) {
      const t = d.text.toLowerCase();
      if (
        t.includes("recaptcha") ||
        t.includes("i'm not a robot") ||
        t.includes("verify you are human") ||
        t.includes("人机身份验证") ||
        t.includes("您不是机器人") ||
        t.includes("验证码")
      ) {
        return d.text.slice(0, 160);
      }
    }
    return "";
  }

  function classifyDialog(text) {
    const low = text.toLowerCase();
    if (
      low.includes("not authored by google") ||
      text.includes("并非由 Google 编写") ||
      text.includes("不是由 Google 编写")
    ) {
      return "third_party_warning_dialog";
    }
    if (
      low.includes("usage limit") ||
      low.includes("compute unit") ||
      low.includes("exceeded") ||
      text.includes("使用量限制") ||
      text.includes("计算单元") ||
      text.includes("配额")
    ) {
      return "usage_limit_dialog";
    }
    if (
      low.includes("cannot connect to gpu") ||
      low.includes("unable to connect") ||
      low.includes("no gpu") ||
      low.includes("gpu backend") ||
      low.includes("runtime disconnected") ||
      low.includes("disconnected") ||
      low.includes("busy") ||
      low.includes("queue") ||
      low.includes("unavailable") ||
      low.includes("could not assign") ||
      text.includes("无法连接到 GPU") ||
      text.includes("无法连接") ||
      text.includes("暂时没有可用") ||
      text.includes("后端") ||
      text.includes("已断开") ||
      text.includes("排队") ||
      text.includes("繁忙") ||
      text.includes("连接失败")
    ) {
      return "gpu_unavailable_dialog";
    }
    return "other_dialog";
  }

  function inspectConnectWidget(allEls) {
    let widget = null;
    for (const el of allEls) {
      if ((el.tagName || "").toLowerCase() === "colab-connect-button") {
        widget = el;
        break;
      }
    }
    if (!widget) {
      return { found: false, text: "", aria: "", buttons: [] };
    }
    const text = deepText(widget);
    const subEls = walkElements(widget, [widget]);
    const arias = [];
    for (const e of subEls) {
      if (!e.getAttribute) continue;
      for (const attr of ["aria-label", "title", "tooltip"]) {
        const v = norm(e.getAttribute(attr));
        if (v) arias.push(v);
      }
    }
    const uniqueAria = Array.from(new Set(arias)).join(" | ");
    const buttons = findClickableButtons(widget);
    return { found: true, widget, text, aria: uniqueAria, buttons };
  }

  function countRunningCells(allEls) {
    let totalCodeCells = 0;
    let runningCells = 0;
    for (const el of allEls) {
      const cls = el.classList;
      if (cls && cls.contains("cell") && cls.contains("code")) {
        totalCodeCells += 1;
        if (cls.contains("running") || cls.contains("pending")) {
          runningCells += 1;
        }
      }
      if ((el.tagName || "").toLowerCase() === "colab-run-button") {
        const lbl = norm(
          (el.getAttribute && (el.getAttribute("aria-label") || el.getAttribute("title"))) ||
            deepText(el)
        ).toLowerCase();
        if (lbl.includes("interrupt") || lbl.includes("中断") || lbl.includes("停止执行")) {
          runningCells += 1;
        }
      }
    }
    return { totalCodeCells, runningCells };
  }

  function inspect() {
    const href = String(window.location.href || "");
    const title = String(document.title || "");

    if (href.includes("accounts.google.com")) {
      return {
        state: "login_required",
        url: href,
        title,
        detail: "当前位于 Google 登录页，请先在浏览器完成登录",
      };
    }

    const allEls = walkElements(document);
    const dialogs = findVisibleDialogs(allEls);

    const captchaReason = hasCaptcha(allEls, dialogs);
    if (captchaReason) {
      return {
        state: "captcha_required",
        url: href,
        title,
        detail: captchaReason,
      };
    }

    // 检查是否停留在未登录提示（右上角“登录 / Sign in”且无连接按钮）
    const connectInfo = inspectConnectWidget(allEls);
    if (!connectInfo.found) {
      const bodyText = norm(document.body ? document.body.innerText : "").slice(0, 600);
      if (bodyText.includes("Sign in") || bodyText.includes("登录")) {
        return {
          state: "login_required",
          url: href,
          title,
          detail: "未检测到 Colab 连接栏，可能需要先登录 Google 账号或打开具体 Notebook",
        };
      }
      return {
        state: "loading",
        url: href,
        title,
        detail: "Colab 页面仍在加载中（尚未出现连接控件）",
      };
    }

    // 优先检查重要模态弹窗
    for (const d of dialogs) {
      const kind = classifyDialog(d.text);
      if (kind !== "other_dialog") {
        return {
          state: kind,
          url: href,
          title,
          detail: d.text.slice(0, 220),
          dialogButtons: findClickableButtons(d.el).map((b) => b.label),
          connectText: connectInfo.text,
          connectAria: connectInfo.aria,
        };
      }
    }

    const combined = `${connectInfo.text} ${connectInfo.aria}`;
    const low = combined.toLowerCase();
    const cellStats = countRunningCells(allEls);

    // 正在连接/分配/初始化
    if (
      low.includes("connecting") ||
      low.includes("allocating") ||
      low.includes("initializing") ||
      low.includes("reconnecting") ||
      low.includes("queued") ||
      combined.includes("正在连接") ||
      combined.includes("正在分配") ||
      combined.includes("正在初始化") ||
      combined.includes("正在重新连接") ||
      combined.includes("排队")
    ) {
      return {
        state: "connecting",
        url: href,
        title,
        detail: norm(combined).slice(0, 180),
        connectText: connectInfo.text,
        connectAria: connectInfo.aria,
        ...cellStats,
      };
    }

    // 已连接判断：Colab 连上后顶栏会出现“已连接 / Connected to”或 RAM / 磁盘 (Disk) / GPU 资源条
    const isExplicitlyConnected =
      (combined.includes("已连接") && !combined.includes("未连接") && !combined.includes("断开")) ||
      (/\bconnected\b/i.test(combined) &&
        !/\b(disconnected|not connected|cannot connect|unable to connect)\b/i.test(low));

    const hasMetrics =
      isExplicitlyConnected ||
      (combined.includes("RAM") && (combined.includes("磁盘") || low.includes("disk"))) ||
      low.includes("gpu ram") ||
      low.includes("system ram") ||
      combined.includes("系统 RAM") ||
      /\b(a100|h100|l4|t4|v100|p100|tpu)\b/i.test(combined);

    const hasDisconnectedWord =
      !isExplicitlyConnected &&
      (/\b(connect|reconnect)\b/i.test(connectInfo.text) ||
        connectInfo.text === "连接" ||
        connectInfo.text === "重新连接" ||
        connectInfo.text.includes("连接到新的运行时") ||
        connectInfo.text.includes("重新连接"));

    if (hasMetrics && !hasDisconnectedWord) {
      return {
        state: "connected",
        url: href,
        title,
        detail: norm(combined).slice(0, 200),
        connectText: connectInfo.text,
        connectAria: connectInfo.aria,
        ...cellStats,
      };
    }

    if (
      hasDisconnectedWord ||
      low.includes("connect to a hosted runtime") ||
      combined.includes("连接到托管") ||
      combined.includes("连接")
    ) {
      return {
        state: "disconnected",
        url: href,
        title,
        detail: norm(combined).slice(0, 180),
        connectText: connectInfo.text,
        connectAria: connectInfo.aria,
        ...cellStats,
      };
    }

    return {
      state: "unknown",
      url: href,
      title,
      detail: norm(combined).slice(0, 200),
      connectText: connectInfo.text,
      connectAria: connectInfo.aria,
      ...cellStats,
    };
  }

  function clickConnect() {
    const allEls = walkElements(document);
    const info = inspectConnectWidget(allEls);
    if (!info.found) {
      return { ok: false, reason: "未找到 colab-connect-button" };
    }
    // 优先点击 Shadow DOM 内部的 #connect 组件内的真实原生 <button> / <md-text-button>，避免点到右侧下拉箭头
    const inner = walkElements(info.widget, [info.widget]);
    for (const el of inner) {
      const id = (el.id || "").toLowerCase();
      if ((id === "connect" || id.includes("connect-button")) && isVisible(el)) {
        const sub = walkElements(el, []);
        for (const s of sub) {
          const stag = (s.tagName || "").toLowerCase();
          if ((stag === "button" || stag === "md-text-button") && isVisible(s)) {
            s.click();
            return { ok: true, clicked: `${id}->${stag}`, text: deepText(el) };
          }
        }
        el.click();
        return { ok: true, clicked: id || el.tagName, text: deepText(el) };
      }
    }
    for (const b of info.buttons) {
      const l = b.label.toLowerCase();
      if (
        l.includes("connect") ||
        b.label.includes("连接") ||
        b.label.includes("重连")
      ) {
        b.el.click();
        return { ok: true, clicked: b.label };
      }
    }
    if (info.buttons.length > 0) {
      info.buttons[0].el.click();
      return { ok: true, clicked: info.buttons[0].label, fallback: true };
    }
    return { ok: false, reason: "连接组件内未找到可点击按钮" };
  }

  function dismissDialogSafe(allowRunAnyway = false) {
    const allEls = walkElements(document);
    const dialogs = findVisibleDialogs(allEls);
    if (!dialogs.length) {
      return { ok: false, reason: "当前无可见弹窗" };
    }

    const forbidden = [
      "without gpu",
      "without a gpu",
      "不使用 gpu",
      "不使用gpu",
      "仅使用 cpu",
      "upgrade",
      "升级",
      "purchase",
      "购买",
      "subscribe",
      "订阅",
      "disconnect and delete",
      "断开连接并删除",
      "manage sessions",
      "管理会话",
    ];

    const safeClose = [
      "取消",
      "cancel",
      "关闭",
      "close",
      "确定",
      "ok",
      "知道了",
      "got it",
      "dismiss",
    ];

    for (const d of dialogs) {
      const kind = classifyDialog(d.text);
      const btns = findClickableButtons(d.el);
      if (kind === "third_party_warning_dialog" && allowRunAnyway) {
        for (const b of btns) {
          const low = b.label.toLowerCase();
          if (low.includes("run anyway") || b.label.includes("仍然运行")) {
            b.el.click();
            return { ok: true, action: "run_anyway", clicked: b.label };
          }
        }
      }

      // 寻找最安全的关闭/取消按钮，坚决避开 forbidden 列表
      for (const kw of safeClose) {
        for (const b of btns) {
          const low = b.label.toLowerCase();
          if (forbidden.some((bad) => low.includes(bad))) continue;
          if (low === kw || low.includes(kw)) {
            b.el.click();
            return { ok: true, action: "dismiss", kind, clicked: b.label };
          }
        }
      }
    }
    return {
      ok: false,
      reason: "弹窗内未匹配到安全关闭按钮（已跳过高风险按钮防降级）",
      dialogs: dialogs.map((d) => ({
        text: d.text.slice(0, 120),
        buttons: findClickableButtons(d.el).map((b) => b.label),
      })),
    };
  }

  function runCellsByIndex(indices) {
    const allEls = walkElements(document);
    const codeCells = allEls.filter(
      (el) => el.classList && el.classList.contains("cell") && el.classList.contains("code")
    );
    const triggered = [];
    const missing = [];
    for (const idx of indices) {
      const cell = codeCells[idx];
      if (!cell) {
        missing.push(idx);
        continue;
      }
      cell.scrollIntoView({ behavior: "instant", block: "center" });
      const inner = walkElements(cell, [cell]);
      let clicked = false;
      for (const el of inner) {
        if ((el.tagName || "").toLowerCase() === "colab-run-button") {
          const btns = findClickableButtons(el);
          if (btns.length > 0) {
            btns[0].el.click();
            clicked = true;
            break;
          }
          el.click();
          clicked = true;
          break;
        }
      }
      if (clicked) {
        triggered.push(idx);
      } else {
        missing.push(idx);
      }
    }
    return {
      ok: triggered.length > 0,
      totalCodeCells: codeCells.length,
      triggered,
      missing,
    };
  }

  function gentleKeepAlive() {
    // 温和页面活动：仅读取连接栏并轻触发一次无副作用事件，不强行改写页面内容
    try {
      const btn = document.querySelector("colab-connect-button");
      if (btn) {
        btn.dispatchEvent(new MouseEvent("mousemove", { bubbles: true, cancelable: true }));
      }
      return { ok: true, ts: Date.now() };
    } catch (err) {
      return { ok: false, error: String(err) };
    }
  }

  window.__COLAB_GRABBER__ = {
    version: "1.0.0",
    inspect,
    clickConnect,
    dismissDialogSafe,
    runCellsByIndex,
    gentleKeepAlive,
  };
  return { ok: true, version: "1.0.0", reused: false };
})();
