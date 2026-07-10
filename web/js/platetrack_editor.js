// PlateTrack correctable editor widget (M2).
//
// Adds a scrub/pin editor to the Planar Track node:
//   - scrub the tracked result frame by frame (images streamed from the
//     /platetrack/frame route, cached server-side by the node);
//   - drag a corner at a bad frame to pin it (Mocha-style hard keyframe);
//   - a confidence heat-strip + keyframe diamonds make drift findable.
//
// The editor is a thin view over the hidden `track_ui` STRING widget: pins are
// written there as {"keyframes": {"<frame>": [[x,y]x4]}} (plate pixels, corner
// order TL,TR,BR,BL). Editing it dirties the node, so the next Queue re-tracks
// with the new pin — "re-track = re-queue". Per-frame tracked corners and
// confidence arrive back via the node's `ui` output in onExecuted.

import { app } from "../../../scripts/app.js";
import { api } from "../../../scripts/api.js";

const TIMELINE_H = 30; // px, bottom heat-strip
const GRAPH_H = 24; // px, confidence line-plot lane above the heat-strip
const HANDLE_R = 7; // px, corner grab radius
const IMG_CACHE_MAX = 60; // client-side scrub frames

function confColor(c) {
  if (c >= 0.6) return "rgb(80,220,80)";
  if (c >= 0.3) return "rgb(255,210,60)";
  return "rgb(255,70,70)";
}

function hideWidget(node, widget) {
  // Collapse the raw JSON textarea; its value still serializes into the
  // workflow + prompt (persistence is by value, not display type).
  if (!widget || widget.type === "hidden") return;
  widget.origType = widget.type;
  widget.origComputeSize = widget.computeSize;
  widget.computeSize = () => [0, -4];
  widget.type = "hidden";
  if (widget.inputEl) widget.inputEl.style.display = "none";
}

class PlateTrackEditor {
  constructor(node) {
    this.node = node;
    this.state = null; // last summary from onExecuted
    this.pins = {}; // frame -> [[x,y]x4] (mirror of track_ui.keyframes)
    this.cur = 0;
    this.drag = null; // {corner: idx}
    this.imgCache = new Map(); // "frame|token" -> HTMLImageElement
    this.imgOrder = [];
    this._raf = 0;

    this.uiWidget = node.widgets?.find((w) => w.name === "track_ui");
    hideWidget(node, this.uiWidget);

    this._build();
    this.syncFromWidget();
    this.requestDraw();
  }

  static attach(node) {
    if (node.ptEditor) return;
    node.ptEditor = new PlateTrackEditor(node);
  }

  // ---- DOM ---------------------------------------------------------------

  _build() {
    const root = document.createElement("div");
    root.style.cssText =
      "display:flex;flex-direction:column;width:100%;height:100%;" +
      "box-sizing:border-box;font-family:sans-serif;font-size:11px;color:#ddd;";

    const bar = document.createElement("div");
    bar.style.cssText =
      "display:flex;align-items:center;gap:4px;padding:2px 2px 4px;flex:0 0 auto;";

    const mkBtn = (label, title, onClick) => {
      const b = document.createElement("button");
      b.textContent = label;
      b.title = title;
      b.style.cssText =
        "cursor:pointer;background:#333;color:#ddd;border:1px solid #555;" +
        "border-radius:3px;padding:1px 6px;font-size:11px;line-height:16px;";
      b.addEventListener("click", (e) => {
        e.stopPropagation();
        onClick();
      });
      // Keep clicks/drags from panning the graph canvas underneath.
      b.addEventListener("pointerdown", (e) => e.stopPropagation());
      return b;
    };

    this.btnPrev = mkBtn("◀", "Previous frame", () => this.step(-1));
    this.btnNext = mkBtn("▶", "Next frame", () => this.step(1));
    this.lbl = document.createElement("span");
    this.lbl.style.cssText = "min-width:96px;text-align:center;";
    this.btnPin = mkBtn("⬥ Delete pin", "Remove the keyframe at this frame", () =>
      this.deletePin()
    );
    this.btnWorst = mkBtn(
      "⚠ Worst",
      "Jump to the lowest-confidence frame; click again for the next worst",
      () => this.jumpToWorst()
    );

    bar.append(this.btnPrev, this.btnNext, this.lbl, this.btnWorst, this.btnPin);

    this.canvas = document.createElement("canvas");
    this.canvas.style.cssText =
      "flex:1 1 auto;width:100%;min-height:0;display:block;" +
      "background:#1a1a1a;border-radius:3px;outline:none;cursor:crosshair;";
    this.canvas.tabIndex = 0;

    root.append(bar, this.canvas);
    this.root = root;

    const widget = this.node.addDOMWidget("platetrack_editor", "platetrack", root, {
      serialize: false,
      hideOnZoom: false,
    });
    widget.computeSize = (w) => [w, 300 + GRAPH_H];
    this.widget = widget;

    this._wireEvents();

    // Redraw crisply whenever the canvas gets laid out or the node is resized.
    if (typeof ResizeObserver !== "undefined") {
      this._ro = new ResizeObserver(() => this.requestDraw());
      this._ro.observe(this.canvas);
    }
  }

  _wireEvents() {
    const c = this.canvas;
    const stop = (e) => e.stopPropagation();
    c.addEventListener("pointerdown", (e) => {
      stop(e);
      c.focus();
      this._onDown(e);
    });
    c.addEventListener("pointermove", (e) => this._onMove(e));
    window.addEventListener("pointerup", (e) => this._onUp(e));
    c.addEventListener("wheel", (e) => {
      // Wheel over the timeline scrubs; elsewhere let the graph zoom.
      if (this._region(this._pos(e)) === "timeline") {
        e.preventDefault();
        stop(e);
        this.step(e.deltaY > 0 ? 1 : -1);
      }
    });
    c.addEventListener("keydown", (e) => {
      if (e.key === "ArrowLeft") {
        this.step(-1);
        stop(e);
      } else if (e.key === "ArrowRight") {
        this.step(1);
        stop(e);
      }
    });
  }

  // ---- state sync --------------------------------------------------------

  syncFromWidget() {
    // Restore pins from the track_ui JSON (workflow reload / manual edits).
    this.pins = {};
    try {
      const ui = JSON.parse(this.uiWidget?.value || "{}");
      for (const [k, v] of Object.entries(ui.keyframes || {})) this.pins[+k] = v;
    } catch (_) {
      /* leave pins empty on malformed JSON */
    }
    this.requestDraw();
  }

  writeTrackUi() {
    if (!this.uiWidget) return;
    let ui = {};
    try {
      ui = JSON.parse(this.uiWidget.value || "{}");
    } catch (_) {
      ui = {};
    }
    ui.keyframes = {};
    for (const [k, v] of Object.entries(this.pins)) {
      ui.keyframes[k] = v.map((p) => [Math.round(p[0] * 10) / 10, Math.round(p[1] * 10) / 10]);
    }
    const text = JSON.stringify(ui);
    this.uiWidget.value = text;
    if (this.uiWidget.inputEl) this.uiWidget.inputEl.value = text;
    this.uiWidget.callback?.(text);
    this.node.setDirtyCanvas?.(true, true);
  }

  onExecuted(message) {
    const payload = message?.platetrack?.[0];
    if (!payload) return;
    try {
      this.state = typeof payload === "string" ? JSON.parse(payload) : payload;
    } catch (_) {
      return;
    }
    // Tracker is authoritative about which frames are pinned; drop stale local
    // pins that didn't survive (e.g. cleared out of band).
    const kept = new Set((this.state.keyframes || []).map(Number));
    for (const k of Object.keys(this.pins)) if (!kept.has(+k)) delete this.pins[+k];
    this.cur = Math.min(this.cur, this.state.frame_count - 1);
    this._worstCycle = 0; // fresh track result -> restart the worst-frame tour
    this.loadFrame(this.cur);
    this.requestDraw();
  }

  // ---- frames ------------------------------------------------------------

  frameKey(f) {
    return `${f}|${this.state?.token || 0}`;
  }

  loadFrame(f) {
    if (!this.state || f < 0 || f >= this.state.frame_count) return null;
    const key = this.frameKey(f);
    let img = this.imgCache.get(key);
    if (img) return img.complete ? img : null;
    img = new Image();
    img.onload = () => this.requestDraw();
    img.src = api.apiURL(
      `/platetrack/frame?node=${encodeURIComponent(this.node.id)}&i=${f}&v=${this.state.token}`
    );
    this.imgCache.set(key, img);
    this.imgOrder.push(key);
    while (this.imgOrder.length > IMG_CACHE_MAX) {
      this.imgCache.delete(this.imgOrder.shift());
    }
    return null;
  }

  // ---- interaction -------------------------------------------------------

  cornersAt(f) {
    if (this.pins[f]) return this.pins[f];
    if (this.state?.corners?.[f]) return this.state.corners[f];
    return null;
  }

  step(d) {
    if (!this.state) return;
    this.cur = Math.max(0, Math.min(this.state.frame_count - 1, this.cur + d));
    this.loadFrame(this.cur);
    this.loadFrame(this.cur + 1);
    this.loadFrame(this.cur - 1);
    this.requestDraw();
  }

  scrubTo(x) {
    if (!this.state) return;
    const g = this._geom();
    const t = Math.max(0, Math.min(1, (x - g.pad) / (g.w - 2 * g.pad)));
    this.step(Math.round(t * (this.state.frame_count - 1)) - this.cur);
  }

  _onDown(e) {
    const p = this._pos(e);
    if (this._region(p) === "timeline") {
      this.drag = { kind: "scrub" };
      this.scrubTo(p.x);
      return;
    }
    // corner grab in the frame view
    const corners = this.cornersAt(this.cur);
    if (!corners || !this.state) return;
    const g = this._geom();
    for (let i = 0; i < 4; i++) {
      const cx = g.ox + corners[i][0] * g.k;
      const cy = g.oy + corners[i][1] * g.k;
      if (Math.hypot(p.x - cx, p.y - cy) <= HANDLE_R + 3) {
        // Start a pin at this frame from the currently displayed quad.
        this.pins[this.cur] = corners.map((q) => q.slice());
        this.drag = { kind: "corner", i };
        this.requestDraw();
        return;
      }
    }
  }

  _onMove(e) {
    if (!this.drag) return;
    const p = this._pos(e);
    if (this.drag.kind === "scrub") {
      this.scrubTo(p.x);
      return;
    }
    const g = this._geom();
    const px = (p.x - g.ox) / g.k;
    const py = (p.y - g.oy) / g.k;
    this.pins[this.cur][this.drag.i] = [px, py];
    this.requestDraw();
  }

  _onUp() {
    if (this.drag?.kind === "corner") this.writeTrackUi();
    this.drag = null;
  }

  deletePin() {
    if (this.pins[this.cur] !== undefined) {
      delete this.pins[this.cur];
      this.writeTrackUi();
      this.requestDraw();
    }
  }

  jumpToWorst() {
    // Triage tour: frames sorted by ascending confidence, skipping frames the
    // user has already pinned; each click advances to the next-worst.
    const conf = this.state?.confidence;
    if (!conf?.length) return;
    const order = conf
      .map((c, f) => [c, f])
      .filter(([, f]) => this.pins[f] === undefined)
      .sort((a, b) => a[0] - b[0]);
    if (!order.length) return;
    const [, frame] = order[(this._worstCycle || 0) % order.length];
    this._worstCycle = (this._worstCycle || 0) + 1;
    this.step(frame - this.cur);
  }

  // ---- geometry ----------------------------------------------------------

  _pos(e) {
    // getBoundingClientRect() is in visual (post-CSS-transform) pixels, but
    // _geom()/drawing work in the canvas's own clientWidth/Height space —
    // LiteGraph applies a scale() transform to DOM widgets when the graph is
    // zoomed, so the two spaces only match at 100% graph zoom. Rescale so
    // corner hit-testing and scrubbing stay accurate at any zoom level.
    const r = this.canvas.getBoundingClientRect();
    const sx = r.width ? this.canvas.clientWidth / r.width : 1;
    const sy = r.height ? this.canvas.clientHeight / r.height : 1;
    return { x: (e.clientX - r.left) * sx, y: (e.clientY - r.top) * sy };
  }

  _region(p) {
    const g = this._geom();
    return p.y >= g.viewH ? "timeline" : "view";
  }

  _geom() {
    const w = this.canvas.clientWidth || 1;
    const h = this.canvas.clientHeight || 1;
    const viewH = h - TIMELINE_H - GRAPH_H;
    let k = 1,
      ox = 0,
      oy = 0;
    if (this.state) {
      const [pw, ph] = this.state.plate_size;
      k = Math.min(w / pw, viewH / ph);
      ox = (w - pw * k) / 2;
      oy = (viewH - ph * k) / 2;
    }
    return { w, h, viewH, k, ox, oy, pad: 8 };
  }

  // ---- rendering ---------------------------------------------------------

  requestDraw() {
    if (this._raf) return;
    this._raf = requestAnimationFrame(() => {
      this._raf = 0;
      this._draw();
    });
  }

  _draw() {
    const c = this.canvas;
    const dpr = window.devicePixelRatio || 1;
    const cw = c.clientWidth || 1;
    const ch = c.clientHeight || 1;
    if (c.width !== Math.round(cw * dpr) || c.height !== Math.round(ch * dpr)) {
      c.width = Math.round(cw * dpr);
      c.height = Math.round(ch * dpr);
    }
    const ctx = c.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cw, ch);

    if (!this.state) {
      ctx.fillStyle = "#888";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText("Queue the tracker to scrub and pin", cw / 2, (ch - TIMELINE_H - GRAPH_H) / 2);
      return;
    }

    const g = this._geom();

    // frame image
    const img = this.loadFrame(this.cur);
    if (img) {
      const [pw, ph] = this.state.plate_size;
      ctx.drawImage(img, g.ox, g.oy, pw * g.k, ph * g.k);
    } else {
      ctx.fillStyle = "#222";
      ctx.fillRect(g.ox, g.oy, this.state.plate_size[0] * g.k, this.state.plate_size[1] * g.k);
      ctx.fillStyle = "#666";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText("loading…", cw / 2, g.viewH / 2);
    }

    this._drawQuad(ctx, g);
    this._drawTimeline(ctx, g);
    this._updateLabel();
  }

  _drawQuad(ctx, g) {
    const corners = this.cornersAt(this.cur);
    if (!corners) return;
    const pinned = this.pins[this.cur] !== undefined;
    const conf = this.state.confidence?.[this.cur] ?? 1;
    const color = pinned ? "rgb(255,255,255)" : confColor(conf);

    ctx.lineWidth = 1.5;
    ctx.strokeStyle = color;
    ctx.beginPath();
    for (let i = 0; i < 4; i++) {
      const x = g.ox + corners[i][0] * g.k;
      const y = g.oy + corners[i][1] * g.k;
      i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
    }
    ctx.closePath();
    ctx.stroke();

    for (let i = 0; i < 4; i++) {
      const x = g.ox + corners[i][0] * g.k;
      const y = g.oy + corners[i][1] * g.k;
      ctx.fillStyle = color;
      ctx.fillRect(x - HANDLE_R / 2, y - HANDLE_R / 2, HANDLE_R, HANDLE_R);
    }
  }

  _drawTimeline(ctx, g) {
    const n = this.state.frame_count;
    const y0 = g.viewH;
    const trackW = g.w - 2 * g.pad;
    const barW = Math.max(1, trackW / n);

    ctx.fillStyle = "#111";
    ctx.fillRect(0, y0, g.w, GRAPH_H + TIMELINE_H);

    this._drawConfGraph(ctx, g, y0, trackW, n);
    const stripTop = y0 + GRAPH_H;

    // confidence heat-strip
    const stripY = stripTop + 12;
    const stripH = TIMELINE_H - 16;
    for (let f = 0; f < n; f++) {
      ctx.fillStyle = confColor(this.state.confidence?.[f] ?? 1);
      ctx.fillRect(g.pad + (f / n) * trackW, stripY, Math.ceil(barW), stripH);
    }

    // reference frame tick
    const refX = g.pad + (this.state.reference_frame / (n - 1 || 1)) * trackW;
    ctx.strokeStyle = "#4af";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(refX, stripY);
    ctx.lineTo(refX, stripY + stripH);
    ctx.stroke();

    // keyframe diamonds
    ctx.fillStyle = "#fff";
    for (const k of Object.keys(this.pins)) {
      const x = g.pad + (+k / (n - 1 || 1)) * trackW;
      ctx.beginPath();
      ctx.moveTo(x, stripTop + 2);
      ctx.lineTo(x + 4, stripTop + 6);
      ctx.lineTo(x, stripTop + 10);
      ctx.lineTo(x - 4, stripTop + 6);
      ctx.closePath();
      ctx.fill();
    }

    // playhead across graph lane + strip
    const px = g.pad + (this.cur / (n - 1 || 1)) * trackW;
    ctx.strokeStyle = "#fff";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(px, y0);
    ctx.lineTo(px, y0 + GRAPH_H + TIMELINE_H);
    ctx.stroke();
  }

  _drawConfGraph(ctx, g, y0, trackW, n) {
    // Line plot of per-frame confidence (0..1), same x-mapping as the strip.
    const conf = this.state.confidence;
    if (!conf?.length) return;
    const top = y0 + 3;
    const height = GRAPH_H - 6;
    const yOf = (c) => top + (1 - Math.max(0, Math.min(1, c))) * height;
    const xOf = (f) => g.pad + (f / (n - 1 || 1)) * trackW;

    // 0.6 threshold guide (matches the heat-strip's green/yellow cut)
    ctx.strokeStyle = "rgba(255,255,255,0.15)";
    ctx.lineWidth = 1;
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(g.pad, yOf(0.6));
    ctx.lineTo(g.pad + trackW, yOf(0.6));
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.strokeStyle = "#8ac";
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let f = 0; f < n; f++) {
      f ? ctx.lineTo(xOf(f), yOf(conf[f] ?? 1)) : ctx.moveTo(xOf(f), yOf(conf[f] ?? 1));
    }
    ctx.stroke();
  }

  _updateLabel() {
    const conf = this.state.confidence?.[this.cur];
    const pin = this.pins[this.cur] !== undefined ? " ⬥" : "";
    this.lbl.textContent =
      `f ${this.cur}/${this.state.frame_count - 1}` +
      (conf != null ? `  ·  ${conf.toFixed(2)}` : "") +
      pin;
  }
}

app.registerExtension({
  name: "platetrack.editor",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== "PlateTrackPlanar") return;

    const onNodeCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const r = onNodeCreated?.apply(this, arguments);
      PlateTrackEditor.attach(this);
      return r;
    };

    const onExecuted = nodeType.prototype.onExecuted;
    nodeType.prototype.onExecuted = function (message) {
      onExecuted?.apply(this, arguments);
      this.ptEditor?.onExecuted(message);
    };

    const onConfigure = nodeType.prototype.onConfigure;
    nodeType.prototype.onConfigure = function () {
      onConfigure?.apply(this, arguments);
      this.ptEditor?.syncFromWidget();
    };
  },
});
