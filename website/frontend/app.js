(function () {
  "use strict";

  var API_BASE = (window.CADICA_API_BASE || "").replace(/\/+$/, "");

  function $(id) { return document.getElementById(id); }

  function apiUrl(path) { return API_BASE + path; }
  function pct(value, digits) {
    if (value === null || value === undefined || isNaN(value)) return "—";
    return (Number(value) * 100).toFixed(digits === undefined ? 1 : digits) + "%";
  }
  function num(value, digits) {
    if (value === null || value === undefined || isNaN(value)) return "—";
    return Number(value).toFixed(digits === undefined ? 3 : digits);
  }

  function proposalXYWH(p) {
    if (p && p.xywh && p.xywh.length === 4) return p.xywh;
    if (p && p.box && p.box.length === 4) return [p.box[0], p.box[1], p.box[2] - p.box[0], p.box[3] - p.box[1]];
    return null;
  }

  function boxIouXYWH(a, b) {
    if (!a || !b || a.length !== 4 || b.length !== 4) return 0;
    var ax1 = Number(a[0]), ay1 = Number(a[1]), ax2 = Number(a[0]) + Number(a[2]), ay2 = Number(a[1]) + Number(a[3]);
    var bx1 = Number(b[0]), by1 = Number(b[1]), bx2 = Number(b[0]) + Number(b[2]), by2 = Number(b[1]) + Number(b[3]);
    var ix1 = Math.max(ax1, bx1), iy1 = Math.max(ay1, by1);
    var ix2 = Math.min(ax2, bx2), iy2 = Math.min(ay2, by2);
    if (ix2 <= ix1 || iy2 <= iy1) return 0;
    var inter = (ix2 - ix1) * (iy2 - iy1);
    var union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter;
    return union > 0 ? inter / union : 0;
  }

  function currentGtAnnotations() {
    if (!state.selected || state.selected.kind !== "sample") return [];
    var detail = state.selected.detail || state.details[state.selected.sample.id];
    return (detail && detail.ground_truth && detail.ground_truth.annotations) || [];
  }

  function bestGtIouForProposal(p, gtAnns) {
    var box = proposalXYWH(p);
    if (!box || !gtAnns || !gtAnns.length) return 0;
    var best = 0;
    gtAnns.forEach(function (ann) {
      var iou = boxIouXYWH(box, ann.bbox || []);
      if (iou > best) best = iou;
    });
    return best;
  }

  function bestProposalForGt(ann, proposals) {
    var bestIou = 0, bestRank = null;
    (proposals || []).forEach(function (p) {
      var iou = boxIouXYWH(ann.bbox || [], proposalXYWH(p));
      if (iou > bestIou) { bestIou = iou; bestRank = p.rank; }
    });
    return { rank: bestRank, iou: bestIou };
  }

  var REASON_LABELS = {
    low_confidence: "Low model confidence",
    high_entropy: "Ambiguous probability distribution",
    score_near_threshold: "Score near decision threshold",
    embedding_distance_above_threshold: "Feature outside CADICA training distribution",
    input_intensity_out_of_range: "Image intensity out of expected range",
    input_low_contrast: "Low image contrast",
    no_roi_proposal: "No ROI proposed"
  };

  var els = {
    apiStatus: $("api-status"),
    dropzone: $("dropzone"),
    fileInput: $("file-input"),
    sampleFilters: $("sample-filters"),
    samplesGrid: $("samples-grid"),
    samplesStatus: $("samples-status"),
    viewerCanvas: $("viewer-canvas"),
    previewImage: $("preview-image"),
    overlay: $("overlay"),
    previewEmpty: $("preview-empty"),
    sourceTag: $("source-tag"),
    imageDims: $("image-dims"),
    viewport: $("viewport"),
    zoomValue: $("zoom-value"),
    zoomIn: $("zoom-in"),
    zoomOut: $("zoom-out"),
    zoomReset: $("zoom-reset"),
    analyzeBtn: $("analyze-btn"),
    analyzeLabel: $("analyze-label"),
    resetBtn: $("reset-btn"),
    errorBox: $("error-box"),
    resultEmpty: $("result-empty"),
    result: $("result"),
    predBadge: $("pred-badge"),
    predConfidence: $("pred-confidence"),
    barLesion: $("bar-lesion"),
    barNonlesion: $("bar-nonlesion"),
    probLesion: $("prob-lesion"),
    probNonlesion: $("prob-nonlesion"),
    predThreshold: $("pred-threshold"),
    resultMeta: $("result-meta"),
    verifyNote: $("verify-note"),
    roiSection: $("roi-section"),
    roiSummary: $("roi-summary"),
    roiList: $("roi-list"),
    gtPanel: $("gt-panel"),
    gtStatus: $("gt-status"),
    gtLabel: $("gt-label"),
    gtList: $("gt-list"),
    reportText: $("report-text"),
    copyReport: $("copy-report"),
    printReport: $("print-report"),
    historyList: $("history-list"),
    modelPipeline: $("model-pipeline"),
    modelNote: $("model-note"),
    modelMetrics: $("model-metrics")
  };

  var state = {
    samples: [],
    details: {},
    selected: null,
    objectUrl: null,
    naturalW: null,
    naturalH: null,
    busy: false,
    health: null,
    result: null,
    selectedRoi: null,
    zoom: 1,
    overlays: { ai: true, gt: true, labels: true },
    filter: "all",
    history: [],
    reportText: ""
  };

  // ---------------- helpers ----------------
  function fetchJson(url) {
    return fetch(url).then(function (res) {
      if (!res.ok) {
        return res.text().then(function (text) {
          var detail = text || "Request failed (" + res.status + ")";
          try {
            var parsed = JSON.parse(text);
            if (parsed && parsed.detail) detail = parsed.detail;
          } catch (e) {}
          throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
        });
      }
      return res.json();
    });
  }

  function showError(message) {
    els.errorBox.textContent = message;
    els.errorBox.hidden = false;
  }
  function hideError() {
    els.errorBox.hidden = true;
    els.errorBox.textContent = "";
  }

  function refreshControls() {
    var hasSelection = !!state.selected;
    els.analyzeBtn.disabled = state.busy || !hasSelection;
    els.analyzeBtn.classList.toggle("loading", state.busy);
    els.analyzeLabel.textContent = state.busy ? "Analyzing…" : "Analyze frame";
    els.resetBtn.hidden = !hasSelection;
    els.resetBtn.disabled = state.busy;
  }

  function clearResult() {
    state.result = null;
    state.selectedRoi = null;
    state.reportText = "";
    els.result.hidden = true;
    els.resultEmpty.hidden = false;
    els.verifyNote.hidden = true;
    els.verifyNote.textContent = "";
    els.roiSection.hidden = true;
    els.roiList.innerHTML = "";
    els.gtPanel.hidden = true;
    els.gtList.innerHTML = "";
    els.gtLabel.textContent = "";
    els.reportText.textContent = "";
    hideError();
    drawOverlay();
  }

  // ---------------- health / model card ----------------
  function loadHealth() {
    return fetchJson(apiUrl("/api/health"))
      .then(function (health) {
        state.health = health;
        els.apiStatus.classList.remove("ok", "warn", "err");
        if (health.model_loaded) {
          var pipeline = health.model && health.model.pipeline === "roi_gate" ? "ROI gate" : "Whole-frame";
          els.apiStatus.textContent = "Model ready · " + pipeline;
          els.apiStatus.classList.add("ok");
        } else {
          els.apiStatus.textContent = "API online · model unavailable";
          els.apiStatus.classList.add("warn");
        }
        els.apiStatus.title = (health.error || "") || ((health.model && health.model.checkpoint) || "");
        renderModelCard(health);
      })
      .catch(function (err) {
        els.apiStatus.classList.remove("ok", "warn", "err");
        els.apiStatus.classList.add("err");
        els.apiStatus.textContent = "API unreachable";
        els.apiStatus.title = err.message || String(err);
        showError("Could not reach the backend API. Is the FastAPI server running?");
      });
  }

  var METRIC_LABELS = [
    ["cadica_val_roc_auc", "Val ROC-AUC", function (v) { return num(v, 3); }],
    ["cadica_test_roc_auc", "Test ROC-AUC", function (v) { return num(v, 3); }],
    ["cadica_test_video_auc", "Test video AUC", function (v) { return num(v, 3); }],
    ["cadica_proposal_center_recall_top3_test", "ROI recall@3", function (v) { return num(v, 3); }],
    ["cadica_proposal_mean_best_iou_top3_test", "ROI IoU@3", function (v) { return num(v, 3); }],
    ["cadica_test_accuracy_at_threshold", "Test accuracy", function (v) { return pct(v, 1); }],
    ["cadica_test_balanced_accuracy_at_threshold", "Test bal. acc.", function (v) { return pct(v, 1); }],
    ["catalog24_correct_at_threshold", "Teaching cases", function (v, m) { return v + "/" + (m.catalog24_total || 24); }],
    ["arcade_external_test_proposal_top5_recall", "ARCADE ext. recall", function (v) { return num(v, 3); }]
  ];

  function renderModelCard(health) {
    var model = health.model || {};
    var pipeline = model.pipeline || "whole_frame";
    if (pipeline === "roi_gate") {
      els.modelPipeline.textContent = "ROI gate — FCOS lesion localizer + Swin ROI classifier";
    } else {
      els.modelPipeline.textContent = "Whole-frame Swin screening (fallback model)";
    }
    els.modelNote.textContent = model.model_card_note || model.error || "";
    var metrics = model.metrics || {};
    els.modelMetrics.innerHTML = "";
    var any = false;
    METRIC_LABELS.forEach(function (entry) {
      var key = entry[0];
      if (metrics[key] === undefined || metrics[key] === null) return;
      any = true;
      var tile = document.createElement("div");
      tile.className = "metric-tile";
      var v = document.createElement("div");
      v.className = "metric-value";
      v.textContent = entry[2](metrics[key], metrics);
      var l = document.createElement("div");
      l.className = "metric-label";
      l.textContent = entry[1];
      tile.appendChild(v);
      tile.appendChild(l);
      els.modelMetrics.appendChild(tile);
    });
    if (!any) {
      var note = document.createElement("p");
      note.className = "small muted";
      note.textContent = model.error || "No validation metrics available for this model.";
      els.modelMetrics.appendChild(note);
    }
  }

  // ---------------- sample library ----------------
  function loadSamples() {
    return fetchJson(apiUrl("/api/samples"))
      .then(function (payload) {
        state.samples = payload.samples || [];
        els.samplesStatus.hidden = true;
        renderSamples();
      })
      .catch(function (err) {
        els.samplesStatus.textContent = "Teaching cases unavailable: " + (err.message || "backend not reachable");
      });
  }

  function renderSamples() {
    els.samplesGrid.innerHTML = "";
    var filtered = state.samples.filter(function (s) {
      if (state.filter === "all") return true;
      return s.ground_truth_label === state.filter;
    });
    if (!filtered.length) {
      var p = document.createElement("p");
      p.className = "small muted";
      p.textContent = "No teaching cases match this filter.";
      els.samplesGrid.appendChild(p);
      return;
    }
    filtered.forEach(function (sample) {
      var btn = document.createElement("button");
      btn.type = "button";
      btn.className = "sample-btn";
      btn.dataset.id = sample.id;
      btn.setAttribute("role", "listitem");
      btn.title = "Load teaching case " + sample.id;
      if (state.selected && state.selected.kind === "sample" && state.selected.sample.id === sample.id) {
        btn.classList.add("selected");
      }
      var thumb = document.createElement("div");
      thumb.className = "sample-thumb";
      var img = document.createElement("img");
      img.loading = "lazy";
      img.alt = "CADICA teaching case " + sample.id;
      img.src = apiUrl(sample.image_url);
      var label = document.createElement("span");
      var gt = sample.ground_truth_label || "";
      label.className = "sample-label " + (gt === "lesion" ? "lesion" : "nonlesion");
      label.textContent = gt === "lesion" ? "Lesion" : "No lesion";
      thumb.appendChild(img);
      thumb.appendChild(label);
      var cap = document.createElement("div");
      cap.className = "sample-cap";
      var idSpan = document.createElement("span");
      idSpan.className = "mono";
      idSpan.textContent = sample.id;
      var splitSpan = document.createElement("span");
      splitSpan.textContent = sample.patient_id ? sample.patient_id + " · " + sample.split : sample.split || "";
      cap.appendChild(idSpan);
      cap.appendChild(splitSpan);
      btn.appendChild(thumb);
      btn.appendChild(cap);
      btn.addEventListener("click", function () { selectSample(sample); });
      els.samplesGrid.appendChild(btn);
    });
  }

  function highlightSample(sampleId) {
    Array.prototype.forEach.call(els.samplesGrid.querySelectorAll(".sample-btn"), function (btn) {
      btn.classList.toggle("selected", btn.dataset.id === sampleId);
    });
  }

  function selectSample(sample) {
    if (state.busy) return;
    clearResult();
    var detailPromise = state.details[sample.id]
      ? Promise.resolve(state.details[sample.id])
      : fetchJson(apiUrl("/api/samples/" + encodeURIComponent(sample.id)));
    detailPromise.then(function (detail) {
      state.details[sample.id] = detail;
      return fetch(apiUrl(sample.image_url)).then(function (res) {
        if (!res.ok) throw new Error("Could not load teaching-case image (" + res.status + ")");
        return res.blob();
      }).then(function (blob) {
        setSelection({ kind: "sample", sample: sample, detail: detail, blob: blob });
        highlightSample(sample.id);
      });
    }).catch(function (err) {
      showError("Could not load teaching case: " + (err.message || err));
    });
  }

  // ---------------- upload & selection ----------------
  function handleFile(file) {
    if (!file) return;
    if (!file.type || file.type.indexOf("image/") !== 0) {
      showError("Please choose an image file (PNG, JPEG, BMP or TIFF).");
      return;
    }
    if (file.size > 10 * 1024 * 1024) {
      showError("Image is larger than 10 MB.");
      return;
    }
    clearResult();
    highlightSample(null);
    setSelection({ kind: "upload", file: file });
  }

  function setSelection(selection) {
    if (state.objectUrl) { URL.revokeObjectURL(state.objectUrl); state.objectUrl = null; }
    state.selected = selection;
    state.naturalW = null;
    state.naturalH = null;
    state.zoom = 1;
    applyZoom();
    var url;
    if (selection.kind === "sample") {
      state.objectUrl = URL.createObjectURL(selection.blob);
      url = state.objectUrl;
      els.sourceTag.textContent = "Teaching case " + selection.sample.id + (selection.sample.patient_id ? " · " + selection.sample.patient_id : "");
    } else {
      state.objectUrl = URL.createObjectURL(selection.file);
      url = state.objectUrl;
      els.sourceTag.textContent = "Uploaded frame · " + selection.file.name;
    }
    els.sourceTag.hidden = false;
    els.imageDims.hidden = true;
    els.previewImage.onload = function () {
      state.naturalW = els.previewImage.naturalWidth || null;
      state.naturalH = els.previewImage.naturalHeight || null;
      if (state.naturalW && state.naturalH) {
        els.imageDims.textContent = state.naturalW + " × " + state.naturalH + " px";
        els.imageDims.hidden = false;
      }
      drawOverlay();
    };
    els.previewImage.src = url;
    els.previewImage.alt = selection.kind === "sample"
      ? "Teaching case " + selection.sample.id
      : "Uploaded angiography frame";
    els.previewImage.hidden = false;
    els.viewerCanvas.hidden = false;
    els.previewEmpty.hidden = true;
    els.result.hidden = true;
    els.resultEmpty.hidden = false;
    els.gtPanel.hidden = true;
    els.roiSection.hidden = true;
    els.verifyNote.hidden = true;
    refreshControls();
    drawOverlay();
  }

  function resetSelection() {
    if (state.busy) return;
    if (state.objectUrl) { URL.revokeObjectURL(state.objectUrl); state.objectUrl = null; }
    state.selected = null;
    state.naturalW = null;
    state.naturalH = null;
    els.previewImage.hidden = true;
    els.previewImage.removeAttribute("src");
    els.viewerCanvas.hidden = true;
    els.previewEmpty.hidden = false;
    els.sourceTag.hidden = true;
    els.imageDims.hidden = true;
    els.fileInput.value = "";
    highlightSample(null);
    clearResult();
    refreshControls();
  }

  // ---------------- zoom ----------------
  function applyZoom() {
    if (!els.viewerCanvas) return;
    els.viewerCanvas.style.width = Math.round(state.zoom * 100) + "%";
    els.zoomValue.textContent = Math.round(state.zoom * 100) + "%";
  }
  function setZoom(value) {
    state.zoom = Math.max(0.75, Math.min(3, Math.round(value * 100) / 100));
    applyZoom();
  }

  // ---------------- overlay drawing ----------------
  function drawOverlay() {
    var NS = "http://www.w3.org/2000/svg";
    els.overlay.innerHTML = "";
    if (!state.selected) { els.overlay.setAttribute("hidden", ""); return; }
    var width = state.naturalW || (state.selected.kind === "sample" && state.selected.detail && state.selected.detail.image_width) || 512;
    var height = state.naturalH || (state.selected.kind === "sample" && state.selected.detail && state.selected.detail.image_height) || 512;
    var gtAnns = [];
    if (state.selected.kind === "sample" && state.overlays.gt * 1) {
      var detail = state.selected.detail || state.details[state.selected.sample.id];
      gtAnns = (detail && detail.ground_truth && detail.ground_truth.annotations) || [];
    }
    var proposals = [];
    if (state.overlays.ai && state.result && state.result.roi_gate && state.result.roi_gate.enabled) {
      proposals = state.result.roi_gate.proposals || [];
    }
    if (!gtAnns.length && !proposals.length) { els.overlay.setAttribute("hidden", ""); return; }

    els.overlay.setAttribute("viewBox", "0 0 " + width + " " + height);
    els.overlay.setAttribute("preserveAspectRatio", "xMidYMid meet");
    var scale = Math.max(width, height) / 512;
    var font = Math.max(11, Math.round(14 * scale));
    var stroke = Math.max(2, 2.6 * scale);
    var placed = [];

    function addLabel(tx, ty, text, color, tw) {
      var labelW = Math.max(24, text.length * font * 0.58);
      var yTry = Math.max(font + 2, ty);
      var attempts = 0;
      while (attempts < 10) {
        var clash = placed.some(function (p) {
          return !(tx + labelW < p.x || tx > p.x + p.w || yTry < p.y || yTry - font > p.y + p.h);
        });
        if (!clash) break;
        yTry -= font * 1.35;
        if (yTry < font + 2) { yTry = Math.max(font + 2, ty) + font * 1.35; break; }
        attempts++;
      }
      placed.push({ x: tx, y: yTry - font, w: labelW, h: font * 1.2 });
      var textEl = document.createElementNS(NS, "text");
      textEl.setAttribute("x", tx);
      textEl.setAttribute("y", yTry);
      textEl.setAttribute("fill", color);
      textEl.setAttribute("font-size", String(font));
      textEl.setAttribute("font-weight", "700");
      textEl.setAttribute("font-family", "Segoe UI, system-ui, sans-serif");
      textEl.setAttribute("paint-order", "stroke");
      textEl.setAttribute("stroke", "rgba(255,255,255,0.92)");
      textEl.setAttribute("stroke-width", String(Math.max(2, font * 0.24)));
      textEl.setAttribute("stroke-linejoin", "round");
      textEl.textContent = text;
      els.overlay.appendChild(textEl);
    }

    gtAnns.forEach(function (ann) {
      var b = ann.bbox || [];
      if (b.length !== 4) return;
      var rect = document.createElementNS(NS, "rect");
      rect.setAttribute("x", b[0]); rect.setAttribute("y", b[1]);
      rect.setAttribute("width", b[2]); rect.setAttribute("height", b[3]);
      rect.setAttribute("rx", String(2 * scale));
      rect.setAttribute("fill", "rgba(201, 79, 95, 0.09)");
      rect.setAttribute("stroke", "#C94F5F");
      rect.setAttribute("stroke-width", String(stroke));
      els.overlay.appendChild(rect);
      if (state.overlays.labels) {
        var sev = String(ann.severity || ann.category || "").replace(/\u2013/g, "-");
        addLabel(Number(b[0]) + 3 * scale, Number(b[1]) - 5 * scale, "GT · " + sev, "#9d2f40");
      }
    });

    // Gate-input ROI is drawn last and highlighted; filtered proposals are muted.
    var order = proposals.map(function (_, i) { return i; });
    order.sort(function (a, b) {
      var ga = proposals[a].used_for_gate === true;
      var gb = proposals[b].used_for_gate === true;
      if (ga !== gb) return ga ? 1 : -1;
      return (a === state.selectedRoi ? 1 : 0) - (b === state.selectedRoi ? 1 : 0);
    });
    var gtAll = currentGtAnnotations();
    order.forEach(function (idx) {
      var p = proposals[idx];
      var box = p.box || [];
      if (box.length !== 4) return;
      var gateInput = p.used_for_gate === true;
      var passes = p.passes_detector_filter !== false;
      var selected = idx === state.selectedRoi;
      var w = Math.abs(box[2] - box[0]), h = Math.abs(box[3] - box[1]);
      var rect = document.createElementNS(NS, "rect");
      rect.setAttribute("x", Math.min(box[0], box[2]));
      rect.setAttribute("y", Math.min(box[1], box[3]));
      rect.setAttribute("width", w);
      rect.setAttribute("height", h);
      rect.setAttribute("rx", String(3 * scale));
      var strokeColor, fillColor, labelColor, dash, strokeW, opacity;
      if (gateInput) {
        strokeColor = "#0B7C7C"; fillColor = "rgba(18, 165, 148, 0.16)"; labelColor = "#0a596a";
        dash = null; strokeW = stroke * (selected ? 1.9 : 1.6); opacity = 1;
      } else if (passes) {
        strokeColor = "#B7791F"; fillColor = "rgba(183, 121, 31, 0.05)"; labelColor = "#8a5a12";
        dash = String(5 * scale) + " " + String(3 * scale); strokeW = stroke * (selected ? 1.3 : 1); opacity = 0.95;
      } else {
        strokeColor = "#94A3B8"; fillColor = "rgba(148, 163, 184, 0.03)"; labelColor = "#5b6472";
        dash = String(4 * scale) + " " + String(4 * scale); strokeW = stroke * (selected ? 1.1 : 0.85); opacity = 0.55;
      }
      rect.setAttribute("fill", fillColor);
      rect.setAttribute("stroke", strokeColor);
      rect.setAttribute("stroke-width", String(strokeW));
      rect.setAttribute("opacity", String(opacity));
      if (dash) rect.setAttribute("stroke-dasharray", dash);
      els.overlay.appendChild(rect);
      if (state.overlays.labels) {
        var tag;
        if (gateInput) {
          tag = "AI ROI " + p.rank + " · " + pct(p.lesion_probability, 0) + " · gate";
          if (gtAll.length) {
            var giou = bestGtIouForProposal(p, gtAll);
            tag += giou >= 0.3 ? " · GT IoU " + num(giou, 2) : " · no GT match";
          }
        } else {
          tag = "ROI " + p.rank + " · " + pct(p.lesion_probability, 0) + (passes ? " · candidate" : " · filtered");
        }
        addLabel(Math.min(box[0], box[2]) + 3 * scale, Math.min(box[1], box[3]) - 5 * scale, tag, labelColor);
      }
    });
    els.overlay.removeAttribute("hidden");
  }

  // ---------------- analyze & render ----------------
  function analyze() {
    var selection = state.selected;
    if (!selection || state.busy) return;
    state.busy = true;
    hideError();
    refreshControls();
    var form = new FormData();
    if (selection.kind === "sample") {
      form.append("file", selection.blob, selection.sample.id + ".png");
    } else {
      form.append("file", selection.file, selection.file.name || "upload.png");
    }
    fetch(apiUrl("/api/predict"), { method: "POST", body: form })
      .then(function (res) {
        return res.json().then(function (payload) {
          if (!res.ok) {
            var detail = payload && payload.detail ? payload.detail : "Request failed (" + res.status + ")";
            throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
          }
          return payload;
        });
      })
      .then(function (payload) {
        state.result = payload;
        var roi = payload.roi_gate || {};
        state.selectedRoi = roi.enabled && roi.proposals && roi.proposals.length
          ? (typeof roi.selected_index === "number" ? roi.selected_index : 0)
          : null;
        renderResult(payload);
        addHistory(payload);
        drawOverlay();
      })
      .catch(function (err) {
        showError(err.message || String(err));
      })
      .then(function () {
        state.busy = false;
        refreshControls();
      });
  }

  function renderResult(payload) {
    els.resultEmpty.hidden = true;
    els.result.hidden = false;
    renderPrediction(payload);
    renderRoi(payload);
    renderGroundTruth(payload);
    renderReport(payload);
    drawOverlay();
  }

  function renderPrediction(payload) {
    var pred = payload.prediction || {};
    var verification = payload.verification || {};
    var label = pred.label || "unknown";
    var abstained = !!verification.abstain;
    var status = verification.status || "";
    els.predBadge.className = "impression-title";
    if (abstained) {
      if (status === "out_of_distribution") {
        els.predBadge.classList.add("ood");
        els.predBadge.textContent = "Out of distribution";
      } else {
        els.predBadge.classList.add("abstain");
        els.predBadge.textContent = "Uncertain — cannot assess";
      }
    } else if (label === "lesion") {
      els.predBadge.classList.add("lesion");
      els.predBadge.textContent = "Lesion detected";
    } else if (label === "nonlesion") {
      els.predBadge.classList.add("nonlesion");
      els.predBadge.textContent = "No lesion detected";
    } else {
      els.predBadge.classList.add("none");
      els.predBadge.textContent = label;
    }
    els.predConfidence.textContent = pct(pred.confidence);
    var probs = pred.probabilities || {};
    var lesionProb = pred.lesion_probability != null ? pred.lesion_probability : probs.lesion;
    var nonlesionProb = probs.nonlesion;
    els.barLesion.style.width = (lesionProb == null ? 0 : Math.max(0, Math.min(1, lesionProb)) * 100) + "%";
    els.barNonlesion.style.width = (nonlesionProb == null ? 0 : Math.max(0, Math.min(1, nonlesionProb)) * 100) + "%";
    els.probLesion.textContent = pct(lesionProb);
    els.probNonlesion.textContent = pct(nonlesionProb);

    var model = payload.model || {};
    var input = payload.input || {};
    els.predThreshold.textContent = "Decision threshold " + (pred.threshold != null ? Number(pred.threshold).toFixed(3) : "—");
    var meta = [
      model.pipeline === "roi_gate" ? "ROI gate" : "Whole-frame",
      model.checkpoint,
      model.device,
      "FSE " + (model.apply_fse ? "on" : "off"),
      input.width && input.height ? input.width + "×" + input.height : null
    ].filter(Boolean);
    els.resultMeta.textContent = meta.join(" · ");

    // verification note
    var parts = [];
    if (verification.ood_score != null) {
      parts.push("OOD distance " + num(verification.ood_score, 3) +
        (verification.ood_threshold != null ? " (threshold " + num(verification.ood_threshold, 3) + ")" : ""));
    }
    if (verification.entropy != null) parts.push("entropy " + num(verification.entropy, 3));
    if (verification.confidence_threshold != null) parts.push("confidence ≥ " + num(verification.confidence_threshold, 2));
    if (verification.gate_threshold != null) parts.push("gate threshold " + num(verification.gate_threshold, 3));
    var msg = "";
    if (status === "out_of_distribution") msg = "Out of distribution — prediction withheld. ";
    else if (status === "uncertain") msg = "Uncertain — prediction withheld. ";
    else if (status === "in_distribution") msg = "In distribution and above confidence threshold. ";
    if (state.selected && state.selected.kind === "upload") {
      msg += "No ground truth is available for uploaded frames; this output is unverified.";
    }
    els.verifyNote.className = "verify-note " + (abstained ? "warn" : "ok");
    els.verifyNote.innerHTML = "";
    if (msg || parts.length || (verification.reasons && verification.reasons.length)) {
      els.verifyNote.hidden = false;
      var main = document.createElement("div");
      main.textContent = msg + (parts.length ? parts.join(" · ") : "");
      els.verifyNote.appendChild(main);
      if (verification.reasons && verification.reasons.length) {
        var pills = document.createElement("div");
        pills.className = "verify-reason-pills";
        verification.reasons.forEach(function (reason) {
          var span = document.createElement("span");
          span.className = "reason-pill";
          span.textContent = REASON_LABELS[reason] || reason;
          pills.appendChild(span);
        });
        els.verifyNote.appendChild(pills);
      }
    } else {
      els.verifyNote.hidden = true;
    }
  }

  function renderRoi(payload) {
    var roi = payload.roi_gate || {};
    if (!roi.enabled || !roi.proposals || !roi.proposals.length) {
      els.roiSection.hidden = true;
      return;
    }
    els.roiSection.hidden = false;
    els.roiSummary.textContent = "gate score " + num(roi.score, 3) + " vs threshold " + num(roi.threshold, 3) +
      " · top-" + roi.topk + " proposals (crop " + roi.crop_size + " px" +
      (roi.detector_score_filter > 0 ? ", detector ≥ " + num(roi.detector_score_filter, 2) : "") + ")";
    var gtAnns = currentGtAnnotations();
    els.roiList.innerHTML = "";
    roi.proposals.forEach(function (p, idx) {
      var gateInput = p.used_for_gate === true;
      var passes = p.passes_detector_filter !== false;
      var btn = document.createElement("button");
      btn.type = "button";
      btn.className = "roi-item" + (idx === state.selectedRoi ? " selected" : "") +
        (gateInput ? " gate-input" : "") + (!passes ? " filtered" : "");
      btn.setAttribute("aria-pressed", idx === state.selectedRoi ? "true" : "false");
      var rank = document.createElement("span");
      rank.className = "roi-rank";
      rank.textContent = p.rank;
      var body = document.createElement("span");
      body.className = "roi-body";
      var line = document.createElement("span");
      line.className = "roi-line";
      var prob = document.createElement("strong");
      prob.textContent = "Crop " + pct(p.lesion_probability, 1);
      var det = document.createElement("span");
      det.className = "roi-det";
      det.textContent = "detector " + num(p.detector_score, 2);
      line.appendChild(prob);
      line.appendChild(det);
      var status = document.createElement("span");
      status.className = "roi-status " + (gateInput ? "gate" : (passes ? "candidate" : "filtered"));
      status.textContent = gateInput ? "gate input" : (passes ? "candidate · not selected" : "filtered · ignored");
      line.appendChild(status);
      var bar = document.createElement("span");
      bar.className = "roi-bar";
      var fill = document.createElement("span");
      fill.className = "roi-bar-fill";
      fill.style.width = (Math.max(0, Math.min(1, p.lesion_probability || 0)) * 100) + "%";
      bar.appendChild(fill);
      var boxLine = document.createElement("span");
      boxLine.className = "roi-box mono";
      boxLine.textContent = "box [" + (p.xywh || []).join(", ") + "]";
      body.appendChild(line);
      body.appendChild(bar);
      body.appendChild(boxLine);
      if (gtAnns.length) {
        var bestIou = bestGtIouForProposal(p, gtAnns);
        var gtLine = document.createElement("span");
        gtLine.className = "roi-gt " + (bestIou >= 0.3 ? "ok" : "miss");
        gtLine.textContent = bestIou >= 0.3
          ? "GT match · best IoU " + num(bestIou, 2)
          : "No GT overlap · best IoU " + num(bestIou, 2);
        body.appendChild(gtLine);
      }
      var score = document.createElement("span");
      score.className = "roi-score";
      score.textContent = pct(p.lesion_probability, 0);
      btn.appendChild(rank);
      btn.appendChild(body);
      btn.appendChild(score);
      btn.addEventListener("click", function () {
        state.selectedRoi = idx;
        renderRoi(state.result);
        drawOverlay();
      });
      els.roiList.appendChild(btn);
    });
  }

  function renderGroundTruth(payload) {
    if (!state.selected || state.selected.kind !== "sample") {
      els.gtPanel.hidden = true;
      return;
    }
    var detail = state.selected.detail || state.details[state.selected.sample.id];
    if (!detail) { els.gtPanel.hidden = true; return; }
    var gt = detail.ground_truth || {};
    var anns = gt.annotations || [];
    var verification = payload.verification || {};
    var pred = payload.prediction || {};
    var badge = els.gtStatus;
    badge.className = "agreement-badge ";
    if (verification.abstain) {
      badge.classList.add("abstain");
      badge.textContent = "AI abstained";
    } else if ((pred.label || "") === (gt.label || "")) {
      badge.classList.add("match");
      badge.textContent = "Agrees with GT";
    } else {
      badge.classList.add("disagree");
      badge.textContent = "Differs from GT";
    }
    els.gtLabel.textContent = "Dataset label: " + (gt.label === "lesion" ? "Lesion" : gt.label === "nonlesion" ? "No lesion" : (gt.label || "—"));
    var proposals = (state.result && state.result.roi_gate && state.result.roi_gate.proposals) || [];
    els.gtList.innerHTML = "";
    anns.forEach(function (ann, index) {
      var li = document.createElement("li");
      var sev = document.createElement("span");
      sev.className = "sev-pill";
      sev.textContent = String(ann.severity || ann.category || "lesion").replace(/\u2013/g, "-");
      var coords = document.createElement("span");
      coords.className = "mono";
      coords.textContent = "GT box " + (index + 1) + ": [" + (ann.bbox || []).map(function (v) { return Number(v).toFixed(1); }).join(", ") + "]";
      var cat = document.createElement("span");
      cat.textContent = ann.category ? "(" + ann.category + ")" : "";
      li.appendChild(sev);
      li.appendChild(coords);
      li.appendChild(cat);
      if (proposals.length) {
        var match = bestProposalForGt(ann, proposals);
        var matchEl = document.createElement("span");
        matchEl.className = "gt-match " + (match.iou >= 0.3 ? "ok" : "miss");
        matchEl.textContent = match.iou >= 0.3
          ? "↔ AI ROI " + match.rank + " · IoU " + num(match.iou, 2)
          : "↔ no overlapping AI ROI (best IoU " + num(match.iou, 2) + ")";
        li.appendChild(matchEl);
      }
      els.gtList.appendChild(li);
    });
    if (!anns.length) {
      var empty = document.createElement("li");
      empty.textContent = "No lesioned boxes annotated for this frame.";
      els.gtList.appendChild(empty);
    }
    els.gtPanel.hidden = false;
  }

  function buildReportText(payload) {
    var pred = payload.prediction || {};
    var verification = payload.verification || {};
    var model = payload.model || {};
    var roi = payload.roi_gate || {};
    var lines = [];
    lines.push("CLINICAL AI SCREENING — RESEARCH REPORT (NOT FOR DIAGNOSIS)");
    lines.push("Generated: " + new Date().toLocaleString());
    if (state.selected && state.selected.kind === "sample") {
      var detail = state.selected.detail || state.details[state.selected.sample.id];
      var s = state.selected.sample;
      lines.push("Case: teaching sample " + s.id + " · patient " + (s.patient_id || "—") + " · split " + (s.split || "—"));
      if (detail && detail.ground_truth) {
        var gtLabel = detail.ground_truth.label === "lesion" ? "Lesion" : "No lesion";
        lines.push("Dataset ground truth: " + gtLabel);
      }
    } else if (state.selected) {
      lines.push("Case: uploaded frame " + (state.selected.file.name || "upload.png") + " (no ground truth available)");
    }
    lines.push("Pipeline: " + (model.pipeline === "roi_gate" ? "ROI-CAD gate (FCOS localizer + ROI Swin classifier)" : "Whole-frame Swin screening (fallback)"));
    lines.push("");
    lines.push("AI IMPRESSION");
    var labelText;
    if (verification.abstain) {
      labelText = "ABSTAIN — " + (verification.status === "out_of_distribution" ? "out of distribution" : "uncertain");
      labelText += " (model output withheld)";
    } else {
      labelText = pred.label === "lesion" ? "Lesion detected" : pred.label === "nonlesion" ? "No lesion detected" : String(pred.label);
    }
    lines.push("  Impression: " + labelText);
    lines.push("  Confidence: " + pct(pred.confidence) + " · lesion probability " + pct(roi.score != null ? roi.score : pred.lesion_probability) +
      " · threshold " + num(pred.threshold, 3));
    if (roi.enabled && roi.proposals && roi.proposals.length) {
      lines.push("");
      lines.push("ROI GATE EVIDENCE (top-" + roi.topk + " proposals)");
      roi.proposals.forEach(function (p) {
        var pStatus = p.used_for_gate === true ? "GATE INPUT"
          : (p.passes_detector_filter === false ? "filtered out (below detector filter; not used for gate)"
            : "candidate (not selected for gate)");
        lines.push("  ROI #" + p.rank + ": box [" + (p.xywh || []).join(", ") + "] · crop score " + pct(p.lesion_probability) +
          " · detector " + num(p.detector_score, 2) + " · " + pStatus);
      });
      lines.push("  Gate score: " + num(roi.score, 4) + " vs threshold " + num(roi.threshold, 4));
    }
    lines.push("");
    lines.push("VERIFICATION");
    lines.push("  Status: " + (verification.status || "—"));
    if (verification.reasons && verification.reasons.length) {
      lines.push("  Flags: " + verification.reasons.map(function (r) { return REASON_LABELS[r] || r; }).join("; "));
    }
    if (verification.ood_score != null) {
      lines.push("  OOD distance: " + num(verification.ood_score, 3) + " (threshold " + num(verification.ood_threshold, 3) + ")");
    }
    if (verification.entropy != null) lines.push("  Entropy: " + num(verification.entropy, 3));
    if (state.selected && state.selected.kind === "sample") {
      var d = state.selected.detail || state.details[state.selected.sample.id];
      var gt = (d && d.ground_truth) || {};
      var agree = verification.abstain ? "abstained" : (pred.label === gt.label ? "agrees with ground truth" : "differs from ground truth");
      lines.push("  Ground-truth comparison: " + agree + " (GT label: " + (gt.label || "—") + ")");
      if (gt.annotations && gt.annotations.length) {
        var props = (state.result && state.result.roi_gate && state.result.roi_gate.proposals) || [];
        lines.push("  GT lesions: " + gt.annotations.map(function (a, idx) {
          var label = String(a.severity || a.category || "").replace(/\u2013/g, "-");
          if (props.length) {
            var match = bestProposalForGt(a, props);
            label += match.iou >= 0.3
              ? " [AI ROI " + match.rank + " IoU " + num(match.iou, 2) + "]"
              : " [no AI ROI overlap, best IoU " + num(match.iou, 2) + "]";
          }
          return label;
        }).join("; "));
      }
    } else {
      lines.push("  Ground truth: not available for uploaded images; output is unverified.");
    }
    lines.push("");
    lines.push("LIMITATIONS");
    lines.push("  Research demonstration only — not validated for clinical diagnosis.");
    lines.push("  CADICA-trained model; external ARCADE proposal recall is low (0.148 top-5);");
    lines.push("  Filtered ROI candidates are detector proposals only and are excluded from the gate score.");
    lines.push("  abstention flags uncertainty only and does not guarantee correctness.");
    return lines.join("\n");
  }

  function renderReport(payload) {
    state.reportText = buildReportText(payload);
    els.reportText.textContent = state.reportText;
  }

  // ---------------- history ----------------
  function addHistory(payload) {
    var pred = payload.prediction || {};
    var verification = payload.verification || {};
    var entry = {
      time: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
      title: state.selected && state.selected.kind === "sample"
        ? "Teaching " + state.selected.sample.id
        : "Upload · " + ((state.selected && state.selected.file && state.selected.file.name) || "frame"),
      label: pred.label,
      abstain: !!verification.abstain,
      status: verification.status || "",
      gt: state.selected && state.selected.kind === "sample"
        ? ((state.selected.detail || state.details[state.selected.sample.id] || {}).ground_truth || {}).label
        : null
    };
    state.history.unshift(entry);
    state.history = state.history.slice(0, 8);
    renderHistory();
  }

  function renderHistory() {
    els.historyList.innerHTML = "";
    if (!state.history.length) {
      var p = document.createElement("p");
      p.className = "small muted";
      p.textContent = "No reads yet in this session.";
      els.historyList.appendChild(p);
      return;
    }
    state.history.forEach(function (h) {
      var row = document.createElement("div");
      row.className = "history-item";
      var left = document.createElement("span");
      left.className = "h-title";
      left.textContent = h.time + " · " + h.title;
      var badge = document.createElement("span");
      badge.className = "h-badge ";
      if (h.abstain) {
        badge.classList.add("abstain");
        badge.textContent = "Abstained";
      } else if (h.gt) {
        badge.classList.add(h.label === h.gt ? "match" : "disagree");
        badge.textContent = h.label === h.gt ? "GT match" : "GT differs";
      } else {
        badge.classList.add("pending");
        badge.textContent = h.label === "lesion" ? "Lesion (unverified)" : "No lesion (unverified)";
      }
      row.appendChild(left);
      row.appendChild(badge);
      els.historyList.appendChild(row);
    });
  }

  // ---------------- events ----------------
  function bindEvents() {
    els.dropzone.addEventListener("click", function () { els.fileInput.click(); });
    els.dropzone.addEventListener("keydown", function (event) {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        els.fileInput.click();
      }
    });
    els.fileInput.addEventListener("change", function () {
      var file = els.fileInput.files && els.fileInput.files[0];
      if (file) handleFile(file);
    });
    ["dragenter", "dragover"].forEach(function (name) {
      els.dropzone.addEventListener(name, function (event) {
        event.preventDefault();
        els.dropzone.classList.add("dragover");
      });
    });
    ["dragleave", "dragend"].forEach(function (name) {
      els.dropzone.addEventListener(name, function () { els.dropzone.classList.remove("dragover"); });
    });
    els.dropzone.addEventListener("drop", function (event) {
      event.preventDefault();
      els.dropzone.classList.remove("dragover");
      var file = event.dataTransfer && event.dataTransfer.files && event.dataTransfer.files[0];
      if (file) handleFile(file);
    });

    els.sampleFilters.addEventListener("click", function (event) {
      var btn = event.target.closest(".filter-btn");
      if (!btn) return;
      state.filter = btn.dataset.filter || "all";
      Array.prototype.forEach.call(els.sampleFilters.querySelectorAll(".filter-btn"), function (b) {
        b.classList.toggle("active", b === btn);
      });
      renderSamples();
    });

    Array.prototype.forEach.call(document.querySelectorAll("[data-overlay]"), function (btn) {
      btn.addEventListener("click", function () {
        var key = btn.dataset.overlay;
        if (!(key in state.overlays)) return;
        state.overlays[key] = !state.overlays[key];
        btn.classList.toggle("active", state.overlays[key]);
        btn.setAttribute("aria-pressed", state.overlays[key] ? "true" : "false");
        drawOverlay();
      });
    });

    els.zoomIn.addEventListener("click", function () { setZoom(state.zoom + 0.25); });
    els.zoomOut.addEventListener("click", function () { setZoom(state.zoom - 0.25); });
    els.zoomReset.addEventListener("click", function () { setZoom(1); });

    els.analyzeBtn.addEventListener("click", analyze);
    els.resetBtn.addEventListener("click", resetSelection);

    els.copyReport.addEventListener("click", function () {
      var text = state.reportText || els.reportText.textContent || "";
      if (!text) return;
      function done(label) {
        els.copyReport.textContent = label;
        window.setTimeout(function () { els.copyReport.textContent = "Copy"; }, 1600);
      }
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(text).then(function () { done("Copied"); }).catch(function () { fallbackCopy(text, done); });
      } else {
        fallbackCopy(text, done);
      }
    });
    els.printReport.addEventListener("click", function () { window.print(); });

    document.addEventListener("keydown", function (event) {
      if (event.metaKey || event.ctrlKey || event.altKey) return;
      var tag = (event.target && event.target.tagName || "").toLowerCase();
      if (tag === "input" || tag === "textarea" || tag === "select") return;
      if (event.key === "a" || event.key === "A") { event.preventDefault(); analyze(); }
      else if (event.key === "c" || event.key === "C") { event.preventDefault(); resetSelection(); }
      else if (event.key === "+" || event.key === "=") { setZoom(state.zoom + 0.25); }
      else if (event.key === "-" || event.key === "_") { setZoom(state.zoom - 0.25); }
    });
  }

  function fallbackCopy(text, done) {
    try {
      var area = document.createElement("textarea");
      area.value = text;
      area.style.position = "fixed";
      area.style.opacity = "0";
      document.body.appendChild(area);
      area.select();
      var ok = document.execCommand("copy");
      document.body.removeChild(area);
      done(ok ? "Copied" : "Select & copy");
    } catch (e) {
      done("Select & copy");
    }
  }

  function initReveal() {
    var reduced = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    var nodes = document.querySelectorAll(".reveal");
    if (reduced || !("IntersectionObserver" in window)) {
      Array.prototype.forEach.call(nodes, function (el) { el.classList.add("in"); });
      return;
    }
    var observer = new IntersectionObserver(function (entries) {
      entries.forEach(function (entry) {
        if (entry.isIntersecting) {
          entry.target.classList.add("in");
          observer.unobserve(entry.target);
        }
      });
    }, { threshold: 0.08 });
    Array.prototype.forEach.call(nodes, function (el) { observer.observe(el); });
  }

  document.addEventListener("DOMContentLoaded", function () {
    bindEvents();
    initReveal();
    refreshControls();
    loadSamples();
    loadHealth();
  });
})();
