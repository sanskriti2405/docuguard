/* DocuGuard web app: upload -> POST /api/analyze -> render the report. No framework, no build step. */
(function () {
  'use strict';

  var $ = function (id) { return document.getElementById(id); };
  var views = { upload: $('upload-view'), progress: $('progress-view'), report: $('report-view') };
  var drop = $('dropzone');
  var input = $('file-input');
  var errorBox = $('upload-error');
  var MAX_MB = Number(drop.getAttribute('data-max-mb')) || 20;
  var state = { report: null, objectUrl: null, layer: 'findings' };

  var VERDICT = {
    'TAMPERED': { tone: 'risk', word: 'Tampered', icon: 'octagon-alert' },
    'NEEDS REVIEW': { tone: 'review', word: 'Needs review', icon: 'alert-triangle' },
    'GENUINE': { tone: 'clear', word: 'Genuine', icon: 'shield-check' }
  };
  var DOC_TYPES = { marksheet: 'Marksheet', certificate: 'Certificate', invoice: 'Invoice', id_card: 'ID card', application: 'Application form' };
  var LAYERS = [
    { id: 'findings', label: 'Findings', img: 'original', text: 'Each numbered box is a finding. Select a box to jump to its explanation.' },
    { id: 'heatmap', label: 'Heatmap', img: 'heatmap', text: 'The neural network’s tampering probability for every pixel. Only clearly suspicious pixels are coloured.', scale: ['Unlikely', 'Likely'] },
    { id: 'noise', label: 'Noise', img: 'noise', text: 'Scanner-noise strength compared with the rest of the page. Edited areas are too clean or too noisy.', scale: ['Like the page', 'Different'] },
    { id: 'compression', label: 'Compression', img: 'compression', text: 'How each area reacts to JPEG re-compression. Areas saved after the scan react differently.', scale: ['Like the page', 'Different'] },
    { id: 'grain', label: 'Scanner grain', img: 'grain', text: 'The page’s fine grain, amplified. Repainted paper loses its texture and looks smooth.' },
    { id: 'original', label: 'Original', img: 'original', text: 'The page as DocuGuard analysed it.' }
  ];
  var CHECK_NAMES = {
    noise: 'Scanner noise', compression: 'Compression history', copy_move: 'Copy-move search', rows: 'Item rows',
    total: 'Total', percentage: 'Percentage', result: 'Result'
  };

  /* ---------------------------------------------------------------- helpers */
  function esc(s) {
    return String(s == null ? '' : s).replace(/[&<>"']/g, function (c) {
      return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c];
    });
  }
  function icon(name, size) {
    size = size || 20;
    return '<svg class="dg-icon" width="' + size + '" height="' + size + '" aria-hidden="true" focusable="false"><use href="#i-' + name + '"/></svg>';
  }
  function show(name) {
    Object.keys(views).forEach(function (k) { views[k].hidden = k !== name; });
    window.scrollTo(0, 0);
  }
  // OCR sometimes reads the printed label into the value ("Percentage: 76.20%"); show only the value
  function fieldValue(label, value) {
    var v = String(value == null ? '' : value), l = String(label || '').trim();
    if (l && v.toLowerCase().indexOf(l.toLowerCase()) === 0) {
      var rest = v.slice(l.length).replace(/^\s*[:\-]\s*/, '');
      if (rest) return rest;
    }
    return v;
  }
  function plural(n, one, many) { return n + ' ' + (n === 1 ? one : (many || one + 's')); }
  function checkName(name) {
    if (CHECK_NAMES[name]) return CHECK_NAMES[name];
    var i = name.indexOf(':');
    if (i > 0) {
      var kind = name.slice(0, i), what = name.slice(i + 1);
      if (kind === 'date') return what.toLowerCase() === 'date' ? 'Date' : 'Date: ' + what;
      if (kind === 'row') return 'Row: ' + what;
      if (kind === 'range') return 'Marks range: ' + what;
    }
    return name.charAt(0).toUpperCase() + name.slice(1).replace(/_/g, ' ');
  }

  /* ---------------------------------------------------------------- theme */
  var themeBtn = $('theme-toggle');
  function syncThemeButton() {
    var dark = document.documentElement.getAttribute('data-theme') === 'dark';
    themeBtn.innerHTML = icon(dark ? 'sun' : 'moon', 18);
    themeBtn.setAttribute('aria-label', dark ? 'Switch to light theme' : 'Switch to dark theme');
  }
  themeBtn.addEventListener('click', function () {
    var next = document.documentElement.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
    document.documentElement.setAttribute('data-theme', next);
    try { localStorage.setItem('dg-theme', next); } catch (e) { /* private mode: theme just isn't remembered */ }
    syncThemeButton();
  });
  syncThemeButton();

  /* ---------------------------------------------------------------- upload */
  function showError(msg) {
    errorBox.innerHTML = '<div class="dg-alert dg-tone-risk">' + icon('octagon-alert') +
      '<div class="dg-alert-body"><p class="dg-alert-title">' + esc(msg) + '</p></div></div>';
    errorBox.hidden = false;
  }
  function clearError() { errorBox.hidden = true; errorBox.innerHTML = ''; }
  function resetDrop() { drop.classList.remove('dg-drop-active'); $('drop-title').textContent = 'Drop a scanned document'; }

  $('browse').addEventListener('click', function (e) { e.stopPropagation(); input.click(); });
  drop.addEventListener('click', function () { input.click(); });
  input.addEventListener('change', function () { if (input.files && input.files[0]) analyse(input.files[0]); input.value = ''; });
  ['dragenter', 'dragover'].forEach(function (ev) {
    drop.addEventListener(ev, function (e) {
      e.preventDefault();
      drop.classList.add('dg-drop-active');
      $('drop-title').textContent = 'Release to analyse';
    });
  });
  drop.addEventListener('dragleave', function (e) { if (!drop.contains(e.relatedTarget)) resetDrop(); });
  drop.addEventListener('drop', function (e) {
    e.preventDefault();
    resetDrop();
    var f = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
    if (f) analyse(f);
  });
  // a file dropped outside the zone must not navigate away from the page
  window.addEventListener('dragover', function (e) { e.preventDefault(); });
  window.addEventListener('drop', function (e) { e.preventDefault(); });
  document.addEventListener('paste', function (e) {
    if (views.upload.hidden) return;
    var files = e.clipboardData && e.clipboardData.files;
    if (files && files[0] && /^image\//.test(files[0].type)) analyse(files[0]);
  });
  Array.prototype.forEach.call(document.querySelectorAll('.sample'), function (btn) {
    btn.addEventListener('click', function () {
      fetch(btn.getAttribute('data-src'))
        .then(function (r) { if (!r.ok) throw new Error(); return r.blob(); })
        .then(function (b) { analyse(new File([b], btn.getAttribute('data-name'), { type: b.type || 'image/jpeg' })); })
        .catch(function () { showError('The sample couldn’t be loaded. Try again, or upload your own file.'); });
    });
  });

  function analyse(file) {
    clearError();
    if (file.type && !/^image\//.test(file.type)) { showError('That file isn’t an image. Upload a JPG or PNG of the scanned page.'); return; }
    if (file.size > MAX_MB * 1024 * 1024) { showError('That file is larger than ' + MAX_MB + ' MB. Upload the scanned page on its own.'); return; }
    if (state.objectUrl) URL.revokeObjectURL(state.objectUrl);
    state.objectUrl = URL.createObjectURL(file);
    $('progress-thumb').src = state.objectUrl;
    $('progress-file').textContent = file.name;
    show('progress');

    var form = new FormData();
    form.append('file', file, file.name);
    fetch('/api/analyze', { method: 'POST', body: form })
      .then(function (r) {
        return r.json().catch(function () { return { error: 'The server sent an unexpected response (' + r.status + ').' }; })
          .then(function (j) { if (!r.ok || j.error) throw new Error(j.error || 'The analysis failed (' + r.status + ').'); return j; });
      })
      .then(function (report) { report.filename = report.filename || file.name; renderReport(report); })
      .catch(function (err) {
        show('upload');
        var offline = !err || !err.message || /Failed to fetch|NetworkError|Load failed/i.test(err.message);
        showError(offline ? 'Couldn’t reach the DocuGuard server. Check that it’s running, then try again.' : err.message);
      });
  }

  /* ---------------------------------------------------------------- report */
  function findingTone(verdict) { return verdict === 'TAMPERED' ? 'risk' : 'review'; }

  function verdictHtml(r) {
    var v = VERDICT[r.verdict] || VERDICT['NEEDS REVIEW'];
    var p = Math.max(0, Math.min(100, Number(r.tamper_probability) || 0));
    var th = r.thresholds || { review: 35, tampered: 50 };
    var meta = [];
    if (r.document && r.document.type) meta.push('Document: <strong>' + esc(DOC_TYPES[r.document.type] || r.document.type) + '</strong>');
    if (r.seconds != null) meta.push('Analysed in <strong>' + esc(r.seconds) + ' s</strong>');
    if (r.page) meta.push('Page: <strong>' + esc(r.page.width) + ' × ' + esc(r.page.height) + ' px</strong>');
    if (r.version) meta.push('Model <strong>v' + esc(r.version) + '</strong>');
    return '<section class="verdict dg-tone-' + v.tone + '" aria-label="Verdict">' +
      '<div class="verdict-main">' +
        '<span class="verdict-icon">' + icon(v.icon, 28) + '</span>' +
        '<div><p class="verdict-label">Verdict</p>' +
        '<h1 class="verdict-word">' + v.word + '</h1>' +
        '<p class="verdict-summary">' + esc(r.summary) + '</p>' +
        '<ul class="verdict-meta">' + meta.map(function (m) { return '<li>' + m + '</li>'; }).join('') + '</ul></div>' +
      '</div>' +
      '<div class="dg-meter">' +
        '<div class="dg-meter-head"><span>Tamper probability</span></div>' +
        '<div class="dg-meter-value"><span class="dg-meter-num">' + p.toFixed(1) + '</span><span class="dg-meter-unit">%</span></div>' +
        '<div class="dg-meter-track" role="meter" aria-label="Tamper probability" aria-valuemin="0" aria-valuemax="100" aria-valuenow="' + p + '" aria-valuetext="' + p.toFixed(1) + '%, ' + v.word.toLowerCase() + '">' +
          '<span class="dg-meter-fill" style="width:' + p + '%"></span>' +
          '<span class="dg-meter-tick" style="left:' + th.review + '%"></span>' +
          '<span class="dg-meter-tick" style="left:' + th.tampered + '%"></span>' +
        '</div>' +
        '<div class="dg-meter-zones" aria-hidden="true"><span style="left:0">Genuine</span>' +
          '<span style="left:calc(' + th.review + '% + 4px)">Review</span>' +
          '<span style="left:calc(' + th.tampered + '% + 4px)">Tampered</span></div>' +
      '</div></section>';
  }

  function alertsHtml(r) {
    var out = '';
    if (r.verdict === 'GENUINE' && r.findings.length) {
      out += '<div class="dg-alert dg-tone-review" role="status">' + icon('alert-triangle') +
        '<div class="dg-alert-body"><p class="dg-alert-title">The page as a whole scored as genuine, but ' +
        plural(r.findings.length, 'area') + ' stood out on ' + (r.findings.length === 1 ? 'its' : 'their') + ' own.</p>' +
        '<p class="dg-alert-text">Look at ' + (r.findings.length === 1 ? 'it' : 'them') + ' below before you rely on this document.</p></div></div>';
    }
    if (r.note) {
      out += '<div class="dg-alert dg-tone-info" role="status">' + icon('info') +
        '<div class="dg-alert-body"><p class="dg-alert-text">' + esc(r.note) + '</p></div></div>';
    }
    return out;
  }

  function boxStyle(b, page, pad) {
    var x0 = b[0] - pad, y0 = b[1] - pad, x1 = b[2] + pad, y1 = b[3] + pad;
    return 'left:' + (x0 / page.width * 100) + '%;top:' + (y0 / page.height * 100) + '%;width:' +
      ((x1 - x0) / page.width * 100) + '%;height:' + ((y1 - y0) / page.height * 100) + '%';
  }

  function viewerHtml(r) {
    var tone = findingTone(r.verdict);
    var hot = r.findings.filter(function (f) { return f.box; }).map(function (f) {
      var s = '<button type="button" class="hotspot dg-tone-' + tone + '" data-n="' + f.id + '" style="' + boxStyle(f.box, r.page, 3) +
        '" aria-label="Finding ' + f.id + ': ' + esc(f.title) + '"></button>';
      if (f.source_box) {
        s += '<button type="button" class="hotspot hotspot-source" data-n="' + f.id + '" style="' + boxStyle(f.source_box, r.page, 2) +
          '" aria-label="Source of the copied pixels for finding ' + f.id + '"></button>';
      }
      return s;
    }).join('');
    var tabs = LAYERS.map(function (l) {
      return '<button type="button" class="tab" role="tab" id="tab-' + l.id + '" data-layer="' + l.id + '" aria-controls="layer-panel" aria-selected="' +
        (l.id === 'findings') + '" tabindex="' + (l.id === 'findings' ? 0 : -1) + '">' + l.label + '</button>';
    }).join('');
    return '<section class="dg-panel p-viewer" aria-label="Page">' +
      '<header class="dg-panel-head"><h2 class="dg-panel-title">Page</h2><div class="tabs" role="tablist" aria-label="Forensic layers">' + tabs + '</div></header>' +
      '<div id="layer-panel" role="tabpanel" aria-labelledby="tab-findings">' +
        '<div class="stage"><div class="page" id="page">' +
          '<img id="layer-img" alt="The analysed page" src="data:image/jpeg;base64,' + r.images.original + '" width="' + r.page.width + '" height="' + r.page.height + '">' +
          '<div id="hotspots">' + hot + '</div>' +
        '</div></div>' +
        '<div class="legend" id="legend"></div>' +
      '</div></section>';
  }

  function findingHtml(f, tone) {
    var tags = '<span class="tag">' + esc(f.technique_name) + '</span>';
    var conf = [];
    if (f.confidence != null) conf.push('Edited: ' + Number(f.confidence).toFixed(0) + '%');
    if (f.technique_confidence != null && f.technique !== 'inconsistency') conf.push('Technique: ' + Number(f.technique_confidence).toFixed(0) + '%');
    if (conf.length) tags += '<span class="conf" title="How sure the models are that this area was edited, and of the technique">' + conf.join(' · ') + '</span>';
    var evidence = (f.evidence || []).map(function (e) { return '<li>' + esc(e) + '</li>'; }).join('');
    return '<li class="finding dg-tone-' + tone + '" id="finding-' + f.id + '" data-n="' + f.id + '" tabindex="-1">' +
      '<div class="finding-head"><span class="finding-num" aria-hidden="true">' + f.id + '</span>' +
        '<div><h3 class="finding-title"><span class="dg-sr">Finding ' + f.id + ': </span>' + esc(f.title) + '</h3>' +
        '<div class="finding-tags">' + tags + '</div></div></div>' +
      '<div class="finding-body">' +
        (f.what ? '<p class="finding-what">' + esc(f.what) + '</p>' : '') +
        (evidence ? '<ul class="evidence" aria-label="Evidence">' + evidence + '</ul>' : '') +
        '<div>' +
        (f.how ? '<details class="more"><summary>' + icon('chevron-right', 16) + 'How it was done</summary><p>' + esc(f.how) + '</p></details>' : '') +
        (f.why_invisible ? '<details class="more"><summary>' + icon('chevron-right', 16) + 'Why you can’t see it</summary><p>' + esc(f.why_invisible) + '</p></details>' : '') +
        '</div>' +
      '</div></li>';
  }

  function findingsHtml(r) {
    var n = r.findings.length;
    var tone = findingTone(r.verdict);
    var title = r.verdict === 'GENUINE' && n ? 'Worth a second look' : 'Findings';
    var desc = n ? plural(n, 'finding') + ', most confident first' : 'Nothing on this page stood out';
    var body = n ? '<ol class="findings">' + r.findings.map(function (f) { return findingHtml(f, tone); }).join('') + '</ol>'
      : '<div class="empty">' + icon('shield-check', 28) + '<strong>No edited areas found</strong>' +
        '<span>Scanner noise, paper texture and compression history match across the whole page.</span></div>';
    return '<section class="dg-panel p-findings" aria-label="Findings"><header class="dg-panel-head"><div><h2 class="dg-panel-title">' + title +
      '</h2><p class="dg-panel-desc">' + desc + '</p></div></header>' + body + '</section>';
  }

  function checksHtml(r) {
    var checks = r.checks || [];
    var fails = checks.filter(function (c) { return c.status === 'fail'; }).length;
    var passes = checks.filter(function (c) { return c.status === 'pass'; }).length;
    var rows = checks.map(function (c) {
      var cls = c.status === 'fail' ? 'dg-tone-risk' : (c.status === 'pass' ? 'dg-tone-clear' : 'check-skip');
      var ic = c.status === 'fail' ? 'octagon-alert' : (c.status === 'pass' ? 'check-circle' : 'minus-circle');
      var word = c.status === 'fail' ? 'Failed' : (c.status === 'pass' ? 'Passed' : 'Skipped');
      return '<li class="check ' + cls + '">' + icon(ic) + '<div><span class="check-name">' + esc(checkName(c.name)) +
        '<span class="dg-sr"> – ' + word + '</span></span><span class="check-msg">' + esc(c.message) + '</span></div></li>';
    }).join('');
    return '<section class="dg-panel p-checks" aria-label="Checks"><header class="dg-panel-head"><div><h2 class="dg-panel-title">Checks</h2>' +
      '<p class="dg-panel-desc">' + passes + ' passed · ' + fails + ' failed</p></div></header><ul class="checks">' + rows + '</ul></section>';
  }

  function textHtml(r) {
    var d = r.document || {};
    var tone = findingTone(r.verdict);
    var flaggedField = {}, flaggedCell = {};
    r.findings.forEach(function (f) {
      if (!f.field) return;
      if (f.field.kind === 'field' && f.field.label) flaggedField[String(f.field.label).toLowerCase()] = true;
      if (f.field.kind === 'cell' && f.field.label && f.field.column) flaggedCell[(f.field.label + '\u0000' + f.field.column).toLowerCase()] = true;
    });
    var parts = '';
    if (d.fields && d.fields.length) {
      parts += '<dl class="fields">' + d.fields.map(function (f) {
        var hit = flaggedField[String(f.label).toLowerCase()];
        return '<dt>' + esc(f.label) + '</dt><dd' + (hit ? ' class="flagged dg-tone-' + tone + '"' : '') + '>' + esc(fieldValue(f.label, f.value)) + '</dd>';
      }).join('') + '</dl>';
    }
    if (d.table && d.table.rows && d.table.rows.length) {
      var cols = d.table.columns || [];
      var head = '<tr>' + cols.map(function (c) { return '<th scope="col">' + esc(c) + '</th>'; }).join('') + '</tr>';
      var body = d.table.rows.map(function (row) {
        return '<tr><th scope="row">' + esc(row.label) + '</th>' + cols.slice(1).map(function (c) {
          var hit = flaggedCell[(row.label + '\u0000' + c).toLowerCase()];
          return '<td' + (hit ? ' class="flagged dg-tone-' + tone + '"' : '') + '>' + esc(row.cells[c]) + '</td>';
        }).join('') + '</tr>';
      }).join('');
      parts += '<div class="table-wrap"><table>' + '<thead>' + head + '</thead><tbody>' + body + '</tbody></table></div>';
    }
    if (!parts) parts = '<p class="text-empty">No fields or tables could be read from this page.</p>';
    return '<section class="dg-panel p-text" aria-label="Text read from the page"><header class="dg-panel-head"><div><h2 class="dg-panel-title">Text read from the page</h2>' +
      '<p class="dg-panel-desc">Flagged values are highlighted</p></div></header><div class="dg-panel-body">' + parts + '</div></section>';
  }

  function renderReport(r) {
    state.report = r;
    state.layer = 'findings';
    r.findings = r.findings || [];
    views.report.innerHTML =
      '<div class="report-head">' +
        '<button type="button" class="dg-btn dg-btn-ghost dg-btn-sm" id="back">' + icon('arrow-left', 16) + 'Analyse another</button>' +
        '<span class="report-file" title="' + esc(r.filename) + '">' + esc(r.filename) + '</span>' +
        '<button type="button" class="dg-btn dg-btn-secondary dg-btn-sm" id="download">' + icon('download', 16) + 'Download report</button>' +
      '</div>' +
      verdictHtml(r) + alertsHtml(r) +
      '<div class="report-grid">' +
        '<div class="col">' + viewerHtml(r) + textHtml(r) + '</div>' +
        '<div class="col">' + findingsHtml(r) + checksHtml(r) + '</div>' +
      '</div>';
    show('report');
    views.report.focus({ preventScroll: true });
    setLayer('findings');
    wireReport();
  }

  function setLayer(id) {
    var layer = LAYERS.filter(function (l) { return l.id === id; })[0] || LAYERS[0];
    var r = state.report;
    state.layer = layer.id;
    $('layer-img').src = 'data:image/jpeg;base64,' + (r.images[layer.img] || r.images.original);
    $('hotspots').hidden = layer.id !== 'findings';
    Array.prototype.forEach.call(views.report.querySelectorAll('.tab'), function (t) {
      var on = t.getAttribute('data-layer') === layer.id;
      t.setAttribute('aria-selected', on);
      t.tabIndex = on ? 0 : -1;
    });
    $('layer-panel').setAttribute('aria-labelledby', 'tab-' + layer.id);
    var text = layer.id === 'findings' && !r.findings.some(function (f) { return f.box; }) ? 'No areas are marked on this page.' : layer.text;
    $('legend').innerHTML = '<p>' + esc(text) + '</p>' +
      (layer.scale ? '<span class="scale">' + esc(layer.scale[0]) + '<i></i>' + esc(layer.scale[1]) + '</span>' : '');
  }

  function activate(n) {
    Array.prototype.forEach.call(views.report.querySelectorAll('.hotspot, .finding'), function (el) {
      el.classList.toggle('is-active', n != null && el.getAttribute('data-n') === String(n));
    });
  }

  function wireReport() {
    $('back').addEventListener('click', function () {
      if (state.objectUrl) { URL.revokeObjectURL(state.objectUrl); state.objectUrl = null; }
      state.report = null;
      views.report.innerHTML = '';
      show('upload');
      $('browse').focus();
    });
    $('download').addEventListener('click', function () {
      var r = state.report, copy = {};
      Object.keys(r).forEach(function (k) { if (k !== 'images') copy[k] = r[k]; });
      var blob = new Blob([JSON.stringify(copy, null, 2)], { type: 'application/json' });
      var a = document.createElement('a');
      a.href = URL.createObjectURL(blob);
      a.download = 'docuguard-report-' + String(r.filename || 'document').replace(/\.[^.]+$/, '') + '.json';
      document.body.appendChild(a);
      a.click();
      setTimeout(function () { URL.revokeObjectURL(a.href); a.remove(); }, 0);
    });
    var tablist = views.report.querySelector('.tabs');
    tablist.addEventListener('click', function (e) {
      var t = e.target.closest('.tab');
      if (t) setLayer(t.getAttribute('data-layer'));
    });
    tablist.addEventListener('keydown', function (e) {
      if (e.key !== 'ArrowRight' && e.key !== 'ArrowLeft') return;
      var ids = LAYERS.map(function (l) { return l.id; });
      var i = ids.indexOf(state.layer) + (e.key === 'ArrowRight' ? 1 : -1);
      i = (i + ids.length) % ids.length;
      setLayer(ids[i]);
      $('tab-' + ids[i]).focus();
      e.preventDefault();
    });
    Array.prototype.forEach.call(views.report.querySelectorAll('.hotspot'), function (h) {
      var n = h.getAttribute('data-n');
      h.addEventListener('mouseenter', function () { activate(n); });
      h.addEventListener('focus', function () { activate(n); });
      h.addEventListener('mouseleave', function () { activate(null); });
      h.addEventListener('click', function () {
        var card = $('finding-' + n);
        if (!card) return;
        activate(n);
        card.scrollIntoView({ behavior: window.matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth', block: 'nearest' });
        card.focus({ preventScroll: true });
      });
    });
    Array.prototype.forEach.call(views.report.querySelectorAll('.finding'), function (card) {
      var n = card.getAttribute('data-n');
      card.addEventListener('mouseenter', function () { activate(n); });
      card.addEventListener('mouseleave', function () { activate(null); });
    });
  }
})();
