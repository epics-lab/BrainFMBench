(function () {
  var $ = function (id) { return document.getElementById(id); };
  var root = document.documentElement, form = $('tools'), heat = $('heat'), tip = $('tip'), gd, fig;
  var RAMP = { light: [[241, 243, 239], [191, 217, 207], [95, 165, 140]], dark: [[26, 40, 33], [42, 87, 70], [74, 149, 123]] };
  var sortKey = null;

  function pick(name) { return form.elements[name].value; }
  function view() { return pick('board') === 'whole' ? 'whole' : $('swap').checked ? 'alt' : 'native'; }
  function esc(s) { return String(s).replace(/[&<>"]/g, function (c) { return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]; }); }
  function color(s) {
    var r = RAMP[root.dataset.theme], k = s < 0.5 ? 0 : 1, f = s < 0.5 ? s * 2 : s * 2 - 1;
    return 'rgb(' + [0, 1, 2].map(function (i) { return Math.round(r[k][i] + (r[k + 1][i] - r[k][i]) * f); }) + ')';
  }
  function plain(metric) { return metric.replace('bal acc', 'balanced accuracy').replace(' ↑', ', higher is better').replace(' ↓', ', lower is better'); }

  // the last row of both tables: the score without a brain scan
  var CHANCE = '<tr class="base chance"><th class="m" scope="row">Chance<small>predicts the mean</small></th>';
  function chanceCell(value, name, metric, n, gap) {
    return '<td class="' + gap + '" data-tip="' + esc(['Chance', name, value, plain(metric), n].join('|')) + '"><span>' + value + '</span></td>';
  }

  function drawTable() {
    var by = pick('group'), all = $('all').checked, d = BFB[pick('probe') + '|' + view() + '|' + pick('metric')];
    $('swap').disabled = view() === 'whole';
    var cols = d.cols.filter(function (c) { return all || c.sig; }), groups = [], hidden = d.cols.length - cols.length;
    cols.forEach(function (c) {
      var g = groups.find(function (x) { return x.id === c[by]; });
      if (!g) groups.push(g = { id: c[by], cols: [] });
      g.cols.push(c);
    });
    cols = [].concat.apply([], groups.map(function (g) { return g.cols; }));
    var many = cols.length > 15;
    heat.classList.toggle('many', many); heat.parentNode.classList.toggle('wide', many);
    var rows = d.models.map(function (m, i) { return i; });
    var by_ = cols.find(function (c) { return c.ds + c.task === sortKey; });
    if (by_) rows.sort(function (a, b) {
      var x = by_.val[a], y = by_.val[b];
      if (x === null || y === null) return (x === null) - (y === null);
      return by_.low ? x - y : y - x;
    });
    var first = {}; groups.forEach(function (g) { first[g.cols[0].ds + g.cols[0].task] = 1; });
    var gap = function (c) { return first[c.ds + c.task] ? ' gap' : ''; };
    heat.innerHTML = '<thead><tr><th class="m" rowspan="2" scope="col">Model</th>' + groups.map(function (g) {
      return '<th class="grp gap" scope="colgroup" colspan="' + g.cols.length + '">' + esc(g.id) + (by === 'task' ? '<small>' + esc(g.cols[0].metric) + '</small>' : '') + '</th>';
    }).join('') + '</tr><tr>' + cols.map(function (c) {
      var k = c.ds + c.task, on = k === sortKey;
      return '<th scope="col" class="' + gap(c).trim() + '"' + (on ? ' aria-sort="' + (c.low ? 'ascending' : 'descending') + '"' : '') + '><button type="button" data-k="' + esc(k) + '" title="Sort by ' + esc(c.ds + ' ' + c.task) + '">' +
        esc(by === 'task' ? c.ds : c.task) + '<small>' + (by === 'task' ? 'n=' + c.n : esc(c.metric)) + '</small></button></th>';
    }).join('') + '</tr></thead><tbody>' + rows.map(function (i) {
      var m = d.models[i];
      return '<tr' + (m.name.indexOf('FS ') === 0 ? ' class="base"' : '') + '><th class="m" scope="row"><a href="' + esc(m.url) + '">' + esc(m.name.replace(/^FS /, 'FreeSurfer ')) + '</a>' +
        (m.note ? '<a class="fn" href="#notes" title="' + esc(m.note) + '" aria-label="Note on ' + esc(m.name) + '">†</a>' : '') +
        (m.prep === 'FreeSurfer' ? '<small>baseline</small>' : '<small>' + esc(m.prep) + '</small>') + '</th>' + cols.map(function (c) {
          var best = c.best.indexOf(i) >= 0;
          return '<td class="' + (best ? 'best' : '') + gap(c) + '"' + (c.txt[i] ? ' data-tip="' + esc([m.name, c.ds + ' ' + c.task, c.hov[i], plain(c.metric), c.n].join('|')) + '"' : '') + '><span' +
            (c.s[i] === null ? '' : ' style="background:' + color(c.s[i]) + '"') + '>' + (c.txt[i] || '') + '</span></td>';
        }).join('') + '</tr>';
    }).join('') + CHANCE + cols.map(function (c) { return chanceCell(c.chance, c.ds + ' ' + c.task, c.metric, c.n, gap(c).trim()); }).join('') + '</tr></tbody>';
    $('state').textContent = (view() === 'whole' ? 'These entries also see tissue outside the brain, so their scores are not comparable with the skull stripped leaderboard. ' : '') + (hidden ? hidden + ' of ' + d.cols.length + ' columns are hidden because no model is clearly above chance on them. ' : '') +
      (by_ ? 'Sorted by ' + by_.ds + ' ' + by_.task + '. Select the column again to go back to the average order.' : 'Models are listed by their average over the tasks above chance.');
  }

  // the datasets that come next: FreeSurfer scores now, one waiting cell where nothing is scored yet
  function drawNext() {
    var d = BFB_NEXT, m = d.metrics[pick('metric')], cells = d.cells[pick('probe') + '|' + pick('metric')], table = $('heatnext');
    if (!d.sets.length) return;
    var ready = d.sets.map(function (s, j) { return cells.some(function (r) { return r[j].some(Boolean); }); });
    // a dataset without scores needs one column only, with the names of its tasks
    var span = function (s, j) { return ready[j] ? s.tasks.length : 1; };
    var wait = function (s, j, rows) { return '<td class="wait gap" colspan="' + span(s, j) + '"' + (rows > 1 ? ' rowspan="' + rows + '"' : '') + '><span>after ' + esc(d.when) + '</span></td>'; };
    table.innerHTML = '<thead><tr><th class="m" rowspan="2" scope="col">Model</th>' + d.sets.map(function (s, j) {
      return '<th class="grp gap" scope="colgroup" colspan="' + span(s, j) + '"><a href="' + esc(s.url) + '">' + esc(s.ds) + '</a><small>n=' + s.n + '</small></th>';
    }).join('') + '</tr><tr>' + d.sets.map(function (s, j) {
      if (!ready[j]) return '<th scope="col" class="task list gap" title="' + esc(s.tasks.map(function (t) { return t[0] + ' n=' + t[2]; }).join(', ')) + '">' + esc(s.tasks.map(function (t) { return t[0]; }).join(', ')) + '</th>';
      return s.tasks.map(function (t, k) { return '<th scope="col" class="task' + (k ? '' : ' gap') + '">' + esc(t[0]) + '<small>' + esc(m[t[1] ? 0 : 1]) + (t[2] < s.n ? '<br>n=' + t[2] : '') + '</small></th>'; }).join('');
    }).join('') + '</tr></thead><tbody>' + d.models.map(function (name, i) {
      return '<tr class="base"><th class="m" scope="row"><a href="' + esc(BFB[pick('probe') + '|native|main'].models.find(function (x) { return x.name === name; }).url) + '">' +
        esc(name.replace(/^FS /, 'FreeSurfer ')) + '</a><small>baseline</small></th>' + d.sets.map(function (s, j) {
          if (!ready[j]) return i ? '' : wait(s, j, d.models.length + 2);
          return cells[i][j].map(function (c, k) {
            return '<td class="' + (k ? '' : 'gap') + '"' + (c ? ' data-tip="' + esc([name, s.ds + ' ' + s.tasks[k][0], c[1], plain(m[s.tasks[k][1] ? 0 : 1]), s.tasks[k][2]].join('|')) + '"' : '') + '><span>' + (c ? c[0] : '–') + '</span></td>';
          }).join('');
        }).join('') + '</tr>';
    }).join('') + '<tr class="base"><th class="m" scope="row">Foundation models<small>every model above</small></th>' + d.sets.map(function (s, j) {
      return ready[j] ? wait(s, j, 1) : '';
    }).join('') + '</tr>' + CHANCE + d.sets.map(function (s, j) {
      return ready[j] ? s.tasks.map(function (t, k) { return chanceCell(d.chance[pick('metric')][j][k], s.ds + ' ' + t[0], m[t[1] ? 0 : 1], t[2], k ? '' : 'gap'); }).join('') : '';
    }).join('') + '</tr></tbody>';
  }

  function drawRest() {
    var probe = pick('probe'), v = view();
    document.querySelectorAll('#lb tbody').forEach(function (tb) {
      var any = false;
      Array.from(tb.rows).forEach(function (r) {
        if (r.classList.contains('grp')) return;
        var on = tb.dataset.probe === probe && r.dataset.modes.split(' ').indexOf(v) >= 0;
        r.style.display = on ? '' : 'none'; any = any || on;
      });
      tb.style.display = any ? '' : 'none';
    });
    if (fig) drawPlot(probe, v);
  }

  function drawPlot(probe, view) {
    var traces = [], cats = {}, seen = {}, lay = JSON.parse(JSON.stringify(fig.layout));
    fig.data.forEach(function (t) {
      if (!t.meta || t.meta.probe !== probe || t.meta.modes.indexOf(view) < 0) return;
      var ax = (t.xaxis || 'x').replace('x', 'xaxis'), show = !!t.q1 && !seen[t.name], mk = t.marker || {};
      cats[ax] = cats[ax] || [];
      if (t.q1 && cats[ax].indexOf(t.x[0]) < 0) cats[ax].push(t.x[0]);
      if (show) seen[t.name] = true;
      traces.push(Object.assign({}, t, { visible: true, showlegend: show, marker: Object.assign({}, mk, { size: 4, line: Object.assign({}, mk.line, { width: 0.5 }) }) }));
    });
    // taller plots with only the space the model names need between rows
    var axes = Object.keys(lay).filter(function (k) { return /^[xy]axis/.test(k); }), PLOT = 190, GAP = 150;
    var top = function (k) { return lay[k].domain[1].toFixed(4); }, ys = axes.filter(function (k) { return k[0] === 'y'; });
    var tops = ys.map(top).filter(function (v, i, all) { return all.indexOf(v) === i; }).sort(function (x, y) { return y - x; });
    var H = tops.length * PLOT + (tops.length - 1) * GAP;
    ys.forEach(function (k) {
      var y = 1 - tops.indexOf(top(k)) * (PLOT + GAP) / H;
      lay[k].domain = [Math.max(0, y - PLOT / H), y];
    });
    axes.forEach(function (k) {
      lay[k].gridcolor = '#dfe6e1';
      if (k[0] === 'x') Object.assign(lay[k], { dtick: 1, tickangle: 90, tickfont: Object.assign({}, lay[k].tickfont, { size: 9 }) });
      if (cats[k]) lay[k].categoryarray = cats[k];
    });
    Object.assign(lay, { height: H + 300, paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)', title: { text: '' },
      font: Object.assign({}, lay.font, { color: '#1d2a24', family: 'Inter, system-ui, sans-serif' }),
      margin: Object.assign({}, lay.margin, { t: 50, b: 250 }), legend: Object.assign({}, lay.legend, { y: -160 / H }) });
    var starts = axes.filter(function (k) { return k[0] === 'x'; }).map(function (k) { return lay[k].domain[0].toFixed(4); });
    gd.style.minWidth = 224 * starts.filter(function (v, i) { return starts.indexOf(v) === i; }).length + 'px';
    gd.style.minHeight = lay.height + 'px';
    if (window.Plotly) Plotly.react(gd, traces, lay, { responsive: true, displaylogo: false });
  }

  // the plots need a large library, so it loads only when the reader gets near them and never holds up the table
  function loadPlot() {
    var s = document.createElement('script');
    s.src = gd.dataset.src; s.crossOrigin = 'anonymous';
    if (gd.dataset.integrity) s.integrity = gd.dataset.integrity;
    s.onload = function () { $('plotwait').remove(); drawRest(); };
    s.onerror = function () { $('plotwait').textContent = 'The plots did not load. Reload the page to try again. Every score is also in the table below.'; gd.style.minHeight = ''; };
    document.head.appendChild(s);
  }

  heat.addEventListener('click', function (e) {
    var b = e.target.closest('button[data-k]');
    if (!b) return;
    sortKey = sortKey === b.dataset.k ? null : b.dataset.k;
    drawTable();
    var again = heat.querySelector('button[data-k="' + b.dataset.k + '"]');
    if (again) again.focus({ preventScroll: true });
  });
  [heat, $('heatnext')].forEach(function (t) {
    t.addEventListener('mousemove', showTip);
    t.addEventListener('mouseleave', function () { tip.hidden = true; });
  });
  function showTip(e) {
    var td = e.target.closest('td[data-tip]');
    if (!td) { tip.hidden = true; return; }
    var t = td.dataset.tip.split('|').map(esc);
    tip.innerHTML = '<b>' + t[0] + '</b>' + t[1] + '<br>' + t[2] + '<br>' + t[3] + '<br>' + t[4] + ' subjects';
    tip.hidden = false;
    tip.style.left = Math.min(e.clientX + 14, innerWidth - tip.offsetWidth - 8) + 'px';
    tip.style.top = (e.clientY + 18 + tip.offsetHeight > innerHeight ? e.clientY - tip.offsetHeight - 10 : e.clientY + 18) + 'px';
  }
  form.addEventListener('change', function (e) {
    drawTable();
    drawNext();
    if (e.target.name === 'probe' || e.target.name === 'board' || e.target.id === 'swap') drawRest();
  });
  $('theme').addEventListener('click', function () {
    var dark = root.dataset.theme !== 'dark';
    root.dataset.theme = dark ? 'dark' : 'light';
    try {
      localStorage.setItem(new URL(BFB_DOCS).pathname + '.__palette', JSON.stringify({ index: dark ? 1 : 0, color: {
        media: '(prefers-color-scheme: ' + root.dataset.theme + ')', scheme: dark ? 'slate' : 'default', primary: 'custom', accent: 'custom' } }));
    } catch (e) {}
    drawTable();
  });
  if (location.hash === '#whole-head') form.elements.board.value = 'whole';
  drawTable();
  drawNext();
  document.addEventListener('DOMContentLoaded', function () {
    gd = $('lbplot'); fig = JSON.parse($('plotdata').textContent);
    drawRest();
    if (!window.IntersectionObserver) return loadPlot();
    var near = new IntersectionObserver(function (e) { if (e[0].isIntersecting) { near.disconnect(); loadPlot(); } }, { rootMargin: '400px' });
    near.observe(gd);
  });
})();
