(function () {
  var $ = function (id) { return document.getElementById(id); };
  var root = document.documentElement, form = $('tools'), heat = $('heat'), tip = $('tip'), gd = $('lbplot');
  var RAMP = { light: [[241, 243, 239], [191, 217, 207], [95, 165, 140]], dark: [[26, 40, 33], [42, 87, 70], [74, 149, 123]] };
  var sortKey = null, rowOf = null;

  function pick(name) { return form.elements[name].value; }
  function esc(s) { return String(s).replace(/[&<>"]/g, function (c) { return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]; }); }
  function color(s) {
    var r = RAMP[root.dataset.theme], k = s < 0.5 ? 0 : 1, f = s < 0.5 ? s * 2 : s * 2 - 1;
    return 'rgb(' + [0, 1, 2].map(function (i) { return Math.round(r[k][i] + (r[k + 1][i] - r[k][i]) * f); }) + ')';
  }
  function plain(metric) { return metric.replace('bal acc', 'balanced accuracy').replace(' ↑', ', higher is better').replace(' ↓', ', lower is better'); }

  function drawTable() {
    var view = $('swap').checked ? 'alt' : 'native', by = pick('group'), all = $('all').checked;
    var d = BFB[pick('probe') + '|' + view + '|' + pick('metric')];
    var cols = d.cols.filter(function (c) { return all || c.sig; }), groups = [], hidden = d.cols.length - cols.length;
    cols.forEach(function (c) {
      var g = groups.find(function (x) { return x.id === c[by]; });
      if (!g) groups.push(g = { id: c[by], cols: [] });
      g.cols.push(c);
    });
    cols = [].concat.apply([], groups.map(function (g) { return g.cols; }));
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
    }).join('') + '</tbody>';
    $('state').textContent = (hidden ? hidden + ' of ' + d.cols.length + ' columns are hidden because no model is clearly above chance on them. ' : '') +
      (by_ ? 'Sorted by ' + by_.ds + ' ' + by_.task + '. Select the column again to go back to the average order.' : 'Models are listed by their average over the tasks above chance.');
  }

  function drawRest() {
    var probe = pick('probe'), view = $('swap').checked ? 'alt' : 'native';
    document.querySelectorAll('#lb tbody').forEach(function (tb) {
      var any = false;
      Array.from(tb.rows).forEach(function (r) {
        if (r.classList.contains('grp')) return;
        var on = tb.dataset.probe === probe && r.dataset.modes.split(' ').indexOf(view) >= 0;
        r.style.display = on ? '' : 'none'; any = any || on;
      });
      tb.style.display = any ? '' : 'none';
    });
    if (!window.Plotly || !gd || !gd.data) return;
    var vis = [], legend = [], cats = {}, seen = {};
    gd.data.forEach(function (t) {
      var on = t.meta && t.meta.probe === probe && t.meta.modes.indexOf(view) >= 0, ax = (t.xaxis || 'x').replace('x', 'xaxis');
      cats[ax] = cats[ax] || [];
      if (on && t.q1 && cats[ax].indexOf(t.x[0]) < 0) cats[ax].push(t.x[0]);
      var show = on && !!t.q1 && !seen[t.name];
      if (show) seen[t.name] = true;
      vis.push(on); legend.push(show);
    });
    var lay = { 'title.text': '', 'margin.t': 50, paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)', 'font.color': '#1d2a24', 'font.family': 'Inter, system-ui, sans-serif' };
    Object.keys(gd.layout).forEach(function (k) { if (!/^[xy]axis/.test(k)) return;
      lay[k + '.gridcolor'] = '#dfe6e1';
      if (k[0] === 'x') { lay[k + '.dtick'] = 1; lay[k + '.tickangle'] = 90; lay[k + '.tickfont.size'] = 9; }
    });
    Object.keys(cats).forEach(function (ax) { lay[ax + '.categoryarray'] = cats[ax]; });
    if (!rowOf) {
      // taller plots with only the space the model names need between rows
      var tops = {};
      Object.keys(gd.layout).forEach(function (k) { if (/^yaxis/.test(k)) tops[gd.layout[k].domain[1].toFixed(4)] = 1; });
      tops = Object.keys(tops).sort(function (a, b) { return b - a; });
      rowOf = function (k) { return tops.indexOf(gd.layout[k].domain[1].toFixed(4)); };
      var PLOT = 190, GAP = 150, H = tops.length * PLOT + (tops.length - 1) * GAP, dom = {};
      Object.keys(gd.layout).forEach(function (k) {
        if (!/^yaxis/.test(k)) return;
        var top = 1 - rowOf(k) * (PLOT + GAP) / H;
        dom[k + '.domain'] = [Math.max(0, top - PLOT / H), top];
      });
      Object.assign(lay, dom, { height: H + 300, 'margin.b': 250, 'legend.y': -160 / H });
    }
    Plotly.update(gd, { visible: vis, showlegend: legend, 'marker.size': 4, 'marker.line.width': 0.5 }, lay);
  }

  heat.addEventListener('click', function (e) {
    var b = e.target.closest('button[data-k]');
    if (!b) return;
    sortKey = sortKey === b.dataset.k ? null : b.dataset.k;
    drawTable();
    var again = heat.querySelector('button[data-k="' + b.dataset.k + '"]');
    if (again) again.focus({ preventScroll: true });
  });
  heat.addEventListener('mousemove', function (e) {
    var td = e.target.closest('td[data-tip]');
    if (!td) { tip.hidden = true; return; }
    var t = td.dataset.tip.split('|').map(esc);
    tip.innerHTML = '<b>' + t[0] + '</b>' + t[1] + '<br>' + t[2] + '<br>' + t[3] + '<br>' + t[4] + ' subjects';
    tip.hidden = false;
    tip.style.left = Math.min(e.clientX + 14, innerWidth - tip.offsetWidth - 8) + 'px';
    tip.style.top = (e.clientY + 18 + tip.offsetHeight > innerHeight ? e.clientY - tip.offsetHeight - 10 : e.clientY + 18) + 'px';
  });
  heat.addEventListener('mouseleave', function () { tip.hidden = true; });
  form.addEventListener('change', function (e) {
    drawTable();
    if (e.target.name === 'probe' || e.target.id === 'swap') drawRest();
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
  drawTable();
  if (window.Plotly && gd && gd.data) drawRest(); else window.addEventListener('load', drawRest);
})();
