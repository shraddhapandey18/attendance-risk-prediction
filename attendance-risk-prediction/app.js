const $ = (s) => document.querySelector(s);
const esc = (v) => String(v).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

const PRESETS = [
  ["Highest-risk students first", "SELECT * FROM v_at_risk_students ORDER BY risk_prob DESC;"],
  ["Pairs per risk level", "SELECT risk_level, COUNT(*) AS pairs FROM risk_report GROUP BY risk_level ORDER BY pairs DESC;"],
  ["Early warnings only", "SELECT student_name, course_name, attendance_pct, risk_prob\n  FROM v_at_risk_students\n WHERE alert_type = 'EARLY WARNING'\n ORDER BY risk_prob DESC;"],
  ["Attendance % using the function", "SELECT get_attendance_pct(2001, 1) AS pct;"],
  ["Mid-term features (view)", "SELECT * FROM v_student_features LIMIT 20;"],
  ["Training data with final outcome", "SELECT * FROM v_ml_dataset WHERE final_label IS NOT NULL LIMIT 20;"],
];
const FILES = ["03_plsql.sql", "01_schema.sql", "04_export_features.sql", "06_demo_queries.sql", "predict_risk.py"];

function table(el, cols, rows, cell) {
  el.innerHTML = "<thead><tr>" + cols.map((c) => `<th>${esc(c)}</th>`).join("") + "</tr></thead><tbody>" +
    rows.map((r, i) => `<tr data-i="${i}">` + r.map((v, j) => `<td>${cell ? cell(cols[j], v) : esc(v ?? "NULL")}</td>`).join("") + "</tr>").join("") + "</tbody>";
}

async function main() {
  const [SQL, buf, model] = await Promise.all([
    initSqlJs({ locateFile: (f) => "vendor/" + f }),
    fetch("attendance.db").then((r) => r.arrayBuffer()),
    fetch("model.json").then((r) => r.json()),
  ]);
  const db = new SQL.Database(new Uint8Array(buf));
  const all = (sql) => { const r = db.exec(sql)[0]; return r ? r.values.map((v) => Object.fromEntries(r.columns.map((c, i) => [c, v[i]]))) : []; };
  const one = (sql) => db.exec(sql)[0].values[0][0];

  // the Oracle function get_attendance_pct, for the SQL console
  const pct = new Map(all("SELECT student_id s, course_id c, ROUND(100.0*SUM(CASE WHEN status='P' THEN 1 ELSE 0 END)/COUNT(*),2) p FROM attendance GROUP BY 1,2").map((r) => [r.s + "|" + r.c, r.p]));
  db.create_function("get_attendance_pct", (s, c) => pct.get(s + "|" + c) ?? null);

  // ---- key numbers ----
  const flagged = one("SELECT COUNT(*) FROM v_at_risk_students");
  const early = one("SELECT COUNT(*) FROM v_at_risk_students WHERE alert_type='EARLY WARNING'");
  const tiles = [[model.n_train, "completed student-course pairs used to train"], [(model.model_acc * 100).toFixed(0) + "%", "model accuracy (cross-validated)"],
    [(model.rule_acc * 100).toFixed(0) + "%", "accuracy of the simple “below 75% now” rule"], [flagged, "flagged HIGH or MEDIUM risk"], [early, "early warnings (still ≥ 75% today)"]];
  $("#stats").innerHTML = tiles.map(([b, s]) => `<div class="tile"><b>${b}</b><span>${s}</span></div>`).join("");
  const [[tn, fp], [fn, tp]] = model.confusion;
  $("#acc").textContent = `10-fold cross-validation on ${model.n_train} finished student-course pairs: the model is right ${(model.model_acc * 100).toFixed(0)}% of the time versus ${(model.rule_acc * 100).toFixed(0)}% for the rule “already below 75% at mid-term”. Of ${tn + fp} students who were safe, ${tn} were predicted safe; of ${fn + tp} who ended below 75%, ${tp} were caught.`;

  // ---- at-risk table ----
  const rows = all("SELECT * FROM v_at_risk_students ORDER BY risk_prob DESC");
  let filter = "all", shown = [];
  const cols = ["Student", "Course", "Attendance", "Risk", "Level", "Alert"];
  function drawRisk() {
    const q = $("#search").value.trim().toLowerCase();
    shown = rows.filter((r) => (filter === "all" || r.alert_type === filter) && r.student_name.toLowerCase().includes(q));
    table($("#risk"), cols, shown.map((r) => [r.student_name, r.course_name, r.attendance_pct, r.risk_prob, r.risk_level, r.alert_type]), (c, v) =>
      c === "Attendance" ? v.toFixed(1) + "%" : c === "Risk" ? Math.round(v * 100) + "%" : c === "Level" ? `<span class="badge ${v}">${v}</span>` : esc(v));
    $("#strip").hidden = true;
  }
  document.querySelectorAll(".chip[data-f]").forEach((b) => b.onclick = () => {
    filter = b.dataset.f; document.querySelectorAll(".chip[data-f]").forEach((x) => x.classList.toggle("on", x === b)); drawRisk();
  });
  $("#search").oninput = drawRisk;
  $("#risk").onclick = (e) => {
    const tr = e.target.closest("tbody tr"); if (!tr) return;
    document.querySelectorAll("#risk tr.sel").forEach((x) => x.classList.remove("sel")); tr.classList.add("sel");
    const r = shown[+tr.dataset.i];
    const cls = all(`SELECT c.course_name, a.class_no, a.status FROM attendance a JOIN course c USING (course_id) WHERE a.student_id=${r.student_id} ORDER BY a.course_id, a.class_no`);
    const by = {}; cls.forEach((x) => (by[x.course_name] ||= []).push(x.status));
    $("#strip").innerHTML = `<h3>${esc(r.student_name)}: classes 1 to 24</h3>` + Object.entries(by).map(([n, s]) =>
      `<p>${esc(n)}: ${s.filter((x) => x === "P").length} of ${s.length} attended</p><div class="cells">${s.map((x) => `<i class="${x}" title="${x === "P" ? "Present" : "Absent"}"></i>`).join("")}</div>`).join("");
    $("#strip").hidden = false;
  };
  drawRisk();

  // ---- what-if model ----
  const level = (p) => (p >= 0.7 ? "HIGH" : p >= 0.4 ? "MEDIUM" : "LOW");
  function predict() {
    const x = [1, 2, 3].map((i) => +$("#s" + i).value); [1, 2, 3].forEach((i) => ($("#o" + i).textContent = x[i - 1]));
    const z = x.reduce((a, v, i) => a + model.coef[i] * (v - model.mean[i]) / model.scale[i], model.intercept);
    const p = 1 / (1 + Math.exp(-z)), L = level(p);
    $("#bar").style.width = p * 100 + "%"; $("#bar").style.background = `var(--${L === "HIGH" ? "high" : L === "MEDIUM" ? "med" : "low"})`;
    $("#prob").innerHTML = `${Math.round(p * 100)}% chance of finishing below 75% <span class="badge ${L}">${L}</span>`;
    $("#verdict").textContent = x[0] >= 75 && p >= 0.4 ? "Still at or above 75% today, but the model raises an early warning." :
      x[0] < 75 ? "Already below 75% today." : "No warning: the model expects this student to stay above 75%.";
  }
  ["#s1", "#s2", "#s3"].forEach((s) => ($(s).oninput = predict)); predict();

  // ---- SQL console ----
  $("#preset").innerHTML = PRESETS.map(([l], i) => `<option value="${i}">${l}</option>`).join("");
  $("#preset").onchange = () => { $("#sql").value = PRESETS[$("#preset").value][1]; run(); };
  $("#tables").innerHTML = all("SELECT name FROM sqlite_master WHERE name NOT LIKE 'sqlite_%' ORDER BY type DESC, name").map((r) => `<code>${r.name}</code>`).join("");
  $("#tables").onclick = (e) => { if (e.target.tagName === "CODE") { $("#sql").value = `SELECT * FROM ${e.target.textContent} LIMIT 20;`; run(); } };
  function run() {
    $("#out").innerHTML = ""; $("#msg").textContent = "";
    try {
      const r = db.exec($("#sql").value);
      if (!r.length) { $("#msg").textContent = "Statement ran. No rows returned."; return; }
      const last = r[r.length - 1], rowsOut = last.values.slice(0, 200);
      table($("#out"), last.columns, rowsOut);
      $("#msg").textContent = `${last.values.length} row(s)` + (last.values.length > 200 ? ", showing the first 200" : "");
    } catch (e) { $("#msg").textContent = "Error: " + e.message; }
  }
  $("#run").onclick = run;
  $("#sql").value = PRESETS[0][1]; run();

  // ---- Oracle source tabs ----
  $("#tabs").innerHTML = FILES.map((f, i) => `<button class="chip${i ? "" : " on"}" role="tab">${f}</button>`).join("");
  async function show(f) { $("#code").textContent = await fetch("sql/" + f).then((r) => r.text()); }
  $("#tabs").onclick = (e) => { if (e.target.tagName !== "BUTTON") return;
    document.querySelectorAll("#tabs .chip").forEach((x) => x.classList.toggle("on", x === e.target)); show(e.target.textContent); };
  show(FILES[0]);
}
main().catch((e) => { $("#stats").innerHTML = `<p class="muted">Could not load the database: ${esc(e.message)}</p>`; });
