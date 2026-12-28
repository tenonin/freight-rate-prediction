export const COLORS = { ridge: "#257de0", lightgbm: "#f47230", arima: "#00b894", smoothing: "#f2a600" };
export const AXIS = { tick: { fill: "#666", fontSize: 13 }, axisLine: false, tickLine: false };
export const money = (value, digits = 0) =>
  value.toLocaleString("en-US", { style: "currency", currency: "USD", minimumFractionDigits: digits, maximumFractionDigits: digits });
export const shortDay = (text) =>
  new Date(`${text}T00:00`).toLocaleDateString("en-US", { month: "short", day: "numeric" });

export function Page({ title, children, decision }) {
  return (
    <article>
      <h1>{title}</h1>
      {children}
      {decision && <p className="decision"><b>Decision</b>{decision}</p>}
    </article>
  );
}

export function Table({ head, rows, highlight, text }) {
  return (
    <div className="scroll">
      <table>
        <thead><tr>{head.map((h, i) => <th key={h} className={i && !text ? "num" : ""}>{h}</th>)}</tr></thead>
        <tbody>{rows.map((row, r) => (
          <tr key={r} className={r === highlight ? "win" : ""}>{row.map((c, i) => <td key={i} className={i && !text ? "num" : ""}>{c}</td>)}</tr>
        ))}</tbody>
      </table>
    </div>
  );
}

export function Tip({ active, payload, label, title = (x) => x, format }) {
  if (!active || !payload?.length) return null;
  return (
    <div className="tip"><b>{title(label)}</b>
      {payload.map((p) => <div key={p.dataKey}><i style={{ background: p.color }} />{p.name}: {format(p.value)}</div>)}
    </div>
  );
}
