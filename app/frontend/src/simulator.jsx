import { useEffect, useState } from "react";
import { CartesianGrid, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { AXIS, COLORS, Page, Tip, money, shortDay } from "./shared.jsx";

const START = { pickup: "Lexington", delivery: "Fort Wayne", equipment: "Dry Van", weight: 32000, date: "2025-12-15" };

export function Simulator({ options }) {
  const [load, setLoad] = useState(START);
  const [model, setModel] = useState("ridge");
  const [answer, setAnswer] = useState(null);
  const [error, setError] = useState("");
  const set = (key) => (event) => setLoad({ ...load, [key]: event.target.value });

  useEffect(() => {
    const stop = new AbortController();
    const timer = setTimeout(async () => {
      const weight = Number(load.weight);
      if (!(weight >= 1000 && weight <= 47500)) return setError("Enter a weight from 1,000 to 47,500 lb.");
      if (!load.date) return setError("Choose a date from November 1 to December 31, 2025.");
      try {
        const reply = await fetch("/api/predict", { method: "POST", signal: stop.signal, headers: { "Content-Type": "application/json" }, body: JSON.stringify({ ...load, weight }) });
        const body = await reply.json();
        if (!reply.ok) return setError(typeof body.detail === "string" ? body.detail : "Check the values and try again.");
        setAnswer(body); setError("");
      } catch (e) { if (e.name !== "AbortError") setError("The server did not answer. Is app/server.py running?"); }
    }, 250);
    return () => { clearTimeout(timer); stop.abort(); };
  }, [load]);

  const cities = options.cities.map((c) => <option key={c.name} value={c.name}>{c.name}{c.new ? " (new city)" : ""}</option>);
  const chosen = answer?.models.find((m) => m.id === model);
  const flat = model === "arima" || model === "smoothing";
  return (
    <Page title="Price a load">
      <form className="inputs" onSubmit={(e) => e.preventDefault()}>
        <label>Pickup<select value={load.pickup} onChange={set("pickup")}>{cities}</select></label>
        <label>Delivery<select value={load.delivery} onChange={set("delivery")}>{cities}</select></label>
        <label>Equipment<select value={load.equipment} onChange={set("equipment")}>{options.equipment.map((e) => <option key={e}>{e}</option>)}</select></label>
        <label>Weight (lb)<input type="number" min="1000" max="47500" step="500" value={load.weight} onChange={set("weight")} /></label>
        <label>Date<input type="date" min={options.first_date} max={options.last_date} value={load.date} onChange={set("date")} /></label>
      </form>
      {error && <p className="notice" role="alert">{error}</p>}
      {answer && chosen && (
        <div className={error ? "stale" : ""}>
          <div className="cards" role="group" aria-label="Model">{answer.models.map((m) => (
            <button key={m.id} aria-pressed={m.id === model} onClick={() => setModel(m.id)}>
              <span><i style={{ background: COLORS[m.id] }} />{m.name}{m.id === "ridge" ? " (final)" : ""}</span>
              <b>{money(m.price)}</b>
              <small>{money(m.per_mile, 2)} per mile. Average error {money(m.average_error)}</small>
            </button>))}
          </div>
          <p>{answer.miles.toLocaleString("en-US")} miles, {answer.distance_source}.
            {answer.new_cities.length > 0 && ` ${answer.new_cities.join(" and ")} never appeared in training, so expect a larger error.`}</p>
          {flat && <p className="notice">{chosen.name} uses one rate per mile per day for every load. Changing the equipment or weight does not change its price, which is why it lost.</p>}
          <h2>{chosen.name}: this load on every day</h2>
          <ResponsiveContainer width="100%" height={270}>
            <LineChart data={answer.daily} margin={{ top: 18, right: 20, left: 5 }}>
              <CartesianGrid vertical={false} stroke="#e7e7e7" />
              <XAxis dataKey="date" tickFormatter={shortDay} minTickGap={45} {...AXIS} />
              <YAxis domain={["auto", "auto"]} tickFormatter={(v) => money(v)} width={62} {...AXIS} />
              <Tooltip content={<Tip title={shortDay} format={(v) => money(v, 2)} />} />
              <ReferenceLine x={load.date} stroke="#666" strokeDasharray="4 4" label={{ value: shortDay(load.date), position: "top", fill: "#666", fontSize: 13 }} />
              <Line dataKey={model} name={chosen.name} stroke={COLORS[model]} strokeWidth={2.5} dot={false} isAnimationActive={false} />
            </LineChart>
          </ResponsiveContainer>
        </div>
      )}
    </Page>
  );
}
