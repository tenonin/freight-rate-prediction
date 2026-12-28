import { useState } from "react";
import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { AXIS, Page, Table, Tip, money } from "./shared.jsx";

const NAMES = { model: "Model", epochs: "Epochs", batch_size: "Batch size", learning_rate: "Starting learning rate", alpha: "alpha (L2 penalty)", optimizer: "Optimizer", seed: "Seed", learning_rate_schedule: "Learning rate schedule", region_width_degrees: "Region width (degrees)", loss: "Loss", target: "Target", device: "Device", features: "Features", training_loads: "Training loads", corrupted_prices_removed: "Corrupted prices removed", final_ridge_loss: "Final Ridge loss", final_train_error_percent: "Final training error" };
const show = (key, v) => key === "final_train_error_percent" ? `${v.toFixed(2)}%` : key === "final_ridge_loss" ? v.toFixed(4) : typeof v === "number" ? v.toLocaleString("en-US") : v;
const CHARTS = {
  train_error_percent: ["Training error", (v) => `${v.toFixed(2)}%`, [1.5, 3]],
  ridge_loss: ["Ridge loss", (v) => v.toFixed(4), [0.02, 0.1]],
  learning_rate: ["Learning rate", (v) => v.toFixed(4), [0, 0.01]],
};
const PER_PAGE = 10;

export function Training({ training }) {
  const [metric, setMetric] = useState("train_error_percent");
  const [page, setPage] = useState(0);
  const { settings, epochs, check } = training;
  const [name, format, domain] = CHARTS[metric];
  const last = Math.ceil(epochs.length / PER_PAGE) - 1;
  const csv = ["epoch,learning_rate,ridge_loss,train_error_percent", ...epochs.map((e) => [e.epoch, e.learning_rate, e.ridge_loss, e.train_error_percent].join(","))].join("\n");
  const errors = [...check.matchAll(/average MAE: ([\d.]+)/g)].map((m) => `$${m[1]}`);
  return (
    <Page title={`Ridge Regression, ${settings.epochs.toLocaleString("en-US")} epochs on the GPU`}>
      <p className="lead">Most of the learning happens in the first five epochs. On future months, the error is {errors[1]}, against {errors[0]} for the exact solution, so training converged.</p>
      <div className="split wide-left">
        <div className="chart">
          <div className="tabs" role="group" aria-label="Chart metric">{Object.entries(CHARTS).map(([key, [label]]) => (
            <button key={key} aria-pressed={key === metric} onClick={() => setMetric(key)}>{label}</button>))}</div>
          <ResponsiveContainer width="100%" height={330}>
            <LineChart data={epochs} margin={{ top: 10, right: 15, left: 5 }}>
              <CartesianGrid vertical={false} stroke="#e7e7e7" />
              <XAxis dataKey="epoch" type="number" domain={[0, epochs.length]} {...AXIS} />
              <YAxis domain={domain} allowDataOverflow tickFormatter={format} width={62} {...AXIS} />
              <Tooltip content={<Tip title={(x) => `Epoch ${x}`} format={format} />} />
              <Line dataKey={metric} name={name} stroke="#257de0" strokeWidth={2} dot={false} isAnimationActive={false} />
            </LineChart>
          </ResponsiveContainer>
        </div>
        <div><h2>Settings</h2><Table head={["Setting", "Value"]} rows={Object.entries(settings).map(([k, v]) => [NAMES[k] ?? k, show(k, v)])} /></div>
      </div>
      <h2>Full log</h2>
      <Table head={["Epoch", "Ridge loss", "Training error", "Learning rate"]}
        rows={epochs.slice(page * PER_PAGE, (page + 1) * PER_PAGE).map((e) => [e.epoch, e.ridge_loss.toFixed(5), `${e.train_error_percent.toFixed(3)}%`, e.learning_rate.toFixed(6)])} />
      <div className="pager">
        <button className="quiet" onClick={() => setPage(0)} disabled={page === 0}>First</button>
        <button className="quiet" onClick={() => setPage(page - 1)} disabled={page === 0}>Earlier epochs</button>
        <span>Epochs {page * PER_PAGE + 1} to {Math.min((page + 1) * PER_PAGE, epochs.length)} of {epochs.length.toLocaleString("en-US")}</span>
        <button className="quiet" onClick={() => setPage(page + 1)} disabled={page === last}>Later epochs</button>
        <button className="quiet" onClick={() => setPage(last)} disabled={page === last}>Last</button>
        <a href={`data:text/csv;charset=utf-8,${encodeURIComponent(csv)}`} download="ridge_epochs.csv">Download the log (CSV)</a>
      </div>
    </Page>
  );
}

export function Results({ results }) {
  const by = Object.fromEntries(results.models.map((m) => [m.model, m]));
  const ranked = [...results.models].sort((a, b) => a.MAE - b.MAE);
  const ridge = by["Ridge Regression"], base = by["rate table (baseline)"];
  return (
    <Page title={`Expected error: about ${money(ridge.MAE)} per load`}>
      <p className="lead">That is {ridge["MAPE%"].toFixed(1)}% of the price, against {money(base.MAE)} for a simple rate table. Measured on future months, without corrupted prices.</p>
      <div className="split wide-left">
        <img src="/december/candidate_december.png" alt="Official December chart: the predicted rate moves in weekly waves and climbs from $821 to $874" />
        <div>
          <h2>Reading the December chart</h2>
          <p>Only the date changes. The waves follow <code>market_index</code>. The climb is mostly a quarter-end premium of up to about 3%, seen in March, June and September.</p>
        </div>
      </div>
      <h2>All tested models</h2>
      <Table highlight={ranked.findIndex((m) => m.model === "Ridge Regression")}
        head={["Model", "Average error", "Error %", "RMSE", "Average error with corrupted prices", "New cities"]}
        rows={ranked.map((m) => [m.model, money(m.MAE, 1), `${m["MAPE%"].toFixed(1)}%`, money(m.RMSE), money(m["MAE all rows"]), money(m["MAE new cities"], 1)])} />
      <h2>Limits</h2>
      <ul>
        <li>The features were designed after exploring all ten months, so the measured error is somewhat optimistic.</li>
        <li>The December climb relies on three earlier quarter ends.</li>
        <li>Christmas and New Year are not modeled, because the labeled data stops in October.</li>
      </ul>
    </Page>
  );
}
