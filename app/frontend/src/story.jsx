import { Bar, BarChart, LabelList, ResponsiveContainer, XAxis, YAxis } from "recharts";
import { AXIS, Page, Table, money } from "./shared.jsx";

const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct"];

export function Problem() {
  return (
    <Page title="Learn from ten months, price the next two" decision="Predict the rate per mile, then multiply by distance. The final answer is always in dollars.">
      <p className="lead">Each load has a lane, a distance, a truck type, a weight and a date. The goal is its price: <code>posted_rate</code>.</p>
      <div className="timeline" role="img" aria-label="January to October are labeled; November and December must be predicted">
        <div className="known"><b>48,000 loads with prices</b>January to October 2025</div>
        <div className="unknown"><b>12,000 loads to price</b>November and December</div>
      </div>
      <h2>Is it a time series?</h2>
      <p>Only partly. A classic time series has one value per day. Here, about 200 different loads share the same day, each with its own price. So this is a regression with time effects: the load sets most of the price, and the date moves the market level.</p>
    </Page>
  );
}

function shade(v) {
  const [r, g, b] = v >= 0 ? [35, 112, 205] : [201, 58, 59];
  const mix = (c) => Math.round(239 + (c - 239) * Math.abs(v));
  return { background: `rgb(${mix(r)},${mix(g)},${mix(b)})`, color: Math.abs(v) > 0.6 ? "#fff" : "#191919" };
}

export function Findings({ results }) {
  return (
    <Page title="One column copies the price, then mirrors it" decision="quote_signal is not used. Nothing in the labeled data says which rule applies in November and December.">
      <p className="lead">Correlation of each feature with the rate per mile, month by month. Every row is steady except <code>quote_signal</code>.</p>
      <div className="scroll">
        <table className="heat">
          <thead><tr><th>Feature</th>{MONTHS.map((m) => <th key={m}>{m}</th>)}</tr></thead>
          <tbody>{results.stability.map(({ feature, values }) => (
            <tr key={feature} className={feature === "quote_signal" ? "mark" : ""}>
              <th>{feature}</th>{values.map((v, i) => <td key={i} style={shade(v)}>{v.toFixed(2)}</td>)}
            </tr>
          ))}</tbody>
        </table>
      </div>
      <p>For a signal of 1.60 on a 1,000-mile load, the “copy” rule gives $1,600 and the “mirror” rule gives $2,550.</p>
    </Page>
  );
}

export function Quality() {
  return (
    <Page title="677 prices do not make sense" decision="Remove corrupted prices from training only, and report test errors with and without them.">
      <div className="split">
        <img src="/figures/02_price_outliers.png" alt="Histogram: normal loads sit around 1x the typical rate, with two separate groups below 0.5x and above 2x" />
        <div>
          <p className="lead">1.4% of loads cost under half or over twice the typical rate, with almost nothing in between.</p>
          <p>Similar loads on the same lanes had normal prices, and the bad ones appear at about the same rate in every month. That looks like an error, not a market event.</p>
        </div>
      </div>
      <Table text head={["Other issue", "What we did"]} rows={[
        ["Negative weights (292 in training)", "Used the absolute value: they are priced like normal loads"],
        ["Missing weight", "Training median"],
        ["Missing market_index", "Median of the same day"],
        ["8 cities that never appear in training", "Describe a city by its position on the map"],
      ]} />
    </Page>
  );
}

const SPLIT_NAMES = { "signal + month": "With quote_signal and month", signal: "With quote_signal", "no signal + month": "With month only", "no signal": "Neither" };

export function Validation({ results }) {
  const rows = [...results.split].sort((a, b) => a["random split"] - b["random split"])
    .map((r) => ({ name: SPLIT_NAMES[r.features], random: r["random split"], future: r["future avg"] }));
  return (
    <Page title="A random split picks the wrong model" decision="Always train on the past and test on the two months that follow, three times.">
      <p className="lead">The same LightGBM, tested in two ways. The favorite of the random split has the largest error on future months.</p>
      <div className="split">
        <div className="chart">
          <ResponsiveContainer width="100%" height={290}>
            <BarChart data={rows} layout="vertical" margin={{ left: 10, right: 45 }} barGap={2}>
              <XAxis type="number" hide /><YAxis type="category" dataKey="name" width={150} {...AXIS} />
              <Bar dataKey="random" name="Random split" fill="#b6d5f8" radius={[0, 4, 4, 0]} isAnimationActive={false}><LabelList position="right" formatter={(v) => money(v)} fill="#191919" /></Bar>
              <Bar dataKey="future" name="Future months" fill="#257de0" radius={[0, 4, 4, 0]} isAnimationActive={false}><LabelList position="right" formatter={(v) => money(v)} fill="#191919" /></Bar>
            </BarChart>
          </ResponsiveContainer>
          <p className="key"><i style={{ background: "#b6d5f8" }} />Random split<i style={{ background: "#257de0" }} />Future months (average error)</p>
        </div>
        <Table text head={["Train", "Test"]} rows={[["Jan to Apr", "May, Jun"], ["Jan to Jun", "Jul, Aug"], ["Jan to Aug", "Sep, Oct"]]} />
      </div>
      <p>A second test hides eight random cities, because the final file has eight cities that training never saw.</p>
    </Page>
  );
}

const SHOWN = { "Ridge Regression": "Ridge Regression", "LightGBM, slower and longer": "LightGBM (best of 3)", "rate table (baseline)": "Rate table (baseline)", ARIMA: "ARIMA", "exponential smoothing": "Exponential smoothing" };
const PARTS = { "Ridge, no market_index level": "Daily market_index", "Ridge, no trend": "Trend", "Ridge, no quarter end": "Quarter end", "Ridge, no region": "Region" };

export function Models({ results }) {
  const by = Object.fromEntries(results.models.map((m) => [m.model, m]));
  return (
    <Page title="The simplest strong model won" decision="Ridge Regression. It won all three rounds, and its effects can be explained one by one.">
      <p className="lead">Every model worked alone, with the same rounds, cleaning and metric. Average error in dollars:</p>
      <Table highlight={0} head={["Model", "May-Jun", "Jul-Aug", "Sep-Oct", "Average", "New cities"]}
        rows={Object.entries(SHOWN).map(([key, name]) => [name, ...["May-Jun", "Jul-Aug", "Sep-Oct", "MAE", "MAE new cities"].map((c) => money(by[key][c], 1))])} />
      <div className="split">
        <div>
          <h2>Why did ARIMA lose?</h2>
          <p>ARIMA and exponential smoothing forecast one rate per mile per day. They cannot tell a Reefer from a Dry Van.</p>
        </div>
        <div className="chart">
          <h2>Ridge error when one part is removed</h2>
          <ResponsiveContainer width="100%" height={170}>
            <BarChart layout="vertical" margin={{ left: 10, right: 45 }} data={[{ name: "Nothing (full model)", v: by["Ridge Regression"].MAE }, ...Object.entries(PARTS).map(([k, name]) => ({ name, v: by[k].MAE }))]}>
              <XAxis type="number" hide /><YAxis type="category" dataKey="name" width={150} {...AXIS} />
              <Bar dataKey="v" fill="#257de0" radius={[0, 4, 4, 0]} isAnimationActive={false}><LabelList position="right" formatter={(v) => money(v)} fill="#191919" /></Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>
    </Page>
  );
}
