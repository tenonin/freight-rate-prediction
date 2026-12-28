import { useCallback, useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import { Problem, Findings, Quality, Validation, Models } from "./story.jsx";
import { Training, Results } from "./results.jsx";
import { Simulator } from "./simulator.jsx";
import "./style.css";

const STEPS = [
  ["problem", "The problem", Problem],
  ["findings", "What the data shows", Findings],
  ["quality", "Data quality", Quality],
  ["validation", "Validation", Validation],
  ["models", "Models", Models],
  ["training", "Training logs", Training],
  ["results", "Results", Results],
  ["simulator", "Simulator", Simulator],
];
const fromHash = () => Math.max(0, STEPS.findIndex(([id]) => id === window.location.hash.slice(1)));

function App() {
  const [step, setStep] = useState(fromHash);
  const [data, setData] = useState(null);
  const [error, setError] = useState("");

  const go = useCallback((next) => {
    if (next < 0 || next >= STEPS.length) return;
    window.location.hash = STEPS[next][0];
  }, []);

  useEffect(() => {
    const onHash = () => { setStep(fromHash()); window.scrollTo(0, 0); };
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  useEffect(() => {
    const onKey = (event) => {
      if (event.target.closest("input, select, textarea")) return;
      if (event.key === "ArrowRight") go(step + 1);
      if (event.key === "ArrowLeft") go(step - 1);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [step, go]);

  useEffect(() => {
    Promise.all(["results", "training", "options"].map((name) =>
      fetch(`/api/${name}`).then((r) => { if (!r.ok) throw new Error(`${name}: ${r.status}`); return r.json(); })))
      .then(([results, training, options]) => setData({ results, training, options }))
      .catch((e) => setError(`Could not load the project data (${e.message}). Is app/server.py running?`));
  }, []);

  const Page = STEPS[step][2];
  return (
    <div className="shell">
      <nav aria-label="Project steps">
        <p className="brand">Freight rate prediction</p>
        <ol>
          {STEPS.map(([id, title], i) => (
            <li key={id}><a href={`#${id}`} aria-current={i === step ? "step" : undefined}><span>{i + 1}</span>{title}</a></li>
          ))}
        </ol>
      </nav>
      <main>
        {error ? <p className="notice" role="alert">{error}</p> : data ? <Page {...data} /> : <p>Loading project data…</p>}
        <footer>
          <button className="quiet" onClick={() => go(step - 1)} disabled={step === 0}>Previous</button>
          <button onClick={() => go(step + 1)} disabled={step === STEPS.length - 1}>
            {step < STEPS.length - 1 ? `Next: ${STEPS[step + 1][1]}` : "End"}
          </button>
        </footer>
      </main>
    </div>
  );
}

createRoot(document.getElementById("root")).render(<App />);
