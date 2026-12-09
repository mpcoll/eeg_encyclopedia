/**
 * Interactive decision guide: a short question flow ending in a recommendation,
 * alternatives and caveats. The tree is passed as plain data from MDX.
 */
import { useState } from 'react';

export interface GuideQuestion {
  q: string;
  help?: string;
  options: { label: string; to: string }[];
}

export interface GuideResult {
  result: string;
  href?: string;
  body: string;
  caveats?: string[];
  alternatives?: { label: string; href?: string; why: string }[];
}

export type GuideNode = GuideQuestion | GuideResult;

const isResult = (n: GuideNode): n is GuideResult => 'result' in n;

export default function DecisionGuide(props: { start: string; nodes: Record<string, GuideNode> }) {
  const { start, nodes } = props;
  const [path, setPath] = useState<{ id: string; choice?: number }[]>([{ id: start }]);
  const current = nodes[path[path.length - 1].id];

  const choose = (i: number, to: string) => {
    const next = [...path];
    next[next.length - 1] = { ...next[next.length - 1], choice: i };
    setPath([...next, { id: to }]);
  };
  const back = (k: number) => setPath(path.slice(0, k + 1).map((p, j) => (j === k ? { id: p.id } : p)));

  return (
    <div className="guide">
      {path.slice(0, -1).map((p, k) => {
        const n = nodes[p.id] as GuideQuestion;
        return (
          <div key={k} className="guide-answered">
            <span className="guide-q">{n.q}</span>
            <span className="guide-a">{n.options[p.choice!].label}</span>
            <button type="button" className="guide-change" onClick={() => back(k)}>change</button>
          </div>
        );
      })}
      {isResult(current) ? (
        <div className="guide-result">
          <div className="guide-label">Recommendation</div>
          <h4>{current.href ? <a href={current.href}>{current.result}</a> : current.result}</h4>
          <p>{current.body}</p>
          {current.caveats && current.caveats.length > 0 && (
            <>
              <div className="guide-label">Watch out for</div>
              <ul>{current.caveats.map((c, i) => <li key={i}>{c}</li>)}</ul>
            </>
          )}
          {current.alternatives && current.alternatives.length > 0 && (
            <>
              <div className="guide-label">Alternatives</div>
              <ul>
                {current.alternatives.map((a, i) => (
                  <li key={i}>
                    {a.href ? <a href={a.href}>{a.label}</a> : <b>{a.label}</b>}: {a.why}
                  </li>
                ))}
              </ul>
            </>
          )}
          <button type="button" className="guide-restart" onClick={() => setPath([{ id: start }])}>Start over</button>
        </div>
      ) : (
        <div className="guide-current">
          <p className="guide-question">{current.q}</p>
          {current.help && <p className="guide-help">{current.help}</p>}
          <div className="guide-options">
            {current.options.map((o, i) => (
              <button key={i} type="button" onClick={() => choose(i, o.to)}>{o.label}</button>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
