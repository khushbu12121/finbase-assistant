const NUMBER = /\d[\d,]*(?:\.\d+)?/g;
const value = (text) => parseFloat(text.replace(/,/g, ""));

/** Marks the figures of the answer inside the policy text, so they can be checked at a glance. */
function Marked({ text, figures }) {
  const parts = [];
  let end = 0;
  for (const match of text.matchAll(NUMBER)) {
    if (!figures.has(value(match[0]))) continue;
    parts.push(text.slice(end, match.index), <mark key={match.index}>{match[0]}</mark>);
    end = match.index + match[0].length;
  }
  return [...parts, text.slice(end)];
}

/** A table row is stored as "Column: value; Column: value". */
function tableRow(line) {
  const cells = line.split("; ").map((cell) => {
    const colon = cell.indexOf(": ");
    return colon > 0 ? [cell.slice(0, colon), cell.slice(colon + 2)] : null;
  });
  return cells.length > 1 && cells.every(Boolean) ? cells : null;
}

export default function Passage({ source, answer, onClose }) {
  const figures = new Set((answer.match(NUMBER) || []).map(value));
  return (
    <aside className="passage" aria-label="Source passage">
      <header>
        <h2>{source.title}</h2>
        <button type="button" className="close" onClick={onClose}>Close</button>
      </header>
      <p className="where">
        {source.document}
        <br />
        Section {source.section}, page {source.page} of {source.file}
      </p>
      <div className="excerpt">
        {source.excerpt.split("\n").map((line, i) => {
          const row = tableRow(line);
          return row ? (
            <dl key={i}>
              {row.map(([name, cell]) => (
                <div key={name}>
                  <dt>{name}</dt>
                  <dd><Marked text={cell} figures={figures} /></dd>
                </div>
              ))}
            </dl>
          ) : (
            <p key={i}><Marked text={line.replace(/^• /, "")} figures={figures} /></p>
          );
        })}
      </div>
    </aside>
  );
}
