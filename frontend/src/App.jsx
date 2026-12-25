import { useEffect, useRef, useState } from "react";
import { askQuestion } from "./api.js";
import Passage from "./Passage.jsx";

const SUGGESTIONS = [
  "What will I pay if I close my personal loan after 18 months?",
  "Which card is cheapest for spending abroad?",
  "My UPI payment failed but money was deducted. When will I get it back?",
  "What do I need for a Video KYC call?",
];

function AnswerText({ text }) {
  const blocks = [];
  for (const raw of text.split("\n")) {
    const line = raw.replaceAll("**", "").trim();
    if (!line) continue;
    const item = line.match(/^[-•*] (.+)/);
    if (!item) blocks.push(line);
    else if (Array.isArray(blocks.at(-1))) blocks.at(-1).push(item[1]);
    else blocks.push([item[1]]);
  }
  return blocks.map((block, i) =>
    Array.isArray(block) ? (
      <ul key={i}>{block.map((item, j) => <li key={j}>{item}</li>)}</ul>
    ) : (
      <p key={i}>{block}</p>
    ),
  );
}

function Answer({ turn, open, onOpen }) {
  const { reply } = turn;
  return (
    <div className={`answer ${reply.status}`}>
      <AnswerText text={reply.answer} />
      {reply.unverified_numbers.length > 0 && (
        <p className="note">
          Not found in the policy text: {reply.unverified_numbers.join(", ")}. This may be a
          calculation, so check it before you rely on it.
        </p>
      )}
      {reply.sources.length > 0 && (
        <ul className="sources" aria-label="Sources">
          {reply.sources.map((source) => (
            <li key={source.id}>
              <button type="button" aria-pressed={open?.id === source.id} onClick={() => onOpen(source)}>
                <strong>Section {source.section}</strong> {source.document}
              </button>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

export default function App() {
  const [turns, setTurns] = useState([]);
  const [draft, setDraft] = useState("");
  const [passage, setPassage] = useState(null); // { source, answer }
  const end = useRef(null);
  const input = useRef(null);
  const waiting = turns.at(-1)?.state === "waiting";

  useEffect(() => {
    end.current?.scrollIntoView({ block: "end" });
  }, [turns]);

  async function ask(question) {
    const text = question.trim();
    if (!text || waiting) return;
    const history = turns
      .filter((turn) => turn.reply && turn.reply.status !== "unavailable")
      .slice(-3)
      .flatMap((turn) => [
        { role: "user", text: turn.question },
        { role: "assistant", text: turn.reply.answer.slice(0, 4000) },
      ]);
    const finish = (change) => setTurns((all) => [...all.slice(0, -1), { ...all.at(-1), ...change }]);

    setDraft("");
    setTurns((all) => [...all, { question: text, state: "waiting" }]);
    try {
      const reply = await askQuestion(text, history);
      finish({ state: "done", reply });
      setPassage(null);
    } catch (error) {
      finish({ state: "failed", error: error.message });
    }
    input.current?.focus();
  }

  function startOver() {
    setTurns([]);
    setPassage(null);
    input.current?.focus();
  }

  return (
    <div className={passage ? "app with-passage" : "app"}>
      <header className="bar">
        <span className="brand">FinBase support</span>
        {turns.length > 0 && (
          <button type="button" onClick={startOver} disabled={waiting}>New conversation</button>
        )}
      </header>

      <main>
        <div className="column">
          {turns.length === 0 && (
            <section className="intro">
              <h1>Ask about your loan, card, account, deposit, UPI or KYC</h1>
              <p>Answers come only from FinBase policy documents. Open a source to check the wording.</p>
              <ul>
                {SUGGESTIONS.map((question) => (
                  <li key={question}>
                    <button type="button" onClick={() => ask(question)}>{question}</button>
                  </li>
                ))}
              </ul>
            </section>
          )}
          <div aria-live="polite">
            {turns.map((turn, i) => (
              <article key={i}>
                <h2>{turn.question}</h2>
                {turn.state === "waiting" && <p className="status">Looking through the policies…</p>}
                {turn.state === "failed" && (
                  <p className="status failed">{turn.error}</p>
                )}
                {turn.reply && (
                  <Answer
                    turn={turn}
                    open={passage?.source}
                    onOpen={(source) => setPassage({ source, answer: turn.reply.answer })}
                  />
                )}
              </article>
            ))}
          </div>
          <div ref={end} />
        </div>
      </main>

      {passage && <Passage {...passage} onClose={() => setPassage(null)} />}

      <form
        onSubmit={(event) => {
          event.preventDefault();
          ask(draft);
        }}
      >
        <div className="column">
          <label htmlFor="question">Your question</label>
          <div className="entry">
            <input
              id="question"
              ref={input}
              value={draft}
              maxLength={500}
              autoComplete="off"
              autoFocus
              placeholder="English, Hindi or Hinglish"
              onChange={(event) => setDraft(event.target.value)}
            />
            <button type="submit" disabled={waiting || !draft.trim()}>Ask</button>
          </div>
          <p className="caution">Never share your PIN, OTP, CVV or full card number here.</p>
        </div>
      </form>
    </div>
  );
}
