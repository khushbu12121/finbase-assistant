export async function askQuestion(message, history) {
  let response;
  try {
    response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message, history }),
    });
  } catch {
    throw new Error("The server can't be reached. Check your connection and ask again.");
  }
  if (response.status === 429) {
    throw new Error("Too many questions in one minute. Wait a little and ask again.");
  }
  if (!response.ok) {
    throw new Error("The server had a problem with this question. Try asking again.");
  }
  return response.json();
}
