const chatLog = document.getElementById("chatLog");
const form = document.getElementById("composerForm");
const input = document.getElementById("userInput");

function addMessage(text, sender, meta) {
  const wrap = document.createElement("div");
  wrap.className = `msg ${sender}`;

  const bubble = document.createElement("div");
  bubble.className = "bubble";
  bubble.textContent = text;
  wrap.appendChild(bubble);

  if (sender === "bot" && meta) {
    const metaEl = document.createElement("div");
    metaEl.className = "meta";
    metaEl.textContent = meta;
    wrap.appendChild(metaEl);
  }

  chatLog.appendChild(wrap);
  chatLog.scrollTop = chatLog.scrollHeight;
}

async function sendMessage(text) {
  addMessage(text, "user");
  input.value = "";

  try {
    const res = await fetch("/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: text })
    });
    const data = await res.json();

    if (data.error) {
      addMessage("Something went wrong. Please try again.", "bot");
      return;
    }

    const meta = `Intent: ${data.intent} · Confidence: ${(data.confidence * 100).toFixed(0)}%`;
    addMessage(data.response, "bot", meta);
  } catch (err) {
    addMessage("Could not reach the server. Please check your connection.", "bot");
  }
}

form.addEventListener("submit", (e) => {
  e.preventDefault();
  const text = input.value.trim();
  if (!text) return;
  sendMessage(text);
});

document.querySelectorAll(".topics li").forEach((item) => {
  item.addEventListener("click", () => {
    const q = item.getAttribute("data-q");
    if (q) sendMessage(q);
  });
});
