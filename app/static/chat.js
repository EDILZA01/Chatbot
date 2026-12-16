"use strict";

const form = document.getElementById("chat-form");
const input = document.getElementById("message");
const sendButton = document.getElementById("send-button");
const resetButton = document.getElementById("reset-button");
const debugButton = document.getElementById("debug-button");
const debugOutput = document.getElementById("debug-output");
const messages = document.getElementById("messages");
const status = document.getElementById("status");
const emergencyActions = document.getElementById("emergency-actions");

let sessionId = null;
let finalized = false;
let busy = false;

function addMessage(text, kind, emergency) {
  const paragraph = document.createElement("p");
  paragraph.className = `message message-${kind}${emergency ? " emergency-message" : ""}`;
  if (emergency) {
    paragraph.setAttribute("role", "alert");
  }
  paragraph.textContent = text;
  messages.appendChild(paragraph);
  messages.scrollTop = messages.scrollHeight;
}

function setBusy(value) {
  busy = value;
  sendButton.disabled = value || finalized;
  resetButton.disabled = value;
  input.disabled = value || finalized;
}

function setStatus(text) {
  status.textContent = text;
}

function showEmergencyPhones(phones) {
  emergencyActions.replaceChildren();
  for (const phone of phones) {
    if (!/^\+?[0-9][0-9 -]{1,19}$/.test(phone.numero)) {
      continue;
    }
    const link = document.createElement("a");
    link.href = `tel:${phone.numero.replace(/[ -]/g, "")}`;
    link.textContent = `Llamar a ${phone.nombre}: ${phone.numero}`;
    emergencyActions.appendChild(link);
  }
  emergencyActions.hidden = emergencyActions.childElementCount === 0;
}

async function postJson(url, payload) {
  const response = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const result = await response.json();
  if (!response.ok) {
    const detail = typeof result.detail === "string"
      ? result.detail
      : "No se pudo procesar la solicitud. Revisa los datos e inténtalo nuevamente.";
    throw new Error(detail);
  }
  return result;
}

function applyResult(result) {
  sessionId = result.session_id;
  addMessage(result.respuesta, "assistant", result.alerta);
  finalized = result.finalizado;
  if (result.alerta) {
    showEmergencyPhones(result.telefonos);
    setStatus("Emergencia: busca atención inmediata.");
  } else {
    emergencyActions.replaceChildren();
    emergencyActions.hidden = true;
    setStatus("Puedes responder o añadir más información cuando quieras.");
  }
  sendButton.disabled = finalized || busy;
  input.disabled = finalized || busy;
}

input.addEventListener("keydown", (event) => {
  if (event.key !== "Enter" || event.shiftKey || event.isComposing) {
    return;
  }
  event.preventDefault();
  form.requestSubmit();
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const message = input.value.trim();
  if (!message || busy || finalized) {
    return;
  }
  addMessage(message, "user", false);
  input.value = "";
  setBusy(true);
  setStatus("Preparando orientación…");
  try {
    const result = await postJson("/chat", { session_id: sessionId, mensaje: message });
    applyResult(result);
  } catch (error) {
    setStatus(error.message);
  } finally {
    setBusy(false);
    if (!finalized) {
      input.focus();
    }
  }
});

resetButton.addEventListener("click", async () => {
  if (busy) {
    return;
  }
  setBusy(true);
  try {
    const result = await postJson("/reset", { session_id: sessionId });
    messages.replaceChildren();
    emergencyActions.replaceChildren();
    emergencyActions.hidden = true;
    debugOutput.textContent = "";
    debugOutput.hidden = true;
    finalized = false;
    applyResult(result);
  } catch (error) {
    setStatus(error.message);
  } finally {
    setBusy(false);
    input.focus();
  }
});

debugButton.addEventListener("click", async () => {
  if (!sessionId) {
    setStatus("Inicia una consulta antes de solicitar la explicación.");
    return;
  }
  debugButton.disabled = true;
  try {
    const response = await fetch(`/debug?session_id=${encodeURIComponent(sessionId)}`);
    const result = await response.json();
    if (!response.ok) {
      throw new Error("No se pudo obtener la explicación de esta sesión.");
    }
    debugOutput.textContent = JSON.stringify(result, null, 2);
    debugOutput.hidden = false;
  } catch (error) {
    setStatus(error.message);
  } finally {
    debugButton.disabled = false;
  }
});

async function initialize() {
  try {
    const response = await fetch("/health");
    if (!response.ok) {
      throw new Error("El servicio no está disponible.");
    }
    const health = await response.json();
    debugButton.hidden = !health.debug_enabled;
    const result = await postJson("/reset", {});
    applyResult(result);
  } catch (_error) {
    setStatus("No se pudo conectar con el servicio. Inténtalo más tarde.");
    setBusy(true);
  }
}

initialize();
