"use strict";

const form = document.getElementById("chat-form");
const input = document.getElementById("message");
const micButton = document.getElementById("mic-button");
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
let recognition = null;
let listening = false;
let baseDraft = "";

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
  if (micButton) {
    micButton.disabled = value || finalized;
  }
  resetButton.disabled = value;
  input.disabled = value || finalized;
  if ((value || finalized) && listening && recognition) {
    recognition.stop();
  }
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
  if (micButton) {
    micButton.disabled = finalized || busy;
  }
  input.disabled = finalized || busy;
}

function setupVoiceDictation() {
  const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!SpeechRecognition || !micButton) {
    return;
  }
  micButton.hidden = false;
  recognition = new SpeechRecognition();
  recognition.lang = "es-PE";
  recognition.interimResults = true;
  recognition.continuous = false;

  recognition.onstart = () => {
    listening = true;
    baseDraft = input.value.trim();
    micButton.classList.add("is-listening");
    micButton.setAttribute("aria-pressed", "true");
    micButton.textContent = "Detener";
    setStatus("Escuchando… habla ahora.");
  };

  recognition.onresult = (event) => {
    let transcript = "";
    for (let i = 0; i < event.results.length; i += 1) {
      transcript += event.results[i][0].transcript;
    }
    const clean = transcript.trim();
    input.value = baseDraft && clean ? `${baseDraft} ${clean}` : clean || baseDraft;
  };

  recognition.onerror = (event) => {
    if (event.error === "not-allowed" || event.error === "service-not-allowed") {
      setStatus("Permiso de micrófono denegado. Habilítalo en tu navegador.");
    } else if (event.error === "no-speech") {
      setStatus("No se detectó voz. Inténtalo nuevamente.");
    } else if (event.error !== "aborted") {
      setStatus("No se pudo completar el dictado por voz.");
    }
  };

  recognition.onend = () => {
    listening = false;
    micButton.classList.remove("is-listening");
    micButton.setAttribute("aria-pressed", "false");
    micButton.textContent = "Dictar";
    if (!busy && !finalized) {
      input.focus();
    }
  };

  micButton.addEventListener("click", () => {
    if (busy || finalized || !recognition) {
      return;
    }
    if (listening) {
      recognition.stop();
    } else {
      try {
        recognition.start();
      } catch (_err) {
        setStatus("No se pudo iniciar el micrófono.");
      }
    }
  });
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

setupVoiceDictation();
initialize();
