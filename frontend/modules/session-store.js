const keys = {
  apiBase: "return-desk:api-base",
  token: "return-desk:token",
  conversation: "return-desk:conversation-id",
};

export function makeId() {
  if (globalThis.crypto?.randomUUID) return globalThis.crypto.randomUUID();
  return "xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx".replace(/[xy]/g, (char) => {
    const random = Math.random() * 16 | 0;
    return (char === "x" ? random : (random & 3) | 8).toString(16);
  });
}

export const sessionStore = {
  getApiBase() {
    return sessionStorage.getItem(keys.apiBase) || "/api";
  },
  setApiBase(value) {
    const normalized = String(value || "/api").trim().replace(/\/+$/, "") || "/api";
    sessionStorage.setItem(keys.apiBase, normalized);
    return normalized;
  },
  getToken() {
    return sessionStorage.getItem(keys.token) || "";
  },
  setToken(value) {
    const token = String(value || "").trim();
    if (token) sessionStorage.setItem(keys.token, token);
    else sessionStorage.removeItem(keys.token);
    return token;
  },
  clearToken() {
    sessionStorage.removeItem(keys.token);
  },
  getConversationId() {
    let id = sessionStorage.getItem(keys.conversation);
    if (!id) {
      id = makeId();
      sessionStorage.setItem(keys.conversation, id);
    }
    return id;
  },
  setConversationId(value) {
    sessionStorage.setItem(keys.conversation, value);
  },
  newConversationId() {
    const id = makeId();
    sessionStorage.setItem(keys.conversation, id);
    return id;
  },
  makeId,
};
