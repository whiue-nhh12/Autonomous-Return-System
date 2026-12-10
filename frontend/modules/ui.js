export const $ = (id) => document.getElementById(id);

export function escapeHtml(value) {
  return String(value ?? "").replace(/[&<>"']/g, (char) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  })[char]);
}

export function shortId(value, size = 8) {
  if (!value) return "—";
  return `${value.slice(0, size)}…${value.slice(-4)}`;
}

export function setConnection(status, label) {
  const dot = $("connection-dot");
  const labelNode = $("connection-label");
  if (!dot || !labelNode) return;
  dot.classList.remove("connected", "error");
  if (status === "connected") dot.classList.add("connected");
  if (status === "error") dot.classList.add("error");
  labelNode.textContent = label;
}

export function toast(message, type = "") {
  const region = $("toast-region");
  if (!region) return;
  const item = document.createElement("div");
  item.className = `toast ${type}`.trim();
  item.setAttribute("role", type === "error" ? "alert" : "status");
  item.textContent = message;
  region.append(item);
  window.setTimeout(() => item.remove(), 5000);
}
